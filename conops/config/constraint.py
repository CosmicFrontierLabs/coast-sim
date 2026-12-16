from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from functools import cached_property, lru_cache
from typing import cast

import numpy as np
import numpy.typing as npt
import rust_ephem
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    ValidationError,
    field_validator,
)
from rust_ephem.constraints import (
    AndConstraint,
    AtLeastConstraint,
    BoresightOffsetConstraint,
    CombinedConstraintConfig,
    ConstraintConfig,
    NotConstraint,
    OrConstraint,
    XorConstraint,
)

from ..common import dtutcfromtimestamp, unixtime_from
from ..common.enums import ACSMode
from ._base import ConfigModel
from .constants import (
    ANTISUN_OCCULT,
    EARTH_OCCULT,
    MOON_OCCULT,
    PANEL_CONSTRAINT,
    SUN_OCCULT,
)
from .frame import SpacecraftFrame

# Cache precision for constraint results.
# RA/Dec rounded to 0.01 deg (~36 arcsec) - small vs typical constraint zones (10+ deg)
# Keep requested times exact: subsecond maneuver samples can straddle a keepout.
_RA_DEC_PRECISION = 2  # decimal places

# Integer-based rounding multipliers for faster key generation
_RA_DEC_ROUNDER = 10**_RA_DEC_PRECISION


_INTERVAL_ENDS = 2
"""An eclipse interval is a start and an end."""

_VARIANT_IGNORED_FIELDS = frozenset({"bestroll", "bestpointing"})
"""Scratch fields, which no constraint check reads."""


class _TargetVariants(BaseModel):
    """The constraints derived for targets with constraints of their own.

    Each is kept with the state of the mission constraint it was built from,
    and is discarded when a configuration is copied deeply."""

    entries: dict[str, tuple[tuple[int, ...], object]] = Field(default_factory=dict)

    def __deepcopy__(self, memo: dict[int, object] | None = None) -> "_TargetVariants":
        result = type(self)()
        if memo is not None:
            memo[id(self)] = result
        return result


class _VisibilityMemo:
    """Visibility windows already evaluated over the whole of one ephemeris
    (see :meth:`Constraint.visibility_memo`). Discarded when a configuration
    is copied deeply."""

    def __init__(self) -> None:
        self.ephem: object | None = None
        self.entries: dict[tuple[object, ...], list[list[float]]] = {}

    def __deepcopy__(self, memo: dict[int, object] | None = None) -> "_VisibilityMemo":
        result = type(self)()
        if memo is not None:
            memo[id(self)] = result
        return result


ConstraintOverrides = dict[str, dict[str, JsonValue]]
"""Parameter values by rust_ephem constraint ``type``, then by parameter
name, to set on every constraint of that type in a tree."""


def _with_overrides(
    node: object, overrides: ConstraintOverrides, found: set[str]
) -> object:
    """A dumped constraint tree with the parameters in ``overrides`` set on
    every node of each named type. The types met are added to ``found``."""
    if isinstance(node, list):
        return [_with_overrides(child, overrides, found) for child in node]
    if not isinstance(node, dict):
        return node
    result: dict[object, object] = {}
    for name, value in node.items():
        # The children of a combining node are under "constraints" (and, or,
        # xor, at least) or "constraint" (not, boresight offset).
        if name in ("constraints", "constraint"):
            value = _with_overrides(value, overrides, found)
        result[name] = value
    kind = node.get("type")
    values = overrides.get(kind) if isinstance(kind, str) else None
    if values is not None:
        assert isinstance(kind, str)
        unknown = sorted(set(values) - set(node))
        if unknown:
            raise ValueError(
                f"constraint_overrides names {unknown} for a {kind!r} "
                f"constraint, which has no such parameter; it has "
                f"{sorted(str(name) for name in node if name != 'type')}"
            )
        found.add(kind)
        result.update(values)
    return result


class AttitudeConstraintScope(str, Enum):
    """Constraint scope applied to executed attitude samples."""

    HARDWARE_SAFETY = "hardware_safety"
    IMAGING_QUALITY = "imaging_quality"
    POWER_GENERATION = "power_generation"
    GROUND_CONTACT = "ground_contact"


def _default_sun_constraint() -> ConstraintConfig:
    return rust_ephem.SunConstraint(min_angle=SUN_OCCULT)


def _default_anti_sun_constraint() -> ConstraintConfig:
    return rust_ephem.SunConstraint(min_angle=0, max_angle=ANTISUN_OCCULT)


def _default_moon_constraint() -> ConstraintConfig:
    return rust_ephem.MoonConstraint(min_angle=MOON_OCCULT)


def _default_earth_constraint() -> ConstraintConfig:
    return rust_ephem.EarthLimbConstraint(min_angle=EARTH_OCCULT)


def _default_panel_constraint() -> ConstraintConfig:
    return (
        rust_ephem.SunConstraint(
            min_angle=PANEL_CONSTRAINT,
            max_angle=180 - PANEL_CONSTRAINT,
        )
        & ~rust_ephem.EclipseConstraint()
    )


def _sample_datetime(sample: object) -> datetime:
    """An ephemeris sample as a timezone-aware datetime."""
    if isinstance(sample, datetime):
        return (
            sample if sample.tzinfo is not None else sample.replace(tzinfo=timezone.utc)
        )
    seconds = float(np.asarray(sample, dtype="datetime64[us]").astype(np.int64)) / 1e6
    return dtutcfromtimestamp(seconds)


def _sample_utime(sample: object) -> float:
    return _sample_datetime(sample).timestamp()


@lru_cache(maxsize=65536)
def _round_constraint_key(
    constraint_type: str,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None,
) -> tuple[str, float, float, float, float | None]:
    """Generate a cache key with rounded values using integer math.

    This module-level function is memoized with lru_cache to avoid redundant
    rounding calculations. Integer multiplication/division is faster than
    Python's round() function.
    """
    return (
        constraint_type,
        int(ra * _RA_DEC_ROUNDER) / _RA_DEC_ROUNDER,
        int(dec * _RA_DEC_ROUNDER) / _RA_DEC_ROUNDER,
        utime,
        None
        if target_roll is None
        else int(target_roll * _RA_DEC_ROUNDER) / _RA_DEC_ROUNDER,
    )


class Constraint(ConfigModel):
    """Class to calculate Spacecraft constraints.

    Constraint checks are cached to avoid redundant computations when the same
    (ra, dec, time) is checked multiple times. Cache keys are rounded to avoid
    floating-point mismatches in angles (RA/Dec to 0.01 deg). Times stay exact
    so fractional maneuver samples cannot reuse a different time's result.

    The cache grows during a simulation run. For a 12-hour DITL with 50 targets:
    - ~60K cache entries
    - ~5MB memory (rough estimate)

    Call clear_cache() to reset between independent runs if memory is a concern.
    """

    # FIXME: Constraint types should be more general
    sun_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Sun constraint configuration",
    )
    anti_sun_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Anti-sun constraint configuration",
    )
    moon_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Moon constraint configuration",
    )
    science_in_eclipse: bool = Field(
        default=True,
        description=(
            "Whether observations may run in eclipse; categories can override "
            "this default. A natural eclipse is the umbra only: the penumbra "
            "counts as sunlit"
        ),
    )
    eclipse_intervals: list[tuple[float, float]] = Field(
        default_factory=list,
        description=(
            "Intervals, as (start, end) in Unix seconds, datetimes or ISO-8601 "
            "strings, during which the spacecraft is taken to be in eclipse "
            "whatever the ephemeris says: for a test of an eclipse that the "
            "orbit does not give. Power, the panels, the planners' ledgers, "
            "the momentum sources, telemetry and the plots all see them"
        ),
    )
    earth_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Earth constraint configuration",
    )
    orbit_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Orbit constraint configuration",
    )
    panel_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Power-generation / solar panel constraint configuration",
    )
    science_constraint: ConstraintConfig | None = Field(
        default=None,
        description=(
            "Additional imaging-quality / science scheduling constraint. Top-level "
            "sun, earth, moon, orbit, anti-sun, and star-tracker soft constraints "
            "are also treated as imaging-quality constraints."
        ),
    )
    safety_constraint: ConstraintConfig | None = Field(
        default=None,
        description=(
            "Additional hardware-safety constraint. Star-tracker hard, radiator "
            "hard, and telescope hard constraints are also treated as safety "
            "constraints."
        ),
    )
    ground_contact_constraint: ConstraintConfig | None = Field(
        default=None,
        description=(
            "Keepout constraint applied during ground-contact (PASS) attitudes. "
            "Violated (returns True) when the pointing direction would interfere "
            "with ground-station contact, e.g. an Earth-limb or antenna-exclusion "
            "zone. Included in the 'ground_contact' scope."
        ),
    )
    star_tracker_hard_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Star tracker hard exclusion constraint",
    )
    star_tracker_soft_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Star tracker soft exclusion constraint for scheduling",
    )
    star_tracker_enforce_modes: list[ACSMode] | None = Field(
        default=None,
        description=(
            "ACS modes in which star tracker constraints are enforced. "
            "None means enforce in all modes (conservative default). "
            "E.g. [ACSMode.SCIENCE, ACSMode.CHARGING] to skip ST checks during "
            "slews, passes, SAA, and safe mode."
        ),
    )
    ignore_roll: bool = Field(
        default=False,
        description=(
            "When True, roll is intended to be treated as a free parameter for "
            "constraint checks (e.g. callers may pass target_roll=None so that "
            "rust-ephem returns False (visible) for any pointing that is accessible "
            "at some roll angle). This field does not itself modify or override "
            "the target_roll values passed by callers; it is a configuration flag "
            "interpreted by higher-level logic."
        ),
    )
    radiator_hard_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Radiator hard exclusion constraint",
    )
    telescope_hard_constraint: ConstraintConfig | None = Field(
        default=None,
        description="Telescope boresight-offset hard exclusion constraint",
    )
    ephem: rust_ephem.Ephemeris | None = Field(
        default=None,
        exclude=True,
        description="Ephemeris object for constraint calculations",
    )

    bestroll: float = Field(
        default=0.0, exclude=True, description="Best roll angle for optimization"
    )
    bestpointing: npt.NDArray[np.float64 | np.int_] = Field(
        default_factory=lambda: np.array([-1, -1, -1]),
        exclude=True,
        description="Best pointing vector for optimization",
    )

    # Per-timestep constraint result cache: {(constraint_type, ra, dec, time): bool}
    _cache: dict[tuple[str, float, float, float, float | None], bool] = PrivateAttr(
        default_factory=dict
    )
    _cache_hits: int = PrivateAttr(default=0)
    _cache_misses: int = PrivateAttr(default=0)
    _body_frame_source: object | None = PrivateAttr(default=None)
    _body_safety_key: tuple[object, ...] | None = PrivateAttr(default=None)
    _body_safety: ConstraintConfig | None = PrivateAttr(default=None)
    _target_variants: _TargetVariants = PrivateAttr(default_factory=_TargetVariants)
    _visibility_memo: _VisibilityMemo = PrivateAttr(default_factory=_VisibilityMemo)
    _held_over: list[float] | None = PrivateAttr(default=None)
    """The times a pointing is being checked over, while it is (see
    :meth:`held_over`): a miss then evaluates them all in one call."""
    _eclipse_constraint: rust_ephem.EclipseConstraint = PrivateAttr(
        default_factory=rust_ephem.EclipseConstraint
    )

    _sunlit_ephem: object | None = PrivateAttr(default=None)
    _natural_sunlit_windows: list[tuple[float, float]] = PrivateAttr(
        default_factory=list
    )

    # validate_assignment=False: this class holds external rust_ephem types
    # (Ephemeris, ConstraintConfig) that tests legitimately mock via assignment.
    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=False)

    def _cache_key(
        self,
        constraint_type: str,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
    ) -> tuple[str, float, float, float, float | None]:
        """Generate a cache key with rounded values to avoid floating-point mismatches."""
        return _round_constraint_key(constraint_type, ra, dec, utime, target_roll)

    def _cached_check(
        self,
        constraint_type: str,
        ra: float,
        dec: float,
        utime: float,
        check_fn: ConstraintConfig,
        target_roll: float | None = None,
    ) -> bool:
        """Check cache first, compute and store if miss.

        Args:
            constraint_type: Key prefix for cache (e.g., "sun", "earth")
            ra: Right ascension in degrees
            dec: Declination in degrees
            utime: Unix timestamp
            check_fn: Constraint object with in_constraint() method

        Returns:
            True if constraint is violated, False otherwise
        """
        key = self._cache_key(constraint_type, ra, dec, utime, target_roll)
        if key in self._cache:
            self._cache_hits += 1
            return self._cache[key]

        held = self._held_over
        if held is not None and len(held) > 1:
            # Evaluate all the times at once and keep each.
            self._cache_misses += 1
            flags = check_fn.in_constraint_batch(
                ephemeris=cast(rust_ephem.Ephemeris, self.ephem),
                target_ras=[ra],
                target_decs=[dec],
                times=[self._sample_time(t) for t in held],
                target_rolls=None if target_roll is None else [target_roll],
            )
            for t, flag in zip(held, np.asarray(flags).reshape(-1), strict=True):
                self._cache[
                    self._cache_key(constraint_type, ra, dec, t, target_roll)
                ] = bool(flag)
            if key in self._cache:
                return self._cache[key]

        # Cache miss - compute result (caller has already asserted ephem is not None)
        self._cache_misses += 1
        result = cast(
            bool,
            check_fn.in_constraint(
                ephemeris=cast(rust_ephem.Ephemeris, self.ephem),
                target_ra=ra,
                target_dec=dec,
                time=self._sample_time(utime),
                target_roll=target_roll,
            ),
        )
        self._cache[key] = result
        return result

    @contextmanager
    def held_over(self, utimes: Sequence[float]) -> Iterator[None]:
        """While held, checks at ``utimes`` evaluate all of them in one call."""
        previous = self._held_over
        self._held_over = [float(t) for t in utimes]
        try:
            yield
        finally:
            self._held_over = previous

    def _sample_time(self, utime: float) -> datetime:
        """The ephemeris sample at or before ``utime``, where a check is made."""
        dt = dtutcfromtimestamp(utime)
        ephem = self.ephem
        timestamps = getattr(ephem, "timestamp", None)
        if (
            ephem is None
            or not isinstance(timestamps, np.ndarray)
            or not timestamps.size
        ):
            return dt
        index = min(max(int(ephem.index(dt)), 0), timestamps.size - 1)
        if index > 0 and _sample_utime(timestamps[index]) > utime:
            index -= 1
        return _sample_datetime(timestamps[index])

    def clear_cache(self) -> None:
        """Clear the constraint result cache. Call at step boundaries."""
        self._cache.clear()

    def visibility_memo(
        self, ephem: object
    ) -> dict[tuple[object, ...], list[list[float]]]:
        """Visibility windows already evaluated over the whole of ``ephem``,
        by what they were evaluated from (see
        :meth:`PlanEntry._visibility_windows`). They depend on nothing else,
        so they are kept from plan to plan, and start empty for another
        ephemeris."""
        memo = self._visibility_memo
        if memo.ephem is not ephem:
            memo.ephem = ephem
            memo.entries = {}
        return memo.entries

    def cache_stats(self) -> tuple[int, int]:
        """Return (hits, misses) for cache performance monitoring."""
        return (self._cache_hits, self._cache_misses)

    def invalidate_combined_constraint_cache(self) -> None:
        """Invalidate cached combined constraint after component updates."""
        self.__dict__.pop("constraint", None)
        self.__dict__.pop("hardware_safety_constraint_config", None)
        self.__dict__.pop("imaging_quality_constraint_config", None)
        self.__dict__.pop("power_generation_constraint_config", None)
        self.__dict__.pop("ground_contact_constraint_config", None)
        self.__dict__.pop("science_constraint_config", None)
        self.__dict__.pop("science_line_of_sight_constraint", None)
        self.__dict__.pop("safety_constraint_config", None)
        self.__dict__.pop("roll_independent_constraint", None)
        self.__dict__.pop("roll_dependent_constraint", None)
        self._body_safety_key = None
        self.__dict__.pop("science_constraint_roll_dependent", None)

    @staticmethod
    def _combine_constraints(
        constraint_components: list[ConstraintConfig | None],
    ) -> ConstraintConfig | None:
        active_constraints = [
            component for component in constraint_components if component is not None
        ]

        if not active_constraints:
            return None

        combined = active_constraints[0]
        for component in active_constraints[1:]:
            combined = combined | component
        return combined

    @cached_property
    def imaging_quality_constraint_config(self) -> ConstraintConfig | None:
        """Combined imaging-quality / science scheduling constraints."""
        return self._combine_constraints(
            [
                self.sun_constraint,
                self.moon_constraint,
                self.earth_constraint,
                self.orbit_constraint,
                self.anti_sun_constraint,
                self.star_tracker_soft_constraint,
                self.science_constraint,
            ]
        )

    @cached_property
    def power_generation_constraint_config(self) -> ConstraintConfig | None:
        """Combined power-generation constraints."""
        return self._combine_constraints([self.panel_constraint])

    @cached_property
    def ground_contact_constraint_config(self) -> ConstraintConfig | None:
        """Combined ground-contact attitude constraints."""
        return self._combine_constraints([self.ground_contact_constraint])

    @property
    def body_safety_constraint(self) -> ConstraintConfig | None:
        """Default-boresight safety follows the bus frame, explicit hardware does not."""
        frame = getattr(self._body_frame_source, "frame", None)
        if self.safety_constraint is None or not isinstance(frame, SpacecraftFrame):
            return self.safety_constraint
        key = (id(self.safety_constraint), frame.boresight, frame.sun_side)
        if key != self._body_safety_key:
            self._body_safety = frame.constraint_in_body(self.safety_constraint)
            self._body_safety_key = key
            self._cache.clear()
            for name in (
                "hardware_safety_constraint_config",
                "safety_constraint_config",
                "constraint",
            ):
                self.__dict__.pop(name, None)
        return self._body_safety

    @cached_property
    def hardware_safety_constraint_config(self) -> ConstraintConfig | None:
        """Combined hardware-safety constraints."""
        components = [
            self.body_safety_constraint,
            self.star_tracker_hard_constraint,
            self.radiator_hard_constraint,
            self.telescope_hard_constraint,
        ]
        return self._combine_constraints(components)

    @cached_property
    def constraint(self) -> ConstraintConfig | None:
        """Combined configured constraint across all built-in scopes."""
        return self._combine_constraints(
            [
                self.hardware_safety_constraint_config,
                self.imaging_quality_constraint_config,
                self.power_generation_constraint_config,
                self.ground_contact_constraint_config,
            ]
        )

    @cached_property
    def science_constraint_config(self) -> ConstraintConfig | None:
        """Combined constraints used by the historical science helper."""
        return self._combine_constraints(
            [
                self.imaging_quality_constraint_config,
                self.power_generation_constraint_config,
            ]
        )

    @cached_property
    def science_line_of_sight_constraint(self) -> ConstraintConfig | None:
        """Roll-independent constraints defined on the science line of sight."""
        components = [
            self.sun_constraint,
            self.moon_constraint,
            self.earth_constraint,
            self.orbit_constraint,
            self.anti_sun_constraint,
        ]
        components.append(self._roll_free_part(self.science_constraint))
        return self._combine_constraints(components)

    @cached_property
    def safety_constraint_config(self) -> ConstraintConfig | None:
        """Combined constraints used by the historical safety helper."""
        return self.hardware_safety_constraint_config

    @cached_property
    def roll_independent_constraint(self) -> ConstraintConfig | None:
        """Combined constraint from roll-independent components only.

        Excludes star-tracker constraints (which are roll-dependent via
        BoresightOffsetConstraint) and stray light (which is evaluated at one
        nominal roll when none is given) so that the result can be passed to
        ``ConstraintConfig.evaluate()`` without triggering the "visible only
        if visible at ALL rolls" semantics that ``evaluate(target_roll=None)``
        applies to roll-dependent constraints.

        Used by ``PlanEntry.visibility()`` when ``ignore_roll=True`` to build
        field-of-regard scheduling windows.  Note that this may over-accept
        targets that genuinely have no valid roll under the star-tracker
        constraints; those cases are caught correctly at observation time because
        ``in_constraint(target_roll=None)`` uses the opposite (permissive) FOR
        semantics — it returns True (violated) only when the constraint is
        violated at every possible roll.
        """
        components = [
            self.sun_constraint,
            self.moon_constraint,
            self.earth_constraint,
            self.orbit_constraint,
            self.panel_constraint,
            self.anti_sun_constraint,
        ]
        components.extend(
            self._roll_free_part(constraint)
            for constraint in (
                self.science_constraint,
                self.safety_constraint,
                self.ground_contact_constraint,
            )
        )
        return self._combine_constraints(components)

    @cached_property
    def science_constraint_roll_dependent(self) -> bool:
        """Whether the explicit science constraint depends on the roll."""
        return self.science_constraint is not None and self._tree_contains(
            self.science_constraint, self._is_roll_dependent_node
        )

    @staticmethod
    def _is_roll_dependent_node(constraint: ConstraintConfig) -> bool:
        """Whether this node's result depends on the roll."""
        return (
            getattr(constraint, "type", None)
            in {"boresight_offset", "solar_roll", "stray_light"}
            or getattr(constraint, "fov_polygon", None) is not None
        )

    @staticmethod
    def _is_stray_light(constraint: ConstraintConfig) -> bool:
        """Whether this node is a rust_ephem stray-light constraint.

        Matched by type name, which releases without the class also accept.
        """
        return getattr(constraint, "type", None) == "stray_light"

    @staticmethod
    def _roll_free_part(constraint: ConstraintConfig | None) -> ConstraintConfig | None:
        """The part of a tree that can be evaluated without a roll, if any.

        A tree holding a boresight offset has none. Stray light given no roll is
        evaluated at its nominal attitude, not at any roll, so a tree holding it
        has none either, unless it is an OR: each other member is then a
        violation whatever the roll, and those members are kept.
        """
        if constraint is None or Constraint._contains_boresight_offset(constraint):
            return None
        if not Constraint._tree_contains(constraint, Constraint._is_stray_light):
            return constraint
        if isinstance(constraint, OrConstraint):
            return Constraint._combine_constraints(
                [Constraint._roll_free_part(c) for c in constraint.constraints]
            )
        return None

    @staticmethod
    def _tree_contains(
        constraint: ConstraintConfig, leaf: Callable[[ConstraintConfig], bool]
    ) -> bool:
        """Return whether any node of a constraint tree satisfies ``leaf``."""
        if leaf(constraint):
            return True
        if isinstance(constraint, NotConstraint):
            return Constraint._tree_contains(constraint.constraint, leaf)
        if isinstance(
            constraint,
            (AndConstraint, OrConstraint, XorConstraint, AtLeastConstraint),
        ):
            return any(
                Constraint._tree_contains(subconstraint, leaf)
                for subconstraint in constraint.constraints
            )
        return False

    @staticmethod
    def _contains_boresight_offset(constraint: ConstraintConfig) -> bool:
        """Return whether a constraint tree contains a boresight-offset node."""
        return Constraint._tree_contains(
            constraint, lambda c: isinstance(c, BoresightOffsetConstraint)
        )

    @staticmethod
    def _roll_dependent_subtree(
        constraint: ConstraintConfig,
    ) -> ConstraintConfig | None:
        """Return a roll-dependent tree without changing its boolean semantics.

        Pure roll-independent trees impose no roll-dependent restriction and are
        omitted. If any descendant depends on roll, retain the complete tree:
        roll-independent siblings may be either violated or clear for a given
        target and time, so removing them would change AND, OR, NOT, XOR, or
        AtLeast behavior. ``roll_range()`` evaluates those siblings as constants
        while sweeping the roll-dependent descendants.
        """
        if Constraint._contains_boresight_offset(constraint):
            return constraint
        return None

    @cached_property
    def roll_dependent_constraint(self) -> ConstraintConfig | None:
        """Combined constraint from roll-dependent components only.

        Projects each configured tree onto its boresight-offset-dependent portion
        while preserving compound violation logic and AtLeast thresholds. The
        projected field trees are OR-combined because the fields themselves are
        independent constraint scopes.
        """
        subtrees: list[ConstraintConfig | None] = []
        for field in (
            self.star_tracker_hard_constraint,
            self.star_tracker_soft_constraint,
            self.radiator_hard_constraint,
            self.telescope_hard_constraint,
            self.ground_contact_constraint,
            self.science_constraint,
            self.safety_constraint,
        ):
            if field is not None:
                subtree = self._roll_dependent_subtree(field)
                if subtree is not None:
                    subtrees.append(subtree)

        return self._combine_constraints(subtrees)

    def in_sun(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.sun_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_sun method"
        return self._cached_check(
            "sun", ra, dec, time, self.sun_constraint, target_roll=target_roll
        )

    def in_panel(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.panel_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_panel method"
        return self._cached_check(
            "panel", ra, dec, time, self.panel_constraint, target_roll=target_roll
        )

    def in_anti_sun(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.anti_sun_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_anti_sun method"
        return self._cached_check(
            "anti_sun",
            ra,
            dec,
            time,
            self.anti_sun_constraint,
            target_roll=target_roll,
        )

    def in_earth(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.earth_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_earth method"
        return self._cached_check(
            "earth", ra, dec, time, self.earth_constraint, target_roll=target_roll
        )

    @field_validator("eclipse_intervals", mode="before")
    @classmethod
    def _intervals_as_unix(cls, value: object) -> object:
        """Accept each interval's ends as Unix seconds, datetimes or ISO strings."""
        if not isinstance(value, (list, tuple)):
            return value
        intervals = []
        for interval in value:
            if (
                not isinstance(interval, (list, tuple))
                or len(interval) != _INTERVAL_ENDS
            ):
                raise ValueError("an eclipse interval is a (start, end) pair")
            start, end = (unixtime_from(interval[0]), unixtime_from(interval[1]))
            if end <= start:
                raise ValueError("an eclipse interval must end after it starts")
            intervals.append((start, end))
        return intervals

    def eclipse_intervals_unix(self) -> list[tuple[float, float]]:
        """The intervals given as eclipse, each end in Unix seconds, however
        they were given: assignment to this model is not validated."""
        return [
            (unixtime_from(start), unixtime_from(end))
            for start, end in self.eclipse_intervals
        ]

    def _science_allowed_in_eclipse(self, override: bool | None) -> bool:
        """The eclipse observing policy to apply: ``override`` where one is
        given, else the mission default."""
        return self.science_in_eclipse if override is None else override

    def in_eclipse_interval(self, time: float) -> bool:
        """Whether ``time`` falls in an interval given as eclipse."""
        return any(start <= time < end for start, end in self.eclipse_intervals_unix())

    def in_eclipse(self, ra: float, dec: float, time: float) -> bool:
        if self.in_eclipse_interval(time):
            return True
        assert self.ephem is not None, "Ephemeris must be set to use in_eclipse method"
        return self._cached_check("eclipse", ra, dec, time, self._eclipse_constraint)

    def sunlit_windows(self) -> list[tuple[float, float]]:
        """Natural sunlit windows less injected eclipses, using half-open bounds.

        Rust computes natural boundaries. Only that immutable ephemeris result
        is cached: injected intervals are read afresh so updates cannot reuse
        stale admission windows.
        """
        assert self.ephem is not None, "An ephemeris is required for eclipse policy"
        if self._sunlit_ephem is not self.ephem:
            result = self._eclipse_constraint.evaluate(
                ephemeris=self.ephem, target_ra=0.0, target_dec=0.0
            )
            self._natural_sunlit_windows = [
                (w.start_time.timestamp(), w.end_time.timestamp())
                for w in result.visibility
            ]
            self._sunlit_ephem = self.ephem
        windows = list(self._natural_sunlit_windows)
        for start, end in self.eclipse_intervals_unix():
            cut = []
            for lo, hi in windows:
                if end <= lo or start >= hi:
                    cut.append((lo, hi))
                else:
                    if lo < start:
                        cut.append((lo, start))
                    if end < hi:
                        cut.append((end, hi))
            windows = cut
        return windows

    def without_eclipses(
        self, windows: Sequence[Sequence[float]]
    ) -> list[tuple[float, float]]:
        """Intersect observing windows with the shared sunlit intervals."""
        sunlit = self.sunlit_windows()
        return [
            (max(a, lo), min(b, hi))
            for a, b in windows
            for lo, hi in sunlit
            if max(a, lo) < min(b, hi)
        ]

    def first_eclipse_overlap(self, begin: float, end: float) -> float | None:
        """First forbidden instant in ``[begin, end)``, or None if all is sunlit."""
        cursor = begin
        if end <= begin:
            return None
        for lo, hi in self.sunlit_windows():
            if hi <= cursor:
                continue
            if lo > cursor:
                return cursor
            cursor = max(cursor, hi)
            if cursor >= end:
                return None
        return cursor

    def in_moon(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.moon_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_moon method"
        return self._cached_check(
            "moon", ra, dec, time, self.moon_constraint, target_roll=target_roll
        )

    def in_orbit(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.orbit_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_orbit method"
        return self._cached_check(
            "orbit", ra, dec, time, self.orbit_constraint, target_roll=target_roll
        )

    def in_explicit_science(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.science_constraint is None:
            return False
        assert self.ephem is not None, (
            "Ephemeris must be set to use in_explicit_science"
        )
        return self._cached_check(
            "explicit_science",
            ra,
            dec,
            time,
            self.science_constraint,
            target_roll=target_roll,
        )

    def in_explicit_safety(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.safety_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_explicit_safety"
        safety = self.body_safety_constraint
        assert safety is not None
        return self._cached_check(
            "explicit_safety",
            ra,
            dec,
            time,
            safety,
            target_roll=target_roll,
        )

    def in_ground_contact(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.ground_contact_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_ground_contact"
        return self._cached_check(
            "ground_contact",
            ra,
            dec,
            time,
            self.ground_contact_constraint,
            target_roll=target_roll,
        )

    def in_star_tracker_hard(
        self,
        ra: float,
        dec: float,
        time: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """Check if pointing violates a star tracker hard constraint.

        Hard constraints are absolute health-and-safety keep-outs (e.g. blinding
        the sensor with the Sun) and are **always** enforced regardless of
        ``acs_mode`` or ``star_tracker_enforce_modes``.  The ``acs_mode``
        parameter is accepted for API compatibility but has no effect here.
        Use :meth:`in_star_tracker_soft` for the science-quality soft constraint
        that is mode-gated.
        """
        if self.star_tracker_hard_constraint is None:
            return False
        assert self.ephem is not None, (
            "Ephemeris must be set to use in_star_tracker_hard method"
        )
        return self._cached_check(
            "star_tracker_hard",
            ra,
            dec,
            time,
            self.star_tracker_hard_constraint,
            target_roll=target_roll,
        )

    def in_star_tracker_soft(
        self,
        ra: float,
        dec: float,
        time: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        if self.star_tracker_soft_constraint is None:
            return False
        if acs_mode is not None and self.star_tracker_enforce_modes is not None:
            if int(acs_mode) not in self.star_tracker_enforce_modes:
                return False
        assert self.ephem is not None, (
            "Ephemeris must be set to use in_star_tracker_soft method"
        )
        return self._cached_check(
            "star_tracker_soft",
            ra,
            dec,
            time,
            self.star_tracker_soft_constraint,
            target_roll=target_roll,
        )

    def in_radiator_hard(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.radiator_hard_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_radiator_hard"
        return self._cached_check(
            "radiator_hard",
            ra,
            dec,
            time,
            self.radiator_hard_constraint,
            target_roll=target_roll,
        )

    def in_telescope_hard(
        self, ra: float, dec: float, time: float, target_roll: float | None = None
    ) -> bool:
        if self.telescope_hard_constraint is None:
            return False
        assert self.ephem is not None, "Ephemeris must be set to use in_telescope_hard"
        return self._cached_check(
            "telescope_hard",
            ra,
            dec,
            time,
            self.telescope_hard_constraint,
            target_roll=target_roll,
        )

    def in_science_constraint(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
        *,
        science_in_eclipse: bool | None = None,
    ) -> bool:
        """Check imaging-quality and power-generation constraints.

        ``science_in_eclipse`` is the eclipse observing policy to apply.
        None applies the mission default, :attr:`science_in_eclipse`. An
        observation category can override that default, and this class
        does not hold the categories, so for one request pass
        ``config.science_in_eclipse_for(obsid)`` to get the answer the
        planners and dispatch use for it.
        """
        if not self._science_allowed_in_eclipse(science_in_eclipse) and (
            self.in_eclipse(ra, dec, utime)
        ):
            return True
        return in_attitude_constraint_scopes(
            self,
            [
                AttitudeConstraintScope.IMAGING_QUALITY,
                AttitudeConstraintScope.POWER_GENERATION,
            ],
            ra,
            dec,
            utime,
            target_roll=target_roll,
            acs_mode=acs_mode,
        )

    def in_imaging_quality_constraint(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """Check imaging-quality / science scheduling constraints."""
        return in_imaging_quality_attitude_constraint(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def in_power_generation_constraint(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """Check power-generation attitude constraints."""
        return in_power_generation_attitude_constraint(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def in_ground_contact_constraint(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """Check ground-contact attitude constraints."""
        return in_ground_contact_attitude_constraint(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def in_safety_constraint(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """Check hardware-safety constraints only."""
        return in_hardware_safety_attitude_constraint(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def in_all_attitude_constraint_scopes(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """Check all built-in attitude constraint scopes."""
        return in_all_attitude_constraint_scopes(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def in_constraint(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> bool:
        """For a given time is a RA/Dec in any built-in attitude constraint?"""
        return self.in_all_attitude_constraint_scopes(
            ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def science_constraint_name(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
        *,
        science_in_eclipse: bool | None = None,
    ) -> str | None:
        """Return the first violated science/scheduling constraint name.

        ``science_in_eclipse`` is the eclipse observing policy to apply:
        None for the mission default, or a request's own from
        ``config.science_in_eclipse_for(obsid)`` (see
        :meth:`in_science_constraint`).
        """
        if not self._science_allowed_in_eclipse(science_in_eclipse) and (
            self.in_eclipse(ra, dec, utime)
        ):
            return "science_eclipse"
        return science_attitude_constraint_name(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def safety_constraint_name(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> str | None:
        """Return the first violated hardware-safety constraint name."""
        return safety_attitude_constraint_name(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def all_attitude_constraint_name(
        self,
        ra: float,
        dec: float,
        utime: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> str | None:
        """Return the first violated constraint name across all built-in scopes."""
        return all_attitude_constraint_name(
            self, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )

    def _variant_state(self) -> tuple[int, ...]:
        """What a target's constraint was derived from: the identity of every
        configured component, the ephemeris and the bus frame's source."""
        return (
            *(
                id(getattr(self, name))
                for name in type(self).model_fields
                if name not in _VARIANT_IGNORED_FIELDS
            ),
            id(self._body_frame_source),
        )

    def target_science_constraint(
        self,
        science_constraint: ConstraintConfig | None,
        extra_constraint: ConstraintConfig | None,
        overrides: ConstraintOverrides | None,
    ) -> ConstraintConfig | None:
        """The explicit science constraint for one target.

        ``science_constraint`` replaces the mission's. ``overrides`` then sets
        parameters on the constraints of the types it names, wherever they are
        in the result, and ``extra_constraint`` is applied as well.
        """
        science = (
            science_constraint
            if science_constraint is not None
            else self.science_constraint
        )
        if overrides:
            found: set[str] = set()
            dumped = None if science is None else science.model_dump(mode="python")
            changed = _with_overrides(dumped, overrides, found)
            missing = sorted(set(overrides) - found)
            if missing:
                raise ValueError(
                    f"constraint_overrides names {missing}, but neither the "
                    "target's nor the mission's science_constraint holds a "
                    "constraint of that type to apply it to"
                )
            try:
                science = CombinedConstraintConfig.validate_python(changed)
            except ValidationError as error:
                raise ValueError(
                    f"constraint_overrides {overrides} does not give a valid "
                    f"science constraint: {error.errors()[0]['msg']}"
                ) from error
        return self._combine_constraints([science, extra_constraint])

    def for_target(
        self,
        key: str,
        science_constraint: ConstraintConfig | None = None,
        extra_constraint: ConstraintConfig | None = None,
        overrides: ConstraintOverrides | None = None,
    ) -> "Constraint":
        """This constraint with one target's own science constraints in place
        of the mission's explicit science constraint (see
        :meth:`target_science_constraint`). Everything else is shared.

        Targets giving the same ``key`` share one derived constraint and its
        lookup caches. It is rebuilt when a component of this constraint, its
        ephemeris or the bus frame is replaced.
        """
        state = self._variant_state()
        held = self._target_variants.entries.get(key)
        if held is not None and held[0] == state:
            return cast(Constraint, held[1])
        values = {name: getattr(self, name) for name in type(self).model_fields}
        science = self.target_science_constraint(
            science_constraint, extra_constraint, overrides
        )
        # Runtime caches belong to the derived constraint, never to the
        # mutable request whose values supplied this shared variant.
        values["science_constraint"] = (
            None
            if science is None
            else CombinedConstraintConfig.validate_python(
                science.model_dump(mode="python")
            )
        )
        variant = type(self).model_construct(**values)
        variant._body_frame_source = self._body_frame_source
        self._target_variants.entries[key] = (state, variant)
        return variant

    def instantaneous_field_of_regard(self, utime: float) -> float:
        """Calculate the instantaneous field of regard (FOR) solid angle at a given time.

        This is a simplified calculation based on the current Sun angle and panel constraint.
        A more accurate calculation would consider the actual geometry of the constraints
        and the spacecraft's orientation.

        Returns:
            FOR solid angle in steradians
        """
        assert self.ephem is not None, "Ephemeris must be set to calculate FOR"

        if self.constraint is None:
            return float(4.0 * np.pi)

        field_of_regard = self.constraint.instantaneous_field_of_regard(
            ephemeris=self.ephem,
            time=dtutcfromtimestamp(utime),
        )
        return field_of_regard

    def _in_constraint_batch_for_components(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        constraint_types: list[ConstraintConfig | None],
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        if not ras:
            return np.zeros(0, dtype=bool)

        if len(ras) != len(decs):
            raise ValueError("ras and decs must have the same length")

        if target_rolls is not None and len(target_rolls) != len(ras):
            raise ValueError(
                "target_rolls must be None or have the same length as ras and decs"
            )

        assert self.ephem is not None, (
            "Ephemeris must be set to use in_constraint_batch"
        )

        dt = self._sample_time(utime)

        # Check all constraint types and OR the results
        violations: npt.NDArray[np.bool_] | None = None
        for constraint_func in constraint_types:
            if constraint_func is None:
                continue
            result = constraint_func.in_constraint_batch(
                ephemeris=self.ephem,
                target_ras=ras,
                target_decs=decs,
                times=[dt],
                target_rolls=target_rolls,
            )
            # Result shape is (n_candidates, 1), flatten to (n_candidates,)
            result_flat = np.asarray(result).flatten()
            if violations is None:
                violations = result_flat
            else:
                violations = violations | result_flat

        return violations if violations is not None else np.zeros(len(ras), dtype=bool)

    def in_science_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
        *,
        science_in_eclipse: bool | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check imaging-quality and power-generation constraints.

        ``science_in_eclipse`` is the eclipse observing policy to apply to
        every pointing: None for the mission default, or a request's own
        from ``config.science_in_eclipse_for(obsid)`` (see
        :meth:`in_science_constraint`).
        """
        result = self._in_constraint_batch_for_components(
            ras,
            decs,
            utime,
            [
                self.sun_constraint,
                self.earth_constraint,
                self.moon_constraint,
                self.anti_sun_constraint,
                self.orbit_constraint,
                self.star_tracker_soft_constraint,
                self.science_constraint,
                self.panel_constraint,
            ],
            target_rolls=target_rolls,
        )

        if not self._science_allowed_in_eclipse(science_in_eclipse) and (
            self.in_eclipse(0, 0, utime)
        ):
            return np.ones_like(result, dtype=bool)
        return result

    def in_imaging_quality_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check imaging-quality constraints for multiple pointings."""
        return self._in_constraint_batch_for_components(
            ras,
            decs,
            utime,
            [
                self.sun_constraint,
                self.earth_constraint,
                self.moon_constraint,
                self.anti_sun_constraint,
                self.orbit_constraint,
                self.star_tracker_soft_constraint,
                self.science_constraint,
            ],
            target_rolls=target_rolls,
        )

    def in_power_generation_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check power-generation constraints for multiple pointings."""
        return self._in_constraint_batch_for_components(
            ras,
            decs,
            utime,
            [self.panel_constraint],
            target_rolls=target_rolls,
        )

    def in_ground_contact_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check ground-contact constraints for multiple pointings."""
        return self._in_constraint_batch_for_components(
            ras,
            decs,
            utime,
            [self.ground_contact_constraint],
            target_rolls=target_rolls,
        )

    def in_safety_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check hardware-safety constraints for multiple pointings."""
        return self._in_constraint_batch_for_components(
            ras,
            decs,
            utime,
            [
                self.body_safety_constraint,
                self.star_tracker_hard_constraint,
                self.radiator_hard_constraint,
                self.telescope_hard_constraint,
            ],
            target_rolls=target_rolls,
        )

    def in_hardware_safety_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check hardware-safety constraints for multiple pointings."""
        return self.in_safety_constraint_batch(
            ras, decs, utime, target_rolls=target_rolls
        )

    def in_constraint_batch(
        self,
        ras: list[float],
        decs: list[float],
        utime: float,
        target_rolls: list[float] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check all built-in attitude constraint scopes.

        Uses batch evaluation via rust_ephem's in_constraint_batch() API,
        which is much faster than repeated scalar calls for many candidates.
        """
        return self._in_constraint_batch_for_components(
            ras,
            decs,
            utime,
            [
                self.sun_constraint,
                self.earth_constraint,
                self.panel_constraint,
                self.moon_constraint,
                self.anti_sun_constraint,
                self.orbit_constraint,
                self.safety_constraint,
                self.star_tracker_hard_constraint,
                self.star_tracker_soft_constraint,
                self.radiator_hard_constraint,
                self.telescope_hard_constraint,
                self.science_constraint,
            ],
            target_rolls=target_rolls,
        )


def _attitude_scope_value(scope: str | Enum) -> str:
    if isinstance(scope, Enum):
        value = scope.value
        return value if isinstance(value, str) else str(value)
    return scope


def attitude_constraint_scope_values(scopes: Sequence[str | Enum]) -> list[str]:
    """The scopes as their values, in order and without repeats: what
    :func:`attitude_constraint_name_for_scopes` checks one after another. A
    caller that checks many times with the same scopes resolves them once
    with this and calls :func:`attitude_constraint_name_for_scope` itself."""
    return _attitude_scope_values(scopes)


def _attitude_scope_values(scopes: Sequence[str | Enum]) -> list[str]:
    values: list[str] = []
    for scope in scopes:
        value = _attitude_scope_value(scope)
        if value not in values:
            values.append(value)
    return values


def attitude_constraint_scope_label(scopes: Sequence[str | Enum]) -> str:
    """Return a stable label for a mode's configured constraint scopes."""
    values = _attitude_scope_values(scopes)
    return "+".join(values) if values else "none"


def _has_real_constraint_method(constraint: Constraint, method_name: str) -> bool:
    """Return True for real Constraint methods without triggering Mock attributes."""
    return hasattr(type(constraint), method_name)


def in_imaging_quality_attitude_constraint(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates imaging-quality constraints."""
    if constraint.in_sun(ra, dec, utime, target_roll=target_roll):
        return True
    if constraint.in_earth(ra, dec, utime, target_roll=target_roll):
        return True
    if constraint.in_moon(ra, dec, utime, target_roll=target_roll):
        return True
    if constraint.in_anti_sun(ra, dec, utime, target_roll=target_roll):
        return True
    if constraint.in_orbit(ra, dec, utime, target_roll=target_roll):
        return True
    if constraint.in_star_tracker_soft(
        ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    ):
        return True
    if _has_real_constraint_method(constraint, "in_explicit_science"):
        return bool(
            constraint.in_explicit_science(ra, dec, utime, target_roll=target_roll)
        )
    return False


def in_power_generation_attitude_constraint(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates power-generation constraints."""
    return constraint.in_panel(ra, dec, utime, target_roll=target_roll)


def in_ground_contact_attitude_constraint(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates ground-contact constraints."""
    return constraint.in_ground_contact(ra, dec, utime, target_roll=target_roll)


def in_hardware_safety_attitude_constraint(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates hardware-safety constraints."""
    if _has_real_constraint_method(constraint, "in_explicit_safety"):
        if constraint.in_explicit_safety(ra, dec, utime, target_roll=target_roll):
            return True
    if constraint.in_star_tracker_hard(
        ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    ):
        return True
    if constraint.in_radiator_hard(ra, dec, utime, target_roll=target_roll):
        return True
    if constraint.in_telescope_hard(ra, dec, utime, target_roll=target_roll):
        return True
    return False


def in_attitude_constraint_scope(
    constraint: Constraint,
    scope: str | Enum,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates one configured scope."""
    scope_value = _attitude_scope_value(scope)
    if scope_value == AttitudeConstraintScope.HARDWARE_SAFETY.value:
        return in_hardware_safety_attitude_constraint(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.IMAGING_QUALITY.value:
        return in_imaging_quality_attitude_constraint(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.POWER_GENERATION.value:
        return in_power_generation_attitude_constraint(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.GROUND_CONTACT.value:
        return in_ground_contact_attitude_constraint(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    raise ValueError(f"Unknown attitude constraint scope: {scope_value!r}")


def in_attitude_constraint_scopes(
    constraint: Constraint,
    scopes: Sequence[str | Enum],
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates any configured scope."""
    return any(
        in_attitude_constraint_scope(
            constraint,
            scope,
            ra,
            dec,
            utime,
            target_roll=target_roll,
            acs_mode=acs_mode,
        )
        for scope in scopes
    )


def in_science_attitude_constraint(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates science helper constraints."""
    return in_attitude_constraint_scopes(
        constraint,
        [
            AttitudeConstraintScope.IMAGING_QUALITY,
            AttitudeConstraintScope.POWER_GENERATION,
        ],
        ra,
        dec,
        utime,
        target_roll=target_roll,
        acs_mode=acs_mode,
    )


def in_safety_attitude_constraint(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if an attitude violates hardware-safety constraints."""
    return in_hardware_safety_attitude_constraint(
        constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    )


def in_all_attitude_constraint_scopes(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> bool:
    """Return True if any built-in attitude scope is violated."""
    return in_attitude_constraint_scopes(
        constraint,
        [
            AttitudeConstraintScope.HARDWARE_SAFETY,
            AttitudeConstraintScope.IMAGING_QUALITY,
            AttitudeConstraintScope.POWER_GENERATION,
            AttitudeConstraintScope.GROUND_CONTACT,
        ],
        ra,
        dec,
        utime,
        target_roll=target_roll,
        acs_mode=acs_mode,
    )


def imaging_quality_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated imaging-quality constraint name."""
    if constraint.in_sun(ra, dec, utime, target_roll=target_roll):
        return "Sun"
    if constraint.in_earth(ra, dec, utime, target_roll=target_roll):
        return "Earth Limb"
    if constraint.in_moon(ra, dec, utime, target_roll=target_roll):
        return "Moon"
    if constraint.in_anti_sun(ra, dec, utime, target_roll=target_roll):
        return "Anti-Sun"
    if constraint.in_orbit(ra, dec, utime, target_roll=target_roll):
        return "Orbit"
    if constraint.in_star_tracker_soft(
        ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    ):
        return "ST Soft"
    if _has_real_constraint_method(constraint, "in_explicit_science"):
        if constraint.in_explicit_science(ra, dec, utime, target_roll=target_roll):
            return "Science"
    return None


def imaging_quality_attitude_constraint_names(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return all violated imaging-quality constraint names."""
    names = []
    if constraint.in_sun(ra, dec, utime, target_roll=target_roll):
        names.append("Sun")
    if constraint.in_earth(ra, dec, utime, target_roll=target_roll):
        names.append("Earth Limb")
    if constraint.in_moon(ra, dec, utime, target_roll=target_roll):
        names.append("Moon")
    if constraint.in_anti_sun(ra, dec, utime, target_roll=target_roll):
        names.append("Anti-Sun")
    if constraint.in_orbit(ra, dec, utime, target_roll=target_roll):
        names.append("Orbit")
    if constraint.in_star_tracker_soft(
        ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    ):
        names.append("ST Soft")
    if _has_real_constraint_method(constraint, "in_explicit_science"):
        if constraint.in_explicit_science(ra, dec, utime, target_roll=target_roll):
            names.append("Science")
    return names


def power_generation_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated power-generation constraint name."""
    if constraint.in_panel(ra, dec, utime, target_roll=target_roll):
        return "Panel"
    return None


def power_generation_attitude_constraint_names(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return all violated power-generation constraint names."""
    if constraint.in_panel(ra, dec, utime, target_roll=target_roll):
        return ["Panel"]
    return []


def ground_contact_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated ground-contact constraint name."""
    if constraint.in_ground_contact(ra, dec, utime, target_roll=target_roll):
        return "Ground Contact"
    return None


def ground_contact_attitude_constraint_names(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return all violated ground-contact constraint names."""
    if constraint.in_ground_contact(ra, dec, utime, target_roll=target_roll):
        return ["Ground Contact"]
    return []


def hardware_safety_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated hardware-safety constraint name."""
    if _has_real_constraint_method(constraint, "in_explicit_safety"):
        if constraint.in_explicit_safety(ra, dec, utime, target_roll=target_roll):
            return "Safety"
    if constraint.in_star_tracker_hard(
        ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    ):
        return "ST Hard"
    if constraint.in_radiator_hard(ra, dec, utime, target_roll=target_roll):
        return "Radiator Hard"
    if constraint.in_telescope_hard(ra, dec, utime, target_roll=target_roll):
        return "Telescope Hard"
    return None


def hardware_safety_attitude_constraint_names(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return all violated hardware-safety constraint names."""
    names = []
    if _has_real_constraint_method(constraint, "in_explicit_safety"):
        if constraint.in_explicit_safety(ra, dec, utime, target_roll=target_roll):
            names.append("Safety")
    if constraint.in_star_tracker_hard(
        ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    ):
        names.append("ST Hard")
    if constraint.in_radiator_hard(ra, dec, utime, target_roll=target_roll):
        names.append("Radiator Hard")
    if constraint.in_telescope_hard(ra, dec, utime, target_roll=target_roll):
        names.append("Telescope Hard")
    return names


def attitude_constraint_name_for_scope(
    constraint: Constraint,
    scope: str | Enum,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the violated constraint name for one configured scope."""
    scope_value = _attitude_scope_value(scope)
    if scope_value == AttitudeConstraintScope.HARDWARE_SAFETY.value:
        return hardware_safety_attitude_constraint_name(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.IMAGING_QUALITY.value:
        return imaging_quality_attitude_constraint_name(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.POWER_GENERATION.value:
        return power_generation_attitude_constraint_name(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.GROUND_CONTACT.value:
        return ground_contact_attitude_constraint_name(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    raise ValueError(f"Unknown attitude constraint scope: {scope_value!r}")


def attitude_constraint_names_for_scope(
    constraint: Constraint,
    scope: str | Enum,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return all violated constraint names for one configured scope."""
    scope_value = _attitude_scope_value(scope)
    if scope_value == AttitudeConstraintScope.HARDWARE_SAFETY.value:
        return hardware_safety_attitude_constraint_names(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.IMAGING_QUALITY.value:
        return imaging_quality_attitude_constraint_names(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.POWER_GENERATION.value:
        return power_generation_attitude_constraint_names(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    if scope_value == AttitudeConstraintScope.GROUND_CONTACT.value:
        return ground_contact_attitude_constraint_names(
            constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
        )
    raise ValueError(f"Unknown attitude constraint scope: {scope_value!r}")


def attitude_constraint_name_for_scopes(
    constraint: Constraint,
    scopes: Sequence[str | Enum],
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated constraint name for configured scopes."""
    for scope in _attitude_scope_values(scopes):
        name = attitude_constraint_name_for_scope(
            constraint,
            scope,
            ra,
            dec,
            utime,
            target_roll=target_roll,
            acs_mode=acs_mode,
        )
        if name is not None:
            return name
    return None


def attitude_constraint_names_for_scopes(
    constraint: Constraint,
    scopes: Sequence[str | Enum],
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return all violated constraint names for configured scopes."""
    names = []
    for scope in _attitude_scope_values(scopes):
        names.extend(
            attitude_constraint_names_for_scope(
                constraint,
                scope,
                ra,
                dec,
                utime,
                target_roll=target_roll,
                acs_mode=acs_mode,
            )
        )
    return names


def mounted_science_attitude_constraint_names(
    constraint: Constraint,
    scopes: Sequence[str | Enum],
    science_attitude: tuple[float, float, float],
    spacecraft_attitude: tuple[float, float, float],
    utime: float,
    acs_mode: ACSMode | int | None = None,
) -> list[str]:
    """Return violations with science and bus constraints in their native frames."""
    science_ra, science_dec, science_roll = science_attitude
    body_ra, body_dec, body_roll = spacecraft_attitude
    names: list[str] = []
    for scope in _attitude_scope_values(scopes):
        if scope != AttitudeConstraintScope.IMAGING_QUALITY.value:
            names.extend(
                attitude_constraint_names_for_scope(
                    constraint,
                    scope,
                    body_ra,
                    body_dec,
                    utime,
                    target_roll=body_roll,
                    acs_mode=acs_mode,
                )
            )
            continue

        for violated, name in (
            (constraint.in_sun(science_ra, science_dec, utime), "Sun"),
            (constraint.in_earth(science_ra, science_dec, utime), "Earth Limb"),
            (constraint.in_moon(science_ra, science_dec, utime), "Moon"),
            (constraint.in_anti_sun(science_ra, science_dec, utime), "Anti-Sun"),
            (constraint.in_orbit(science_ra, science_dec, utime), "Orbit"),
        ):
            if violated:
                names.append(name)
        if constraint.in_star_tracker_soft(
            body_ra,
            body_dec,
            utime,
            target_roll=body_roll,
            acs_mode=acs_mode,
        ):
            names.append("ST Soft")
        if _has_real_constraint_method(constraint, "in_explicit_science"):
            science_config = constraint.science_constraint
            body_relative = (
                science_config is not None
                and constraint._contains_boresight_offset(science_config)
            )
            attitude = spacecraft_attitude if body_relative else science_attitude
            if constraint.in_explicit_science(
                attitude[0],
                attitude[1],
                utime,
                target_roll=attitude[2],
            ):
                names.append("Science")
    return names


def science_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated science helper constraint name."""
    return attitude_constraint_name_for_scopes(
        constraint,
        [
            AttitudeConstraintScope.IMAGING_QUALITY,
            AttitudeConstraintScope.POWER_GENERATION,
        ],
        ra,
        dec,
        utime,
        target_roll=target_roll,
        acs_mode=acs_mode,
    )


def safety_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated hardware-safety constraint name."""
    return hardware_safety_attitude_constraint_name(
        constraint, ra, dec, utime, target_roll=target_roll, acs_mode=acs_mode
    )


def all_attitude_constraint_name(
    constraint: Constraint,
    ra: float,
    dec: float,
    utime: float,
    target_roll: float | None = None,
    acs_mode: ACSMode | int | None = None,
) -> str | None:
    """Return the first violated constraint name across all built-in scopes."""
    return attitude_constraint_name_for_scopes(
        constraint,
        [
            AttitudeConstraintScope.HARDWARE_SAFETY,
            AttitudeConstraintScope.IMAGING_QUALITY,
            AttitudeConstraintScope.POWER_GENERATION,
            AttitudeConstraintScope.GROUND_CONTACT,
        ],
        ra,
        dec,
        utime,
        target_roll=target_roll,
        acs_mode=acs_mode,
    )


def in_attitude_constraint_scopes_batch(
    constraint: Constraint,
    scopes: Sequence[str | Enum],
    ras: list[float],
    decs: list[float],
    utime: float,
    target_rolls: list[float] | None = None,
) -> npt.NDArray[np.bool_]:
    """Check multiple pointings against configured scopes."""
    violations: npt.NDArray[np.bool_] = np.zeros(len(ras), dtype=bool)
    for scope in _attitude_scope_values(scopes):
        if scope == AttitudeConstraintScope.HARDWARE_SAFETY.value:
            scoped = constraint.in_hardware_safety_constraint_batch(
                ras, decs, utime, target_rolls=target_rolls
            )
        elif scope == AttitudeConstraintScope.IMAGING_QUALITY.value:
            scoped = constraint.in_imaging_quality_constraint_batch(
                ras, decs, utime, target_rolls=target_rolls
            )
        elif scope == AttitudeConstraintScope.POWER_GENERATION.value:
            scoped = constraint.in_power_generation_constraint_batch(
                ras, decs, utime, target_rolls=target_rolls
            )
        elif scope == AttitudeConstraintScope.GROUND_CONTACT.value:
            scoped = constraint.in_ground_contact_constraint_batch(
                ras, decs, utime, target_rolls=target_rolls
            )
        else:
            raise ValueError(f"Unknown attitude constraint scope: {scope!r}")
        violations = violations | scoped
    return violations


class DefaultConstraint(Constraint):
    """Default mission imaging and power-generation constraint set."""

    sun_constraint: ConstraintConfig | None = Field(
        default_factory=_default_sun_constraint,
        description="Sun constraint configuration",
    )
    anti_sun_constraint: ConstraintConfig | None = Field(
        default_factory=_default_anti_sun_constraint,
        description="Anti-sun constraint configuration",
    )
    moon_constraint: ConstraintConfig | None = Field(
        default_factory=_default_moon_constraint,
        description="Moon constraint configuration",
    )
    earth_constraint: ConstraintConfig | None = Field(
        default_factory=_default_earth_constraint,
        description="Earth constraint configuration",
    )
    panel_constraint: ConstraintConfig | None = Field(
        default_factory=_default_panel_constraint,
        description="Solar panel constraint configuration",
    )

    def in_constraint_count(
        self,
        ra: float,
        dec: float,
        time: float,
        target_roll: float | None = None,
        acs_mode: ACSMode | int | None = None,
    ) -> int:
        count = 0
        if self.in_sun(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_moon(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_anti_sun(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_orbit(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_earth(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_panel(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_explicit_science(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_explicit_safety(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_ground_contact(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_star_tracker_hard(
            ra=ra, dec=dec, time=time, target_roll=target_roll, acs_mode=acs_mode
        ):
            count += 2
        if self.in_star_tracker_soft(
            ra=ra, dec=dec, time=time, target_roll=target_roll, acs_mode=acs_mode
        ):
            count += 2
        if self.in_radiator_hard(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        if self.in_telescope_hard(ra=ra, dec=dec, time=time, target_roll=target_roll):
            count += 2
        return count
