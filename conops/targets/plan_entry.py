from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from typing import ClassVar, Literal

import numpy as np
import rust_ephem
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)
from rust_ephem.constraints import CombinedConstraintConfig, ConstraintConfig

from ..common import givename, unixtime2date, unixtime_from
from ..common.enums import ACSMode, ObsType
from ..common.vector import (
    attitude_to_quat,
    quat_to_attitude,
    quaternion_attitude_delta,
)
from ..config import (
    AttitudeControlSystem,
    Constraint,
    Instrument,
    MissionConfig,
    ScienceData,
    SpacecraftFrame,
    Telescope,
)
from ..config.acs import scheduled_slew_time
from ..config.constraint import (
    AttitudeConstraintScope,
    ConstraintOverrides,
    attitude_constraint_names_for_scopes,
    mounted_science_attitude_constraint_names,
)
from ..config.data_storage import RecorderView
from ..config.observation_timing import ObservationTiming, timing_for
from ..simulation.saa import SAA
from .track import (
    TrackPoint,
    position_along,
    positions_along,
    rate_along,
    validate_track,
)

BodyAxis = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
RollSource = Literal["planned", "defaulted_from_unconstrained_sentinel"]


def _cardinal_body_axis(vector: tuple[float, float, float]) -> BodyAxis | None:
    axes: dict[BodyAxis, tuple[float, float, float]] = {
        "+X": (1.0, 0.0, 0.0),
        "-X": (-1.0, 0.0, 0.0),
        "+Y": (0.0, 1.0, 0.0),
        "-Y": (0.0, -1.0, 0.0),
        "+Z": (0.0, 0.0, 1.0),
        "-Z": (0.0, 0.0, -1.0),
    }
    for name, axis in axes.items():
        if np.allclose(vector, axis, atol=1e-10):
            return name
    return None


class AttitudeRotationConventionSchema(BaseModel):
    """Machine-readable attitude rotation convention."""

    representation: Literal["quaternion"] = "quaternion"
    direction: Literal["inertial_to_body"] = "inertial_to_body"
    order: Literal["wxyz"] = "wxyz"
    quaternion_product: Literal["hamilton"] = "hamilton"
    vector_action: Literal["q_v_q_conjugate"] = "q_v_q_conjugate"


class AttitudeRotationSchema(AttitudeRotationConventionSchema):
    """Generic attitude rotation representation."""

    values: tuple[float, float, float, float]


def extra_data_gb(
    entry: object, config: MissionConfig | RecorderView | None = None
) -> float:
    """Data ``entry`` puts on the recorder once beyond its science, or 0 for
    an object that cannot say, such as a test double."""
    if isinstance(config, RecorderView):
        return config.extra_data_gb(entry)
    extra = getattr(entry, "extra_data_gb", None)
    value = extra() if callable(extra) else None
    return float(value) if isinstance(value, (int, float)) else 0.0


def instrument_modes_of(entry: object) -> dict[str, str] | None:
    """The instrument modes in effect for ``entry``, or None for an object
    that cannot say, such as a test double: every instrument then generates."""
    modes = getattr(entry, "effective_instrument_modes", None)
    resolved = modes() if callable(modes) else None
    return resolved if isinstance(resolved, dict) else None


def observing_constraint_of(target: object, mission: Constraint) -> Constraint:
    """The constraint ``target`` is observed under: its own where it has one
    (see :meth:`PlanEntry.observing_constraint`), and ``mission`` otherwise."""
    if isinstance(target, PlanEntry) and target.has_own_constraints():
        own = target.observing_constraint()
        if own is not None:
            return own
    return mission


class AttitudePointingSchema(BaseModel):
    """Pointing parameters used to generate a target attitude."""

    ra_deg: float
    dec_deg: float
    roll_deg: float
    instrument_name: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    boresight_axis: BodyAxis | None = "+X"
    boresight_body: tuple[float, float, float] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    roll_axis: BodyAxis | None = "+X"
    roll_convention: Literal["right_handed_body_rotation"] = (
        "right_handed_body_rotation"
    )
    roll_reference_axis: BodyAxis | None = "+Z"
    roll_reference_body: tuple[float, float, float] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    roll_reference: Literal["projected_celestial_north"] = "projected_celestial_north"
    roll_source: RollSource = "planned"


class TargetAttitudeSchema(BaseModel):
    """Commanded target attitude for a fixed-attitude plan entry."""

    frame: Literal["GCRS"] = "GCRS"
    body_frame: Literal["COAST_BODY"] = "COAST_BODY"
    rotation: AttitudeRotationSchema
    pointing: AttitudePointingSchema


class ActivityInterruption(BaseModel):
    """An emergency override and the disposition of unexecuted activity time."""

    model_config = ConfigDict(frozen=True)
    time: float
    reason: Literal["emergency_recharge"] = "emergency_recharge"
    remaining_seconds: float = Field(ge=0)
    disposition: Literal["resume", "restart"]


class PlanEntry(BaseModel):
    """Class to define a entry in the Plan"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    EXECUTION_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "begin",
            "end",
            "slewtime",
            "insaa",
            "roll",
            "slewdist",
            "great_circle_deg",
            "done",
            "exposure",
            "exporig",
            "target_attitude",
            "isat",
            "obstype",
            "collection_begin",
            "collection_end",
            "spacecraft_attitude",
            "visit",
            "slewpath",
            # Contact and tracking end points are run state too.
            "station",
            "station_lat_deg",
            "station_lon_deg",
            "station_alt_m",
            "contact_begin",
            "contact_end",
            "activity_hold_begin",
            "activity_hold_end",
            "track_start_ra",
            "track_start_dec",
            "track_start_roll",
            "track_end_ra",
            "track_end_dec",
            "track_end_roll",
            "contact_ingress",
        }
    )
    """The fields a run fills in as it schedules and executes an entry; a
    request written to a program file leaves them out."""

    kind: Literal["entry"] = Field(
        default="entry",
        description="The entry's class, for a file to read it back as that class",
    )

    _STATIC_TARGET_OBSTYPES: ClassVar[frozenset[ObsType]] = frozenset(
        {ObsType.PPT, ObsType.AT, ObsType.TOO}
    )

    config: MissionConfig | None = Field(default=None, exclude=True)
    constraint: Constraint | None = Field(default=None, exclude=True)
    acs_config: AttitudeControlSystem | None = Field(default=None, exclude=True)
    ephem: rust_ephem.Ephemeris | None = Field(default=None, exclude=True)
    name: str = ""
    instrument_name: str | None = None
    instrument_modes: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
        description=(
            "The instruments this observation uses and the mode each is in, "
            "by name; instruments not named idle. Empty: the instrument the "
            "observation names, or every instrument with modes, in SCIENCE"
        ),
    )
    science_constraint: ConstraintConfig | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "A constraint on observing this target that replaces the mission's "
            "explicit science constraint (constraint.science_constraint) while "
            "this target is observed. None: the mission's applies"
        ),
    )
    extra_constraint: ConstraintConfig | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "A constraint on observing this target applied in addition to "
            "every other science constraint: the target is not observed where "
            "it is violated"
        ),
    )
    constraint_overrides: ConstraintOverrides = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
        description=(
            "Parameter values for this target, by rust_ephem constraint type "
            "and then by parameter name: each is set on every constraint of "
            "that type in the science constraint that applies to this target. "
            "{'stray_light': {'max_ratio': 0.5}} gives the target its own "
            "stray-light limit. Empty: every constraint keeps its own values"
        ),
    )
    science_data: dict[str, ScienceData] = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
        description=(
            "Science data observing this target generates, keyed by instrument "
            "name; instruments not named generate their configured science data"
        ),
    )
    fixed_data_gb: float = Field(
        default=0.0,
        ge=0.0,
        exclude_if=lambda v: v == 0.0,
        description=(
            "Data this entry puts on the recorder once, beyond any science: a "
            "scheduled activity's frames, for instance"
        ),
    )
    desaturation: bool = Field(
        default=False,
        exclude_if=lambda v: v is False,
        description=(
            "Whether this activity entry is a thruster momentum dump, after "
            "which the wheels hold the dump's residual"
        ),
    )
    activity_hold_begin: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Full activity hold start, including any part before this run",
    )
    safe_hold: bool = Field(default=False, exclude_if=lambda v: v is False)
    activity_resumed: bool = Field(default=False, exclude_if=lambda v: v is False)
    activity_interruption: ActivityInterruption | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    activity_hold_end: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Full activity hold end, including any part after this run",
    )
    activity_requires_stationary: bool = Field(
        default=False,
        exclude_if=lambda v: v is False,
        description=(
            "Whether this activity reserves a stationary hold after ingress; "
            "slewing or an unexpected hold mode violates the plan"
        ),
    )
    own_timing: ObservationTiming | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "This observation's own setup, cleanup and handoff budgets, with "
            "their calibration steps, in place of its category's: a long dark "
            "after one deep field, for instance. None: the category's"
        ),
    )
    ra: float = 0.0
    dec: float = 0.0
    roll: float = -1.0
    track: list[TrackPoint] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "The target's sky position at a series of times, for a target "
            "that moves across the sky: its pointing is taken from the track "
            "at the end of the slew to it, and the attitude follows the track "
            "while it is observed. Empty for a fixed target"
        ),
    )
    spacecraft_attitude: tuple[float, float, float] | None = None
    begin: float = 0  # start of window, not observation
    slewtime: int = 0
    slew_rate_fraction: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        exclude_if=lambda v: v == 1.0,
        description=(
            "The fraction of the configured slew rates the slew into this "
            "entry is flown at, where its momentum does not fit the wheels at "
            "full rate; acceleration and settling are unchanged"
        ),
    )
    insaa: int = 0
    end: float = 0
    collection_begin: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    collection_end: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    obsid: int = 0
    station: str | None = None
    station_lat_deg: float | None = None
    station_lon_deg: float | None = None
    station_alt_m: float | None = None
    contact_begin: float | None = None
    contact_end: float | None = None
    track_start_ra: float | None = None
    track_start_dec: float | None = None
    track_start_roll: float | None = None
    track_end_ra: float | None = None
    track_end_dec: float | None = None
    track_end_roll: float | None = None
    contact_ingress: Literal["reposition"] | None = None
    """How a contact's ingress is flown where not as a ``PASS`` slew: as a
    reposition, in ``SLEWING`` and then holding in ``IDLE`` until the contact."""
    saa: SAA | None = Field(default=None, exclude=True)
    merit: float = 101
    step: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The sequence step this entry observes, for a sequence target",
    )
    visit_begin: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The first step's slew start, shared by every entry in a sequence visit",
    )
    calibration: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description="Whether this entry is a calibration step, collecting no science",
    )
    visit: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Which of its target's visit windows this entry observes in, "
            "from 0, for a target with visit windows"
        ),
    )
    windows: list[list[float]] = Field(default_factory=list, exclude=True)
    obstype: ObsType = ObsType.PPT
    slewpath: tuple[list[float], list[float]] = Field(
        default_factory=lambda: ([], []), exclude=True
    )
    slewdist: float = 0.0
    great_circle_deg: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The great-circle angle between the pointings the entry's slew "
            "joins, in degrees, beside slewdist, the rotation flown; what a "
            "slew requirement class is written in. None where it was not "
            "recorded, as in a plan written before the field existed"
        ),
    )
    ss_min: float = 1000
    ss_max: float = 1e6
    _exptime: float | None = PrivateAttr(default=None)
    _exporig: float | None = PrivateAttr(default=None)
    _collected_seconds: float = PrivateAttr(default=0.0)
    _calibration_seconds: float = PrivateAttr(default=0.0)
    _step_timing: ObservationTiming | None = PrivateAttr(default=None)
    _last_collection_time: float | None = PrivateAttr(default=None)
    _interruptions: list[float] = PrivateAttr(default_factory=list)
    _serialized_target_attitude: TargetAttitudeSchema | None = PrivateAttr(default=None)
    _frame_telescope: Telescope | None = PrivateAttr(default=None)
    _own_constraints: tuple[str | None, str | None, str, str] | None = PrivateAttr(
        default=None
    )
    """The entry's own constraints as serialized values, and their shared
    key (see :meth:`observing_constraint`)."""
    _frame_axes: (
        tuple[tuple[float, float, float], tuple[float, float, float]] | None
    ) = PrivateAttr(default=None)

    def __deepcopy__(self, memo: dict[int, object] | None = None) -> PlanEntry:
        """Copy request constraints without their native evaluation caches."""
        if memo is None:
            memo = {}
        for constraint in (self.science_constraint, self.extra_constraint):
            if constraint is not None and id(constraint) not in memo:
                memo[id(constraint)] = CombinedConstraintConfig.validate_python(
                    constraint.model_dump(mode="python")
                )
        return super().__deepcopy__(memo)

    @model_validator(mode="wrap")
    @classmethod
    def _restore_computed_fields_from_input(
        cls, data: object, handler: ModelWrapValidatorHandler[PlanEntry]
    ) -> PlanEntry:
        """Restore serialized computed fields into their private backing state.

        Computed fields serialize out via ``model_dump()`` but are otherwise
        dropped as unrecognized input during validation. Preserve the fields
        that must survive a load followed by another export.
        """
        exptime = data.get("exptime") if isinstance(data, dict) else None
        exporig = data.get("exporig") if isinstance(data, dict) else None
        target_attitude = (
            data.get("target_attitude") if isinstance(data, dict) else None
        )
        instance = handler(data)
        if exptime is not None:
            instance._exptime = exptime
            # Without run state, the original exposure is the exposure.
            if exporig is None:
                instance._exporig = exptime
        if exporig is not None:
            instance._exporig = exporig
        if target_attitude is not None:
            instance._serialized_target_attitude = (
                target_attitude
                if isinstance(target_attitude, TargetAttitudeSchema)
                else TargetAttitudeSchema.model_validate(target_attitude)
            )
        return instance

    @model_validator(mode="after")
    def _derive_from_config(self) -> PlanEntry:
        """Populate constraint/ephem/acs_config from config, when not already set."""
        if self.config is None:
            return self
        if self.science_data:
            unknown = set(self.science_data) - {
                instrument.name for instrument in self.config.payload.instruments
            }
            if unknown:
                raise ValueError(
                    f"science data for unconfigured instruments: {sorted(unknown)}"
                )
        if self.constraint is None:
            self.constraint = self.config.constraint
        assert self.constraint is not None, "Constraint must be set for PlanEntry class"
        if self.has_own_constraints():
            # A value with no constraint to apply it to is reported here, when
            # the entry is made, and not during a run.
            self.observing_constraint()
        if self.ephem is None:
            self.ephem = self.constraint.ephem
        assert self.ephem is not None, "Ephemeris must be set for PlanEntry class"
        if self.acs_config is None:
            self.acs_config = self.config.spacecraft_bus.attitude_control
        assert self.acs_config is not None, "ACS config must be set for PlanEntry class"
        return self

    @model_validator(mode="after")
    def _validate_time_ordering(self) -> PlanEntry:
        """Check begin/end and contact_begin/contact_end ordering.

        Only runs at construction: validate_assignment is disabled on this
        model (see model_config above), so begin/end set individually via
        post-construction attribute assignment - the common pattern used
        throughout the scheduler/DITL code - are not re-checked here.
        """
        if self.begin > self.end:
            raise ValueError(f"begin ({self.begin}) must be <= end ({self.end})")
        if (self.collection_begin is None) != (self.collection_end is None):
            raise ValueError(
                "collection_begin and collection_end must be provided together"
            )
        if self.collection_begin is not None and self.collection_end is not None:
            if (
                not self.begin
                <= self.collection_begin
                <= self.collection_end
                <= self.end
            ):
                raise ValueError(
                    "collection interval must lie inside the task interval"
                )
        if (
            self.contact_begin is not None
            and self.contact_end is not None
            and self.contact_begin > self.contact_end
        ):
            raise ValueError(
                f"contact_begin ({self.contact_begin}) must be <= "
                f"contact_end ({self.contact_end})"
            )
        return self

    @field_validator(
        "begin",
        "end",
        "contact_begin",
        "contact_end",
        "collection_begin",
        "collection_end",
        mode="before",
    )
    @classmethod
    def _coerce_time(cls, v: float | int | str | datetime | None) -> float | None:
        """Accept Unix timestamps, datetimes (naive means UTC) or ISO-8601 strings."""
        return None if v is None else unixtime_from(v)

    @field_serializer(
        "begin",
        "end",
        "contact_begin",
        "contact_end",
        "collection_begin",
        "collection_end",
    )
    def _serialize_time(self, v: float | None) -> str | None:
        if v is None:
            return None
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @property
    def activity_mode(self) -> ACSMode:
        """The ACS mode during the stationary part of this activity."""
        if self.safe_hold:
            return ACSMode.SAFE
        return ACSMode.DESAT if self.desaturation else ACSMode.ACTIVITY

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exptime(self) -> float | None:
        return self._exptime

    @exptime.setter
    def exptime(self, t: float) -> None:
        if self._exptime is None:
            self._exporig = t
        self._exptime = t

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exporig(self) -> float | None:
        return self._exporig

    def __str__(self) -> str:
        return f"{unixtime2date(self.begin)} Target: {self.name} ({self.obsid}) Exp: {self.exposure}s "

    @property
    def activity_partial(self) -> bool:
        """Whether this entry covers only part of its full activity hold."""
        return (
            self.activity_resumed
            or self.activity_interruption is not None
            or (
                self.activity_hold_begin is not None
                and float(self.begin) > self.activity_hold_begin
            )
            or (
                self.activity_hold_end is not None
                and float(self.end) < self.activity_hold_end
            )
        )

    @property
    def activity_finishes(self) -> bool:
        """Whether the activity reached the full hold's end without interruption.

        Legacy entries without hold metadata retain their original meaning:
        their entry end is the activity's completion time.
        """
        return self.activity_interruption is None and (
            self.activity_hold_end is None or float(self.end) >= self.activity_hold_end
        )

    @property
    def collected_seconds(self) -> float:
        """Science collection credited to this target so far."""
        return self._collected_seconds

    @property
    def last_collection_time(self) -> float | None:
        """When this target last collected science, or None if never."""
        return self._last_collection_time

    def record_collection(
        self, utime: float, seconds: float, *, step: float = 0.0
    ) -> None:
        """Credit executed science collection to this target.

        Reduces the remaining exposure time and records when the target was
        last observed. A remainder shorter than ``step``, the step the
        simulation runs at, ends the target: it is rounding, not science.
        Not so while the remainder is more than the target has collected: a
        request shorter than two steps, cut short before half of it, still
        owes the rest.

        Args:
            utime: Time the collection ended.
            seconds: Seconds of science collected.
            step: The simulation step, in seconds; 0 keeps any remainder.
        """
        if seconds <= 0:
            return
        self._collected_seconds += seconds
        if self.exptime is not None:
            self.exptime = max(0, self.exptime - seconds)
            if 0 < self.exptime < min(step, self._collected_seconds):
                # A remainder shorter than a simulation step is rounding,
                # unless it is most of the request.
                self.exptime = 0
        self._last_collection_time = utime

    @property
    def step_timing(self) -> ObservationTiming | None:
        """The budgets this entry pays as a step of a sequence visit, where
        it is one: set by :meth:`Pointing.step_pointing`; None otherwise."""
        return self._step_timing

    @property
    def calibration_seconds(self) -> float:
        """Calibration time taken on this target so far, in a sequence."""
        return self._calibration_seconds

    def record_calibration(self, utime: float, seconds: float) -> None:
        """Count executed calibration time against this target: it is not
        science, so the exposure is not reduced."""
        if seconds <= 0:
            return
        self._calibration_seconds += seconds
        self._last_collection_time = utime

    @property
    def snapshot_min_seconds(self) -> float:
        """The least a snapshot of this target may collect; see
        :func:`snapshot_min_seconds`."""
        return snapshot_min_seconds(self)

    @property
    def interruptions(self) -> tuple[float, ...]:
        """When this target's observations were cut short, in order."""
        return tuple(self._interruptions)

    def record_interruption(self, utime: float) -> None:
        """Record that an observation of this target was cut short at ``utime``."""
        self._interruptions.append(utime)

    def end_visit_attempt(self) -> None:
        """The observation under way has ended. Nothing to do without visit
        windows; see :meth:`Pointing.end_visit_attempt`."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exposure(self) -> int:
        if (
            self.obstype == ObsType.GSP
            and self.contact_begin is not None
            and self.contact_end is not None
        ):
            contact_start = max(float(self.contact_begin), float(self.begin))
            return max(0, int(self.contact_end - contact_start))
        if self.collection_begin is not None and self.collection_end is not None:
            exposure = (
                min(self.end, self.collection_end)
                - max(self.begin, self.collection_begin)
                - self.insaa
            )
        else:
            exposure = self.end - self.begin - self.slewtime - self.insaa
        return max(0, int(exposure))  # always an integer number of seconds

    @exposure.setter
    def exposure(self, value: float) -> None:
        """Accept legacy assignment; exposure is derived from the collection window."""
        pass

    @property
    def observation_timing(self) -> ObservationTiming:
        """This observation's setup, cleanup and handoff budgets: its own
        where it has them, else its category's under its configuration (see
        :func:`~conops.config.observation_timing.timing_for`)."""
        if self.own_timing is not None:
            return self.own_timing
        return timing_for(self.config, int(self.obsid))

    def set_collection_window(self, timing: ObservationTiming) -> None:
        """Record the planned collection interval without changing the task boundary."""
        if self.obstype not in self._STATIC_TARGET_OBSTYPES:
            return
        self.collection_begin, self.collection_end = timing.collection_window(
            self.begin, self.slewtime, self.end
        )

    def collection_interval_between(
        self, begin: float, end: float
    ) -> tuple[float, float]:
        """Intersect one time interval with this observation's collection window.

        Returns the (start, stop) of the overlap; stop == start when empty.
        """
        start = (
            self.collection_begin
            if self.collection_begin is not None
            else self.begin + max(0.0, float(self.slewtime))
        )
        stop = self.collection_end if self.collection_end is not None else self.end
        overlap_start = max(begin, start, self.begin)
        return overlap_start, max(overlap_start, min(end, stop, self.end))

    def collection_seconds_between(self, begin: float, end: float) -> float:
        """Seconds of overlap between one interval and the collection window."""
        start, stop = self.collection_interval_between(begin, end)
        return stop - start

    @computed_field  # type: ignore[prop-decorator]
    @property
    def target_attitude(self) -> TargetAttitudeSchema | None:
        """Physical body attitude generated for a fixed science target."""
        if self.obstype not in self._STATIC_TARGET_OBSTYPES:
            return None

        roll_deg = float(self.roll)
        roll_source: RollSource = "planned"
        if roll_deg == -1.0:
            roll_deg = 0.0
            roll_source = "defaulted_from_unconstrained_sentinel"

        telescope = self.science_telescope()
        if (
            telescope is None
            and self.config is None
            and self._serialized_target_attitude is not None
        ):
            return self._serialized_target_attitude
        if self.spacecraft_attitude is not None:
            body_attitude = self.spacecraft_attitude
        elif telescope is not None:
            body_attitude = telescope.target_body_attitude(self.ra, self.dec, roll_deg)
        else:
            body_attitude = (self.ra, self.dec, roll_deg)

        quat = attitude_to_quat(*body_attitude)
        boresight_body = telescope.boresight if telescope is not None else None
        roll_reference_body = (
            telescope.mounting.roll_reference_body if telescope is not None else None
        )
        return TargetAttitudeSchema(
            rotation=AttitudeRotationSchema(
                values=(
                    float(quat[0]),
                    float(quat[1]),
                    float(quat[2]),
                    float(quat[3]),
                )
            ),
            pointing=AttitudePointingSchema(
                ra_deg=float(self.ra),
                dec_deg=float(self.dec),
                roll_deg=roll_deg,
                instrument_name=self.science_instrument_name(),
                boresight_axis=(
                    _cardinal_body_axis(boresight_body)
                    if boresight_body is not None
                    else "+X"
                ),
                boresight_body=boresight_body,
                roll_axis=(
                    _cardinal_body_axis(boresight_body)
                    if boresight_body is not None
                    else "+X"
                ),
                roll_reference_axis=(
                    _cardinal_body_axis(roll_reference_body)
                    if roll_reference_body is not None
                    else "+Z"
                ),
                roll_reference_body=roll_reference_body,
                roll_source=roll_source,
            ),
        )

    def extra_data_gb(self) -> float:
        """Data this entry puts on the recorder once beyond its science: its
        own fixed data, and its setup and cleanup steps' data for an
        observation."""
        extra = float(self.fixed_data_gb)
        if self.obstype in self._STATIC_TARGET_OBSTYPES and self.config is not None:
            timing = self.step_timing or self.observation_timing
            extra += float(getattr(timing, "budget_data_gb", 0.0) or 0.0)
        return extra

    def instrument_modes_at(self, utime: float) -> dict[str, str]:
        """The mode each instrument is in at ``utime`` during this
        observation: a setup or cleanup step's own modes while that step
        runs, else the observation's (see :meth:`effective_instrument_modes`)."""
        modes = self.effective_instrument_modes()
        if self.obstype not in self._STATIC_TARGET_OBSTYPES or self.config is None:
            return modes
        timing = self.step_timing or self.observation_timing
        if not isinstance(timing, ObservationTiming) or not (
            timing.setup_steps or timing.cleanup_steps
        ):
            return modes
        if self.collection_begin is not None and self.collection_end is not None:
            begin, end = float(self.collection_begin), float(self.collection_end)
        else:
            begin, end = timing.collection_window(
                float(self.begin), float(self.slewtime or 0), float(self.end)
            )
        step = None
        if begin - timing.setup_seconds <= utime < begin:
            step = timing.setup_step_at(utime - (begin - timing.setup_seconds))
        elif end <= utime < end + timing.cleanup_seconds:
            step = timing.cleanup_step_at(utime - end)
        if step is not None and step.instrument_modes:
            return dict(step.instrument_modes)
        return modes

    def effective_instrument_modes(self) -> dict[str, str]:
        """The mode each instrument is in during this entry, by name: as
        named; else, for a science observation, every instrument with modes
        in ``SCIENCE``; else none. Instruments left out idle. The instrument
        an observation names for its pointing is not a restriction: a
        request that uses some instruments only names them."""
        if self.instrument_modes:
            return dict(self.instrument_modes)
        if self.config is None or self.obstype not in self._STATIC_TARGET_OBSTYPES:
            return {}
        default = getattr(self.config.payload, "default_instrument_modes", None)
        modes = default() if callable(default) else None
        # A test double's payload has no instruments.
        return dict(modes) if isinstance(modes, dict) else {}

    def science_telescope(self) -> Telescope | None:
        """Resolve the pointing mount, including the bus frame for plain instruments.

        A plain instrument has no independent mount. Its target follows the
        declared bus boresight, which is +X only in the canonical frame.
        The cached frame adapter supplies geometry, not another payload device.
        """
        if self.config is None or self.obstype not in self._STATIC_TARGET_OBSTYPES:
            return None
        instrument = self.config.payload.telescope_for_target(self.instrument_name)
        if isinstance(instrument, Telescope):
            return instrument
        frame = getattr(self.config.spacecraft_bus, "frame", None)
        if not isinstance(frame, SpacecraftFrame) or frame.is_identity:
            return None
        axes = (frame.boresight, frame.sun_side)
        if self._frame_telescope is None or axes != self._frame_axes:
            self._frame_telescope = Telescope(mounting=frame.mounting)
            self._frame_axes = axes
        return self._frame_telescope

    def science_instrument_name(self) -> str | None:
        """Configured instrument identity, independent of a frame-only adapter."""
        if self.config is None:
            return self.instrument_name
        instrument = self.config.payload.telescope_for_target(self.instrument_name)
        return (
            instrument.name
            if isinstance(instrument, Instrument)
            else self.instrument_name
        )

    def uses_mounted_attitude(self) -> bool:
        """Return whether science coordinates differ from the body attitude."""
        telescope = self.science_telescope()
        return bool(telescope is not None and not telescope.mounting.is_identity)

    @field_validator("track")
    @classmethod
    def _track_in_time_order(cls, track: list[TrackPoint]) -> list[TrackPoint]:
        return validate_track(track)

    @property
    def moves(self) -> bool:
        """Whether the target moves across the sky: it has a track."""
        return bool(self.track)

    def position_at(self, utime: float) -> tuple[float, float]:
        """The target's RA and Dec at ``utime``, in degrees: along its track
        for a moving target, its own for a fixed one."""
        if not self.track:
            return float(self.ra), float(self.dec)
        return position_along(self.track, utime)

    def track_rate_deg_per_s(self, utime: float) -> float:
        """How fast a moving target crosses the sky at ``utime``, in degrees
        per second; zero for a fixed one."""
        return rate_along(self.track, utime) if self.track else 0.0

    def point_at(self, utime: float) -> None:
        """Take the pointing a moving target has at ``utime``, where the slew
        to it ends; nothing for a fixed target."""
        if self.track:
            self.ra, self.dec = position_along(self.track, utime)

    def target_body_attitude(
        self, instrument_roll_deg: float | None = None, at: float | None = None
    ) -> tuple[float, float, float]:
        """Return physical body +X RA/Dec/roll for this science target; for
        a moving target with ``at`` given, at its position then."""
        roll = self.roll if instrument_roll_deg is None else instrument_roll_deg
        if roll == -1.0:
            roll = 0.0
        ra, dec = (
            self.position_at(at)
            if at is not None and self.track
            else (self.ra, self.dec)
        )
        telescope = self.science_telescope()
        if telescope is None:
            if self.config is None and self._serialized_target_attitude is not None:
                return quat_to_attitude(
                    np.asarray(
                        self._serialized_target_attitude.rotation.values,
                        dtype=np.float64,
                    )
                )
            return ra, dec, float(roll)
        return telescope.target_body_attitude(ra, dec, float(roll))

    def forbids_eclipse(self) -> bool:
        """Whether this observation inherits or requests an eclipse prohibition."""
        return (
            self.config is not None
            and self.config.science_in_eclipse_for(int(self.obsid)) is False
        )

    def eclipse_violation(self, begin: float, end: float) -> float | None:
        if self.forbids_eclipse() and self.constraint is not None:
            return self.constraint.first_eclipse_overlap(begin, end)
        return None

    def observing_windows(
        self, windows: Sequence[Sequence[float]]
    ) -> list[tuple[float, float]]:
        """Geometric windows filtered by this request's eclipse policy."""
        if self.forbids_eclipse() and self.constraint is not None:
            return self.constraint.without_eclipses(windows)
        return [(a, b) for a, b in windows]

    def has_own_constraints(self) -> bool:
        """Whether this entry is observed under constraints of its own."""
        return (
            self.science_constraint is not None
            or self.extra_constraint is not None
            or bool(self.constraint_overrides)
        )

    def observing_constraint(self) -> Constraint | None:
        """The constraint this entry is observed under: the mission's, with
        the entry's own science constraints in place when it has any (see
        :meth:`Constraint.for_target`). Entries with equal constraints of
        their own share one, so its lookups are computed once for them all."""
        base = self.constraint
        # A test double for the constraint has nothing to derive from.
        if not self.has_own_constraints() or not isinstance(base, Constraint):
            return base
        science, extra = self.science_constraint, self.extra_constraint
        # Serialize values, including nested rules, so changes made in place
        # select a new variant without changing another target's rules.
        science_json = None if science is None else science.model_dump_json()
        extra_json = None if extra is None else extra.model_dump_json()
        overrides = json.dumps(self.constraint_overrides, sort_keys=True)
        held = self._own_constraints
        if (
            held is None
            or held[0] != science_json
            or held[1] != extra_json
            or held[2] != overrides
        ):
            digest = sha256()
            for part in (science_json, extra_json):
                digest.update(b"-" if part is None else part.encode())
                digest.update(b"|")
            digest.update(overrides.encode())
            held = (science_json, extra_json, overrides, digest.hexdigest())
            self._own_constraints = held
        return base.for_target(held[3], science, extra, self.constraint_overrides)

    def own_constraints_key(self) -> str | None:
        """What identifies this entry's own constraints among entries: equal
        for entries with equal ones, None for an entry with none."""
        if not self.has_own_constraints():
            return None
        self.observing_constraint()
        return None if self._own_constraints is None else self._own_constraints[3]

    def attitude_constraint_names(
        self,
        scopes: Sequence[str | Enum],
        spacecraft_attitude: tuple[float, float, float],
        utime: float,
        acs_mode: ACSMode | int | None = None,
    ) -> list[str]:
        """Return violations using science and body attitudes in native frames."""
        constraint = self.observing_constraint()
        if constraint is None:
            return []
        if self.uses_mounted_attitude():
            science_ra, science_dec = self.position_at(utime)
            names = mounted_science_attitude_constraint_names(
                constraint,
                scopes,
                (science_ra, science_dec, self.roll),
                spacecraft_attitude,
                utime,
                acs_mode,
            )
        else:
            names = attitude_constraint_names_for_scopes(
                constraint,
                scopes,
                spacecraft_attitude[0],
                spacecraft_attitude[1],
                utime,
                target_roll=spacecraft_attitude[2],
                acs_mode=acs_mode,
            )
        if (
            acs_mode == ACSMode.SCIENCE
            and AttitudeConstraintScope.IMAGING_QUALITY in scopes
            and self.forbids_eclipse() is True
            and constraint.in_eclipse(0, 0, utime)
        ):
            names.append("science_eclipse")
        return names

    def givename(self, stem: str = "") -> None:
        self.name = givename(self.ra, self.dec, stem=stem)

    def roll_independent_visibility_constraint(self) -> ConstraintConfig | None:
        """Return the roll-independent constraints on this target's line of sight.

        For a mounted instrument the science line of sight is not the body
        attitude, so only constraints defined in the science frame (plus the
        telescope's own) apply here; body constraints belong to the concrete
        attitude checks.
        """
        constraint = self.observing_constraint()
        if constraint is None:
            return None
        if not self.uses_mounted_attitude():
            return constraint.roll_independent_constraint
        telescope = self.science_telescope()
        combined = constraint.science_line_of_sight_constraint
        telescope_constraint = (
            telescope.constraint.roll_independent_constraint
            if telescope is not None and telescope.constraint is not None
            else None
        )
        if combined is None:
            return telescope_constraint
        if telescope_constraint is None:
            return combined
        return combined | telescope_constraint

    def visibility(self) -> int:
        """Calculate the visibility windows over the whole ephemeris range and
        store them on :attr:`windows`."""
        self.windows = [
            list(window)
            for window in self.observing_windows(self._visibility_windows())
        ]
        return 0

    def visibility_in(
        self,
        begin: float | int | str | datetime,
        end: float | int | str | datetime,
    ) -> list[list[float]]:
        """Visibility windows within ``[begin, end]`` only, leaving
        :attr:`windows` untouched.

        Only the ephemeris samples inside the interval, plus one sample of halo
        on each side, are evaluated, so the result equals the whole-ephemeris
        windows clipped to the interval. Bounds are UTC datetimes, ISO strings
        or Unix seconds.
        """
        assert self.ephem is not None, "Ephemeris must be set to calculate visibility"
        first, last = unixtime_from(begin), unixtime_from(end)
        if not (np.isfinite(first) and np.isfinite(last)) or first > last:
            raise ValueError("Visibility bounds must be finite and begin <= end")
        times = list(self.ephem.timestamp)
        grid = [t.timestamp() for t in times]
        left = max(0, bisect_left(grid, first) - 1)
        right = min(len(grid), bisect_right(grid, last) + 1)
        return [
            [max(a, first), min(b, last)]
            for a, b in self.observing_windows(
                self._visibility_windows(times[left:right])
            )
            if a <= last and b >= first
        ]

    def _visibility_windows(
        self, times: list[datetime] | None = None
    ) -> list[list[float]]:
        """Windows over the whole ephemeris, or over the given grid samples."""
        assert self.config is not None, "Config must be set to calculate visibility"
        assert self.config.constraint is not None, (
            "Constraint must be set to calculate visibility"
        )
        assert self.ephem is not None, "Ephemeris must be set to calculate visibility"

        # Calculate the visibility of this target
        assert self.constraint is not None, (
            "Constraint must be set to calculate visibility"
        )
        # The mission's constraint, or this entry's own in its place.
        constraint = self.observing_constraint()
        assert constraint is not None
        if self.uses_mounted_attitude():
            # Visibility belongs to the selected science line of sight. Physical
            # bus hardware constraints are checked after a concrete instrument
            # roll has been converted to a body attitude.
            combined_constraint = self.roll_independent_visibility_constraint()
            effective_roll = None
        elif constraint.ignore_roll:
            # ignore_roll=True → field-of-regard scheduling.
            #
            # The combined constraint may include star-tracker components wrapped in
            # BoresightOffsetConstraint, which are roll-dependent.  Calling
            # evaluate(target_roll=None) on a roll-dependent constraint uses
            # "visible only if visible at ALL rolls" semantics, which means nearly
            # every target appears unschedulable — the opposite of what we want.
            #
            # For FOR scheduling we want "schedulable if visible at SOME roll".
            # rust_ephem's evaluate() API cannot express that semantics directly for
            # roll-dependent constraints without sweeping all roll angles.  Instead
            # we compute windows using only the roll-independent components (sun,
            # earth, moon, panel) and rely on the runtime in_constraint() checks —
            # which DO use the correct FOR semantics (violated only if violated at
            # ALL rolls) — to reject any observation that has no valid roll at all.
            combined_constraint = constraint.roll_independent_constraint
            effective_roll = None
        else:
            combined_constraint = constraint.constraint
            effective_roll = self.roll

        if combined_constraint is None:
            return [
                [
                    float((times[0] if times else self.ephem.begin).timestamp()),
                    float((times[-1] if times else self.ephem.end).timestamp()),
                ]
            ]

        # Windows over the whole ephemeris follow from the constraint, the
        # pointing or track, and the roll alone, so one evaluation serves
        # every entry and every plan that asks for the same. The constraint
        # is identified by its values: one changed in place is another.
        memo = key = None
        if (
            times is None
            and isinstance(self.constraint, Constraint)
            # A test double for the rules has no values to identify it by.
            and isinstance(combined_constraint, BaseModel)
        ):
            memo = self.constraint.visibility_memo(self.ephem)
            key = (
                combined_constraint.model_dump_json(),
                effective_roll,
                tuple((point.utime, point.ra, point.dec) for point in self.track)
                if self.track
                else (self.ra, self.dec),
            )
            held = memo.get(key)
            if held is not None:
                return [list(window) for window in held]
        windows = self._evaluated_windows(combined_constraint, effective_roll, times)
        if memo is not None and key is not None:
            memo[key] = [list(window) for window in windows]
        return windows

    def _evaluated_windows(
        self,
        combined_constraint: ConstraintConfig,
        effective_roll: float | None,
        times: list[datetime] | None,
    ) -> list[list[float]]:
        """Evaluate the constraint over the ephemeris or the given samples."""
        assert self.ephem is not None
        if self.track:
            # A moving target: the constraint along its track, resampled on
            # the ephemeris grid, which the moving-body evaluation wants.
            if times is None:
                times = list(self.ephem.timestamp)
            ras, decs = positions_along(
                self.track, [float(t.timestamp()) for t in times]
            )
            moving = combined_constraint.evaluate_moving_body(
                self.ephem,
                target_ras=[float(ra) for ra in ras],
                target_decs=[float(dec) for dec in decs],
                times=times,
                target_roll=effective_roll,
            )
            return [
                [v.start_time.timestamp(), v.end_time.timestamp()]
                for v in moving.visibility
            ]

        in_constraint = combined_constraint.evaluate(
            ephemeris=self.ephem,
            target_ra=self.ra,  # already in degrees
            target_dec=self.dec,
            target_roll=effective_roll,
            times=times,
        )
        return [
            [v.start_time.timestamp(), v.end_time.timestamp()]
            for v in in_constraint.visibility
        ]

    def visible(self, begin: float, end: float) -> list[float] | Literal[False]:
        """Is the target visible between these two times, if yes, return the visibility window"""
        for window in self.windows:
            if begin >= window[0] and end <= window[1]:
                return window
        return False

    def next_vis(self, utime: float) -> float | Literal[False]:
        """Return the current or next visibility-window start."""
        if self.visible(utime, utime):
            return utime
        return next(
            (float(window[0]) for window in self.windows if window[0] > utime),
            False,
        )

    def ra_dec(self, utime: float) -> tuple[float, float] | list[int]:
        """Return Spacecraft RA/Dec for any time during the current PPT"""
        if utime >= self.begin and utime <= self.end:
            return self.ra, self.dec
        else:
            return [-1, -1]

    def calc_slewtime(
        self,
        lastra: float,
        lastdec: float,
        lastroll: float | None = None,
    ) -> int:
        """Calculate time to slew from the prior pointing or attitude.

        Scalar slew limits support legacy RA/Dec-only callers. Direction-dependent
        limits require the complete starting RA/Dec/roll attitude.
        """

        # Slew endpoints are physical body attitudes even when the science
        # coordinates are defined in an off-axis instrument frame.
        endra, enddec, endroll = self.target_body_attitude()
        self.predict_slew(lastra, lastdec, endra=endra, enddec=enddec)
        self.great_circle_deg = self._great_circle_from(
            lastra, lastdec, lastroll, (endra, enddec, endroll)
        )

        assert self.acs_config is not None, (
            "ACS config must be set to calculate slew time"
        )
        limits = (
            self.acs_config
            if self.slew_rate_fraction == 1.0
            else self.acs_config.at_rate_fraction(self.slew_rate_fraction)
        )
        if self.acs_config.direction_dependent_slew:
            if lastroll is None or lastroll == -1.0:
                raise ValueError(
                    "a planned starting roll is required to estimate a slew with "
                    "body-axis limits"
                )
            if self.roll == -1.0:
                raise ValueError(
                    "a planned target roll is required to estimate a slew with "
                    "body-axis limits"
                )
            self.slewdist, rotation_axis_body = quaternion_attitude_delta(
                lastra,
                lastdec,
                lastroll,
                endra,
                enddec,
                endroll,
            )
            slewtime = scheduled_slew_time(
                limits.slew_time(self.slewdist, rotation_axis_body)
            )
        else:
            slewtime = scheduled_slew_time(limits.slew_time(self.slewdist))

        return slewtime

    def _great_circle_from(
        self,
        lastra: float,
        lastdec: float,
        lastroll: float | None,
        end: tuple[float, float, float],
    ) -> float | None:
        """The great-circle angle of the slew from a prior attitude to
        ``end``; None where a spacecraft frame makes it depend on rolls that
        are not known."""
        from ..simulation.slew import pointing_great_circle_deg

        frame = getattr(getattr(self.config, "spacecraft_bus", None), "frame", None)
        rolls_known = lastroll is not None and -1.0 not in (lastroll, self.roll)
        if frame is not None and not frame.is_identity and not rolls_known:
            return None
        return pointing_great_circle_deg(
            self.config, (lastra, lastdec, lastroll or 0.0), end
        )

    def predict_slew(
        self,
        lastra: float,
        lastdec: float,
        *,
        endra: float | None = None,
        enddec: float | None = None,
    ) -> None:
        """Calculate great circle slew distance and path using ACS configuration."""
        assert self.acs_config is not None, "ACS config must be set to predict slew"
        if endra is None or enddec is None:
            endra, enddec, _ = self.target_body_attitude()
        self.slewdist, self.slewpath = self.acs_config.predict_slew(
            lastra, lastdec, endra, enddec
        )


def snapshot_min_seconds(entry: PlanEntry, step: float = 0.0) -> float:
    """The least a snapshot of ``entry`` may collect, in seconds.

    ``ss_min`` for its first snapshot; once it has collected anything, the
    smaller of ``ss_min`` and what remains, so a target cut short by an
    interruption, or left with a remainder, finishes its exposure instead
    of losing what is below ``ss_min``. A remainder shorter than ``step``,
    the step the simulation runs at, is rounding rather than science and
    gets no snapshot: the minimum stays ``ss_min``. Reads the public
    attributes, so a test double with a numeric ``ss_min`` and no
    collection record gets its ``ss_min``.
    """
    ss_min = float(entry.ss_min)
    collected = getattr(entry, "collected_seconds", 0.0)
    remaining = entry.exptime
    if (
        not isinstance(collected, (int, float))
        or collected <= 0.0
        or not isinstance(remaining, (int, float))
        or float(remaining) < step
    ):
        return ss_min
    return min(ss_min, max(0.0, float(remaining)))
