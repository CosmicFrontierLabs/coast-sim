"""Roll computation helpers."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import rust_ephem

from ..common import dtutcfromtimestamp, scbodyvector
from ..common.enums import ACSMode
from ..common.ephemeris import position_vectors
from ..config import (
    DTOR,
    Constraint,
    SolarArrayDriveState,
    SolarPanelSet,
    Telescope,
)
from ..config.constraint import (
    AttitudeConstraintScope,
    mounted_science_attitude_constraint_names,
)

_POWER_SCORE_RTOL = 1e-3
_POWER_SCORE_ATOL_W = 1e-2
"""With a reference roll, rolls whose power is within 0.1% of the best, plus
10 mW, are tied, and the tie goes to the roll nearest the reference. A roll
costs slew time and settling, so it is not made for a gain the power model
cannot tell apart from noise: with the Sun on the boresight every roll
generates the same power to within milliwatts, and an exact comparison picked
whichever roll the rounding favoured, up to half a turn away. Without a
reference there is nothing to stay near, and the best roll is taken exactly."""
_EXACT_RTOL = 1e-12
_EXACT_ATOL_W = 1e-12


def _score_tolerances(reference_roll: float | None) -> tuple[float, float]:
    """The relative and absolute power tolerances that make rolls tie."""
    if reference_roll is None:
        return _EXACT_RTOL, _EXACT_ATOL_W
    return _POWER_SCORE_RTOL, _POWER_SCORE_ATOL_W


_ROLL_DEGREES = np.arange(360.0, dtype=np.float64)

_SUN_ON_AXIS = 1e-6
"""The length of the Sun's unit vector across the pointing axis below which
the Sun is on that axis and no roll is better lit than another: about 0.2
arcseconds, far above the difference between two ephemeris evaluations."""


def _candidate_sun_vectors(
    sun_at_zero_roll: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return normalized pointing-frame Sun vectors for integer roll candidates."""
    sun = np.asarray(sun_at_zero_roll, dtype=np.float64)
    sun /= np.linalg.norm(sun)
    angles = _ROLL_DEGREES * DTOR
    cosine = np.cos(angles)
    sine = np.sin(angles)
    return np.column_stack(
        (
            np.full_like(_ROLL_DEGREES, sun[0]),
            cosine * sun[1] + sine * sun[2],
            -sine * sun[1] + cosine * sun[2],
        )
    )


def _power_scores(
    sun_body_candidates: npt.NDArray[np.float64],
    solar_panel: SolarPanelSet | None,
    drive_state: SolarArrayDriveState | None,
) -> npt.NDArray[np.float64]:
    """Score candidate body-frame Sun vectors at one immutable drive state."""
    if solar_panel is None or not solar_panel.panels:
        return np.maximum(sun_body_candidates[:, 1], 0.0)
    return solar_panel.power_from_normalized_sun_body(
        sun_body_candidates, drive_state=drive_state
    )


def _power_score_order(
    scores: npt.NDArray[np.float64],
    reference_roll: float | None,
) -> Iterator[int]:
    """Yield power-ranked candidates, resolving only the ties the caller needs."""
    finite = np.flatnonzero(np.isfinite(scores))
    ranked = finite[np.argsort(-scores[finite], kind="stable")]
    tie_distance = (
        np.abs((_ROLL_DEGREES - reference_roll + 180.0) % 360.0 - 180.0)
        if reference_roll is not None
        else _ROLL_DEGREES
    )
    rtol, atol = _score_tolerances(reference_roll)
    start = 0
    while start < ranked.size:
        stop = start + 1
        reference_score = float(scores[ranked[start]])
        tolerance = atol + rtol * abs(reference_score)
        # All scores here are finite. Preserve np.isclose's scalar criterion
        # without allocating NumPy temporaries for every candidate.
        if abs(float(scores[ranked[-1]]) - reference_score) <= tolerance:
            stop = ranked.size
        else:
            while (
                stop < ranked.size
                and abs(float(scores[ranked[stop]]) - reference_score) <= tolerance
            ):
                stop += 1
        tied = ranked[start:stop]
        if stop == start + 1:
            yield int(tied[0])
        else:
            tie_order = np.lexsort((_ROLL_DEGREES[tied], tie_distance[tied]))
            yield from (int(candidate) for candidate in tied[tie_order])
        start = stop


def _best_power_roll(
    scores: npt.NDArray[np.float64], reference_roll: float | None
) -> float:
    """Select the first power-ranked roll without ordering the losing candidates."""
    finite = np.flatnonzero(np.isfinite(scores))
    if not finite.size:
        return float(reference_roll or 0.0)
    finite_scores = scores[finite]
    rtol, atol = _score_tolerances(reference_roll)
    # Compare with the maximum, not adjacent scores: tolerance ties are not transitive.
    tied = finite[
        np.isclose(finite_scores, np.max(finite_scores), rtol=rtol, atol=atol)
    ]
    if reference_roll is not None:
        distance = np.abs(
            (_ROLL_DEGREES[tied] - reference_roll + 180.0) % 360.0 - 180.0
        )
        # tied is in increasing roll order, preserving the secondary tie-break.
        return float(_ROLL_DEGREES[tied[np.argmin(distance)]])
    return float(_ROLL_DEGREES[tied[0]])


def _validate_reachable_rolls(
    reference_roll: float | None,
    max_roll_delta: float | None,
) -> tuple[float | None, npt.NDArray[np.bool_] | None]:
    if (reference_roll is None) != (max_roll_delta is None):
        raise ValueError("reference_roll and max_roll_delta must be provided together")
    if max_roll_delta is not None and max_roll_delta < 0.0:
        raise ValueError("max_roll_delta must be non-negative")
    if reference_roll is None or max_roll_delta is None:
        return None, None
    reference = reference_roll % 360.0
    delta = np.abs((_ROLL_DEGREES - reference + 180.0) % 360.0 - 180.0)
    return reference, delta <= max_roll_delta + 1e-9


def _power_optimum_band(
    scores: npt.NDArray[np.float64],
    reference_roll: float | None,
    max_roll_from_optimum: float | None,
) -> npt.NDArray[np.bool_] | None:
    """The rolls within ``max_roll_from_optimum`` degrees of the roll that is
    best for power, or None when no limit is given. ``scores`` are the power
    scores before any constraint has removed a candidate, so the band is
    measured from the power-optimal roll itself and not from the best roll a
    constraint leaves."""
    if max_roll_from_optimum is None:
        return None
    if max_roll_from_optimum < 0.0:
        raise ValueError("max_roll_from_optimum must be non-negative")
    best = _best_power_roll(scores, reference_roll)
    delta = np.abs((_ROLL_DEGREES - best + 180.0) % 360.0 - 180.0)
    band: npt.NDArray[np.bool_] = delta <= max_roll_from_optimum + 1e-9
    return band


def _roll_valid_mask(
    ra: float,
    dec: float,
    utime: float,
    ephem: rust_ephem.Ephemeris,
    constraint: Constraint | None,
) -> npt.NDArray[np.bool_] | None:
    """Return valid body-roll candidates, or ``None`` for an unrestricted search."""
    if constraint is None or constraint.roll_dependent_constraint is None:
        return None
    if not constraint.ignore_roll:
        return None
    idx = ephem.index(dtutcfromtimestamp(utime))
    valid_ranges: list[tuple[float, float]] = (
        constraint.roll_dependent_constraint.roll_range(
            time=ephem.timestamp[idx],
            ephemeris=ephem,
            target_ra=ra,
            target_dec=dec,
        )
    )
    if not valid_ranges:
        return None
    mask = np.zeros(360, dtype=bool)
    for start, end in valid_ranges:
        lo = int(round(start)) % 360
        hi = int(round(end)) % 360
        if lo <= hi:
            mask[lo : hi + 1] = True
        else:
            mask[lo:] = True
            mask[: hi + 1] = True
    return None if mask.all() else mask


def _sun_at_zero_roll(
    ra: float, dec: float, utime: float, ephem: rust_ephem.Ephemeris
) -> npt.NDArray[np.float64]:
    index = ephem.index(dtutcfromtimestamp(utime))
    sun_eci = (
        position_vectors(ephem, "sun")[index] - position_vectors(ephem, "gcrs")[index]
    )
    return np.asarray(scbodyvector(ra * DTOR, dec * DTOR, 0.0, sun_eci), dtype=float)


def optimum_body_roll(
    ra: float,
    dec: float,
    utime: float,
    ephem: rust_ephem.Ephemeris,
    solar_panel: SolarPanelSet | None = None,
    constraint: Constraint | None = None,
    reference_roll: float | None = None,
    max_roll_delta: float | None = None,
    drive_state: SolarArrayDriveState | None = None,
    science_attitude: bool = True,
    max_roll_from_optimum: float | None = None,
) -> float:
    """Return the power-optimal body roll, keeping a roll-dependent science constraint clear.

    With ``max_roll_from_optimum``, a constraint moves the roll no further
    than that many degrees from the power-optimal roll; where no roll that
    close is clear, the power-optimal roll is returned and the attitude check
    reports the constraint at it.
    """
    reference, reachable = _validate_reachable_rolls(reference_roll, max_roll_delta)
    sun_at_zero = _sun_at_zero_roll(ra, dec, utime, ephem)
    candidate_mask = _roll_valid_mask(ra, dec, utime, ephem, constraint)
    if reachable is not None:
        candidate_mask = (
            reachable if candidate_mask is None else candidate_mask & reachable
        )
        if not candidate_mask.any():
            assert reference is not None
            return reference
    # The constraint to test roll by roll; a test double has no science constraint.
    science_filter = (
        constraint
        if science_attitude
        and isinstance(constraint, Constraint)
        and constraint.science_constraint_roll_dependent
        else None
    )

    if (
        (solar_panel is None or not solar_panel.panels)
        and candidate_mask is None
        and reference is None
        and science_filter is None
    ):
        sun = sun_at_zero / np.linalg.norm(sun_at_zero)
        if np.hypot(sun[1], sun[2]) < _SUN_ON_AXIS:
            # The Sun is on the pointing axis, so every roll receives the
            # same power and the angle below would be that of rounding error.
            return 0.0
        return float((np.arctan2(sun[2], sun[1]) / DTOR) % 360.0)

    scores = _power_scores(
        _candidate_sun_vectors(sun_at_zero), solar_panel, drive_state
    )
    power_scores = scores if reachable is None else np.where(reachable, scores, -np.inf)
    band = _power_optimum_band(power_scores, reference, max_roll_from_optimum)
    if band is not None:
        candidate_mask = band if candidate_mask is None else candidate_mask & band
        if not candidate_mask.any():
            return _best_power_roll(power_scores, reference)
    if candidate_mask is not None:
        scores = np.where(candidate_mask, scores, -np.inf)
    if science_filter is not None:
        # The best-power roll that keeps the science constraint clear.
        for candidate in _power_score_order(scores, reference):
            roll = float(_ROLL_DEGREES[candidate])
            if not science_filter.in_explicit_science(ra, dec, utime, target_roll=roll):
                return roll
    return _best_power_roll(scores, reference)


def optimum_instrument_roll(
    ra: float,
    dec: float,
    utime: float,
    ephem: rust_ephem.Ephemeris,
    telescope: Telescope,
    solar_panel: SolarPanelSet | None = None,
    constraint: Constraint | None = None,
    reference_roll: float | None = None,
    max_roll_delta: float | None = None,
    drive_state: SolarArrayDriveState | None = None,
    science_attitude: bool = True,
    max_roll_from_optimum: float | None = None,
) -> float:
    """Optimize reference-frame roll while scoring physical body panels.

    Engineering guidance uses ``science_attitude=False`` and checks the
    resulting body pose against its operating mode's constraints.

    With ``max_roll_from_optimum``, a constraint moves the roll no further
    than that many degrees from the power-optimal roll; where no roll that
    close is clear, the power-optimal roll is returned and the attitude check
    reports the constraint at it.
    """
    if telescope.mounting.is_identity:
        return optimum_body_roll(
            ra,
            dec,
            utime,
            ephem,
            solar_panel,
            constraint,
            reference_roll,
            max_roll_delta,
            drive_state,
            science_attitude=science_attitude,
            max_roll_from_optimum=max_roll_from_optimum,
        )

    reference, reachable = _validate_reachable_rolls(reference_roll, max_roll_delta)
    sun_instrument = _candidate_sun_vectors(_sun_at_zero_roll(ra, dec, utime, ephem))
    mounting = telescope.mounting
    body_from_instrument = np.column_stack(
        (
            mounting.body_vector((1.0, 0.0, 0.0)),
            mounting.body_vector((0.0, 1.0, 0.0)),
            mounting.body_vector((0.0, 0.0, 1.0)),
        )
    )
    sun_body = sun_instrument @ body_from_instrument.T
    scores = _power_scores(sun_body, solar_panel, drive_state)
    if reachable is not None:
        scores = np.where(reachable, scores, -np.inf)
        if not reachable.any():
            assert reference is not None
            return reference
    band = _power_optimum_band(scores, reference, max_roll_from_optimum)
    if band is not None:
        scores = np.where(band, scores, -np.inf)

    if not science_attitude:
        if (
            constraint is not None
            and constraint.ignore_roll
            and constraint.roll_dependent_constraint is not None
        ):
            poses = [
                telescope.target_body_attitude(ra, dec, float(roll))
                for roll in _ROLL_DEGREES
            ]
            index = ephem.index(dtutcfromtimestamp(utime))
            blocked = constraint.roll_dependent_constraint.in_constraint_batch(
                ephemeris=ephem,
                target_ras=[pose[0] for pose in poses],
                target_decs=[pose[1] for pose in poses],
                target_rolls=[pose[2] for pose in poses],
                times=[ephem.timestamp[index]],
            )
            valid = ~np.asarray(blocked, dtype=bool).reshape(-1)
            if valid.any() and not valid.all():
                scores = np.where(valid, scores, -np.inf)
        return _best_power_roll(scores, reference)

    order = _power_score_order(scores, reference)
    best_roll = None
    for candidate in order:
        instrument_roll = float(_ROLL_DEGREES[candidate])
        if best_roll is None:
            best_roll = instrument_roll
        attitude = telescope.target_body_attitude(ra, dec, instrument_roll)
        violations = (
            mounted_science_attitude_constraint_names(
                constraint,
                list(AttitudeConstraintScope),
                (ra, dec, instrument_roll),
                attitude,
                utime,
                ACSMode.SCIENCE,
            )
            if constraint is not None
            else []
        )
        if not violations:
            return instrument_roll

    # Preserve the established fail-open contract. Locked-attitude validation
    # rejects a target when every science-roll candidate is constrained.
    return best_roll if best_roll is not None else float(reference or 0.0)


def optimum_roll(
    ra: float,
    dec: float,
    utime: float,
    ephem: rust_ephem.Ephemeris,
    solar_panel: SolarPanelSet | None = None,
    constraint: Constraint | None = None,
    reference_roll: float | None = None,
    max_roll_delta: float | None = None,
    telescope: Telescope | None = None,
    drive_state: SolarArrayDriveState | None = None,
    max_roll_from_optimum: float | None = None,
) -> float:
    """Compatibility wrapper selecting body- or instrument-frame optimization."""
    if telescope is not None:
        return optimum_instrument_roll(
            ra,
            dec,
            utime,
            ephem,
            telescope,
            solar_panel,
            constraint,
            reference_roll,
            max_roll_delta,
            drive_state,
            max_roll_from_optimum=max_roll_from_optimum,
        )
    return optimum_body_roll(
        ra,
        dec,
        utime,
        ephem,
        solar_panel,
        constraint,
        reference_roll,
        max_roll_delta,
        drive_state,
        max_roll_from_optimum=max_roll_from_optimum,
    )


def optimum_roll_sidemount(
    ra: float, dec: float, utime: float, ephem: rust_ephem.Ephemeris
) -> float:
    """Return the legacy +Y-panel optimum body roll."""
    return optimum_body_roll(ra, dec, utime, ephem)
