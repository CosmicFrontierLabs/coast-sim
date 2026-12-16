"""The spacecraft model a scheduler schedules against.

:class:`SchedulingContext` answers the questions a scheduler asks while it builds
a timeline (how long a slew takes, whether an attitude is allowed in a given
ACS mode, which ground passes are available) using the same models
:class:`~conops.ditl.DITL` executes with. A plan built against it should
therefore execute as planned, step for step.
"""

from collections.abc import Iterator, Sequence
from datetime import datetime

import numpy as np
import numpy.typing as npt
import rust_ephem
from rust_ephem.constraints import ConstraintResult, MovingVisibilityResult

from ..common import ACSMode, ObsType, dtutcfromtimestamp
from ..common.enums import SlewAlgorithm
from ..common.numerics import MIN_SAMPLES
from ..common.vector import attitude_to_quat
from ..config import AttitudeControlSystem, MissionConfig
from ..config.constraint import (
    attitude_constraint_name_for_scope,
    attitude_constraint_name_for_scopes,
    attitude_constraint_scope_values,
)
from ..config.observation_timing import ObservationTiming, timing_for
from ..ditl.ditl_log import DITLLog
from ..simulation.acs import ACS
from ..simulation.attitude import (
    AttitudeExecutionError,
    AttitudeState,
    AttitudeTrajectory,
)
from ..simulation.coverage import StationCoverage, cut_windows
from ..simulation.passes import Pass, PassTimes
from ..simulation.roll import optimum_body_roll, optimum_roll
from ..simulation.safe_hold import power_positive_attitudes
from ..simulation.slew import Slew
from ..simulation.target_tracking import target_tracking
from ..targets import MovingPointing, PlanEntry, Pointing, ScheduledActivity
from ..targets.plan_entry import observing_constraint_of
from ..targets.track import TrackPoint, positions_along

Attitude = tuple[float, float, float]
"""Spacecraft body attitude: RA, Dec and roll in degrees."""


class SchedulingContext:
    """Spacecraft, sky and timing model for offline planning.

    Times are Unix seconds. Plans execute on a fixed step grid starting at
    the simulation start; activities start on grid steps and constraints are
    evaluated at grid steps, exactly as :class:`~conops.ditl.DITL` samples them.

    Args:
        config: Mission configuration, with an ephemeris on its constraint.
        begin: Start of the planning horizon.
        end: End of the planning horizon.
        step_size: Simulation step in seconds. Defaults to the ephemeris step.
            Execute the plan with a DITL using the same step.
        simulation_start: Start of the simulation that will execute the plan,
            which anchors the step grid and the initial attitude. Defaults to
            ``begin``; set it when replanning part-way through a simulation.
        simulation_end: End of that simulation. Ground passes are predicted
            over the whole simulation, as DITL predicts them, so that a plan for
            part of it reserves the same passes. Defaults to ``end``.
        passes: The run's predicted ground passes, where the caller has them:
            :meth:`predict_passes` then filters them to the horizon instead of
            predicting, which takes several seconds a day of simulation.
    """

    def __init__(
        self,
        config: MissionConfig,
        begin: datetime,
        end: datetime,
        step_size: int | None = None,
        simulation_start: datetime | None = None,
        simulation_end: datetime | None = None,
        passes: Sequence[Pass] | None = None,
        coverage: StationCoverage | None = None,
    ) -> None:
        self._passes: list[Pass] | None = list(passes) if passes is not None else None
        """The run's predicted ground passes, when the caller has them."""
        self._coverage = coverage
        ephem = config.constraint.ephem
        if ephem is None:
            raise ValueError("config.constraint.ephem must be set to plan")
        # The star tracker and radiator constraints need the ephemeris too. A
        # DITL attaches it when it is created, but a plan can be built before
        # any DITL exists.
        config.spacecraft_bus.star_trackers.set_ephem(ephem)
        config.spacecraft_bus.radiators.set_ephem(ephem)
        self.config = config
        self.ephem: rust_ephem.Ephemeris = ephem
        # A horizon ends at the ephemeris's last sample.
        last_sample = ephem.timestamp[-1]
        self.ephem_end = float(last_sample.timestamp())
        if end.timestamp() > self.ephem_end:
            end = last_sample
        self.begin = begin
        self.end = end
        self.ustart = begin.timestamp()
        self.uend = end.timestamp()
        self.simulation_start = simulation_start or begin
        self.simulation_end = simulation_end or end
        self.origin = self.simulation_start.timestamp()
        if self.origin > self.ustart:
            raise ValueError("simulation_start must not be after begin")
        self.step_size = int(step_size if step_size is not None else ephem.step_size)
        if self.step_size <= 0:
            raise ValueError("step_size must be positive")
        bound = ObservationTiming.bound(config.observation_timings())
        self.setup_seconds = float(bound.setup_seconds)
        """The longest setup any observation can have: a bound where the
        observation is not known. :meth:`setup_for` gives an observation's own."""
        self.post_collection_seconds = float(bound.post_collection_seconds)
        """The longest cleanup and handoff any observation can have."""
        self._own_timings: dict[int, ObservationTiming] = {}
        """Targets' own budgets, by obsid, in place of their categories'."""
        self._initial_pose: Attitude | None = None
        self._idle_roll_cache: dict[tuple[float, float, float], float] = {}
        self._activity_attitudes: dict[tuple[str, float, float], Attitude] = {}
        self._roll_memo: dict[
            tuple[float, float, float, int, int], tuple[object, object, float]
        ] = {}
        """Power-optimal instrument rolls by direction, time, constraint and
        telescope (see :meth:`optimum_roll`): a gap is tried for many
        requests and a request in many gaps, at the same times."""
        # One slew per attitude pair (and step for avoiding paths), retimed.
        self._slew_cache: dict[
            tuple[Attitude, Attitude, ObsType, int, float, float | None], Slew
        ] = {}
        attitude_control = config.spacecraft_bus.attitude_control
        self._time_independent_paths = (
            attitude_control.slew_algorithm == SlewAlgorithm.QUATERNION
        )
        self.slew_rate_fractions: dict[int, float] = {}
        """The fraction of the configured slew rates the slew into each
        target is flown at, by obsid, where a planner found its momentum
        does not fit the wheels at full rate; full rate where unset."""
        self._avoiding_paths = (
            attitude_control.slew_algorithm == SlewAlgorithm.CONSTRAINT_AVOIDING
        )
        self._window_cache: dict[
            tuple[int, float, float, str | None, str | None, str | None],
            tuple[list[TrackPoint], int, list[tuple[float, float]]],
        ] = {}
        """Targets' visibility windows by obsid, pointing, step, instrument
        and the target's own constraints: a visit's step pointings are asked
        for again at every selection of a window."""
        self._hold_cache: dict[
            tuple[Attitude, float, float, ACSMode], float | None
        ] = {}
        """Where a held attitude first violates a mode over a span, by the
        span: a gap is searched for many requests, each from the attitude
        held before it."""

    # ── Step grid ─────────────────────────────────────────────────────────

    def activity_attitudes(
        self, activity: ScheduledActivity, begin: float, end: float
    ) -> Iterator[Attitude]:
        """Resolve explicit requests over the entire physical hold."""
        fixed = activity.attitude.fixed_pointing
        if fixed is not None:
            yield fixed
        elif activity.attitude.kind == "power_positive":
            key = (activity.model_dump_json(), begin, end)
            preferred = self._activity_attitudes.get(key)
            if preferred is not None:
                yield preferred
            candidates = power_positive_attitudes(
                self.config,
                activity.attitude,
                begin,
                end,
                activity.hold_mode,
                activity.instrument_modes,
            )
            for pose in candidates:
                if preferred is None:
                    # Repeated dispatch lookahead usually needs only this pose.
                    preferred = pose
                    self._activity_attitudes[key] = pose
                elif pose == preferred:
                    continue
                yield pose

    def activity_attitude(
        self, activity: ScheduledActivity, begin: float, end: float
    ) -> Attitude:
        return next(self.activity_attitudes(activity, begin, end))

    def ceil_step(self, utime: float) -> float:
        """Return the first grid step at or after ``utime``."""
        steps = np.ceil((utime - self.origin) / self.step_size - 1e-9)
        return self.origin + max(0.0, float(steps)) * self.step_size

    def floor_step(self, utime: float) -> float:
        """Return the last grid step at or before ``utime``."""
        steps = np.floor((utime - self.origin) / self.step_size + 1e-9)
        return self.origin + float(steps) * self.step_size

    def steps(self, begin: float, end: float) -> npt.NDArray[np.float64]:
        """Return the grid steps in ``[begin, end)``, within the ephemeris:
        a slew or a hold that reaches past its last sample is checked up to
        it, since the ephemeris has nothing beyond."""
        first = self.ceil_step(begin)
        end = min(end, self.ephem_end + 1e-6)
        if first >= end:
            return np.empty(0)
        return np.arange(first, end, self.step_size, dtype=float)

    # ── Attitudes and slews ───────────────────────────────────────────────

    def initial_attitude(self, utime: float) -> Attitude:
        """Return the uncommanded initial pose, without simulating a flight.

        ACS chooses its initial roll at the simulation origin and holds that
        pose until commanded. A later query must not fly a hypothetical idle
        trajectory through keep-outs and trigger fault recovery. Callers check
        whether this candidate's actual ingress and hold are safe separately.
        """
        if self._initial_pose is None:
            acs = ACS(config=self.config, log=DITLLog())
            self._initial_pose = acs._advance_attitude(self.origin).state.attitude
        return self._initial_pose

    def idle_hold_candidates(self, near: Attitude, utime: float) -> Iterator[Attitude]:
        """Deterministic alternative attitudes for a whole safe hold."""
        yield self.initial_attitude(utime)
        acs = ACS(config=self.config, log=DITLLog())
        acs.ephem = self.ephem
        acs.ra, acs.dec, acs.roll = near
        for ra, dec in acs._idle_safe_attitude_candidates(utime):
            key = (ra, dec, utime)
            preferred = self._idle_roll_cache.get(key)
            if preferred is None:
                preferred = optimum_body_roll(
                    ra,
                    dec,
                    utime,
                    self.ephem,
                    self.config.solar_panel,
                    self.config.constraint,
                    science_attitude=False,
                )
                self._idle_roll_cache[key] = preferred
            rolls = (
                [preferred]
                if self.config.constraint.ignore_roll
                else acs._idle_safe_roll_candidates(preferred)
            )
            for roll in rolls:
                yield (ra, dec, roll)

    def optimum_roll(self, target: PlanEntry, utime: float) -> float:
        """Return the power-optimal instrument roll for a target at ``utime``."""
        ra, dec = target.position_at(utime)
        constraint = observing_constraint_of(target, self.config.constraint)
        telescope = target.science_telescope()
        # The two are held with the roll: an identifier alone could be that
        # of another object made after the one it was taken from was freed.
        key = (ra, dec, utime, id(constraint), id(telescope))
        held = self._roll_memo.get(key)
        if held is not None and held[0] is constraint and held[1] is telescope:
            return held[2]
        roll = optimum_roll(
            ra,
            dec,
            utime,
            self.ephem,
            self.config.solar_panel,
            constraint,
            telescope=telescope,
        )
        self._roll_memo[key] = (constraint, telescope, roll)
        return roll

    def share_memos(self, other: "SchedulingContext") -> None:
        """Take over the slews and rolls ``other`` has worked out. Both
        contexts must be of the same configuration, ephemeris and span, as
        the contexts a scheduler makes for the passes of one plan are: a
        slew is kept by its attitudes, rate and start, and a roll by its
        direction, time, constraint and telescope, which then give the same
        in either."""
        self._slew_cache = other._slew_cache
        self._roll_memo = other._roll_memo

    def select_instrument_roll(
        self, target: PlanEntry, utime: float
    ) -> tuple[float, bool]:
        """Select a roll and check its request against one guidance evaluation."""
        optimum = self.optimum_roll(target, utime)
        if not isinstance(target, Pointing):
            return optimum, True
        roll = target.requested_roll(
            optimum,
            self.config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg,
        )
        return (optimum, False) if roll is None else (float(roll), True)

    def instrument_roll(self, target: PlanEntry, utime: float) -> float:
        """The instrument roll a target is observed at, at ``utime``: the
        power-optimal roll, or the roll the target asks for (see
        :meth:`Pointing.requested_roll`). An absolute roll beyond the ACS
        limit from the optimum gives the optimum here; :meth:`roll_allowed`
        says whether the target can be observed at that time at all."""
        return self.select_instrument_roll(target, utime)[0]

    def roll_allowed(self, target: PlanEntry, utime: float) -> bool:
        """Whether the roll ``target`` asks for is within the ACS limit of the
        power-optimal roll at ``utime``; True without a request."""
        if not isinstance(target, Pointing):
            return True
        return self.select_instrument_roll(target, utime)[1]

    def slew(
        self,
        start: Attitude,
        end: Attitude,
        slewstart: float,
        *,
        obstype: ObsType = ObsType.PPT,
        obsid: int = 0,
    ) -> Slew:
        """Return the slew ACS would fly between two attitudes from ``slewstart``."""
        fraction = self.slew_rate_fractions.get(int(obsid), 1.0)
        key: tuple[Attitude, Attitude, ObsType, int, float, float | None] | None = None
        if self._time_independent_paths:
            key = (start, end, obstype, obsid, fraction, None)
        elif self._avoiding_paths:
            # Constraint checks use the start rounded to the ephemeris step.
            key = (
                start,
                end,
                obstype,
                obsid,
                fraction,
                self.ephem.timestamp[
                    self.ephem.index(dtutcfromtimestamp(slewstart))
                ].timestamp(),
            )
        cached = self._slew_cache.get(key) if key is not None else None
        if cached is not None:
            return cached.model_copy(
                update={
                    "slewrequest": slewstart,
                    "slewstart": slewstart,
                    "slewend": slewstart + cached.slewtime,
                }
            )
        # Built without validation, which costs more than the slew.
        slew = Slew.model_construct(
            config=self.config,
            ephem=self.ephem,
            constraint=self.config.constraint,
            acs_config=self.config.spacecraft_bus.attitude_control,
            slewrequest=slewstart,
            slewstart=slewstart,
            startra=start[0],
            startdec=start[1],
            startroll=start[2],
            endra=end[0],
            enddec=end[1],
            endroll=end[2],
            obstype=obstype,
            obsid=obsid,
            rate_fraction=fraction,
        )
        slew.calc_slewtime()
        if key is not None:
            self._slew_cache[key] = slew
            return slew.model_copy()
        return slew

    # ── Constraints ───────────────────────────────────────────────────────

    def attitude_violation(
        self, attitude: Attitude, utime: float, mode: ACSMode
    ) -> str | None:
        """Return the constraint a body attitude violates in ``mode``, if any."""
        ra, dec, roll = attitude
        return attitude_constraint_name_for_scopes(
            self.config.constraint,
            self.config.attitude_constraint_scopes_for_mode(mode),
            ra,
            dec,
            utime,
            target_roll=roll,
            acs_mode=mode,
        )

    def science_violation(
        self, entry: PlanEntry, attitude: Attitude, utime: float
    ) -> str | None:
        """Return the constraint violated while observing ``entry``, if any.

        Mounted instruments are checked with science and body constraints in
        their own frames, as DITL records them.
        """
        if entry.forbids_eclipse() is True and self.config.constraint.in_eclipse(
            0, 0, utime
        ):
            return "science_eclipse"
        if entry.moves:
            attitude = entry.target_body_attitude(entry.roll, at=utime)
        if entry.uses_mounted_attitude() or entry.has_own_constraints():
            names = entry.attitude_constraint_names(
                self.config.attitude_constraint_scopes_for_mode(ACSMode.SCIENCE),
                attitude,
                utime,
                ACSMode.SCIENCE,
            )
            return names[0] if names else None
        return self.attitude_violation(attitude, utime, ACSMode.SCIENCE)

    def first_legal_hold(
        self,
        attitude: Attitude,
        begin: float,
        duration: float,
        mode: ACSMode,
        until: float,
    ) -> float | None:
        """The first grid step at or after ``begin``, and no later than
        ``until``, from which ``attitude`` can be held in ``mode`` for
        ``duration`` seconds without a violation; None where there is none.

        A hold that starts at or before a violation and is still running at
        it includes it, so the search goes on from the step after each
        violation it finds.
        """
        start = self.ceil_step(begin)
        while start <= until:
            violation = self.first_hold_violation(
                attitude, start, start + duration, mode
            )
            if violation is None:
                return start
            start = self.ceil_step(violation + self.step_size)
        return None

    def first_hold_violation(
        self, attitude: Attitude, begin: float, end: float, mode: ACSMode
    ) -> float | None:
        """Return the first step in ``[begin, end)`` where a held attitude violates ``mode``."""
        key = (attitude, begin, end, mode)
        if key in self._hold_cache:
            return self._hold_cache[key]
        violation = None
        times = [float(utime) for utime in self.steps(begin, end)]
        # The mode's scopes are the same at every step, so they are resolved
        # once. Each step is then checked scope by scope, in the order
        # attitude_violation checks them.
        constraint = self.config.constraint
        scopes = attitude_constraint_scope_values(
            self.config.attitude_constraint_scopes_for_mode(mode)
        )
        ra, dec, roll = attitude
        with constraint.held_over(times):
            for utime in times:
                if any(
                    attitude_constraint_name_for_scope(
                        constraint,
                        scope,
                        ra,
                        dec,
                        utime,
                        target_roll=roll,
                        acs_mode=mode,
                    )
                    is not None
                    for scope in scopes
                ):
                    violation = utime
                    break
        self._hold_cache[key] = violation
        return violation

    def science_rest(
        self, entry: PlanEntry, slew: Slew
    ) -> tuple[float, Attitude] | None:
        """The departure state after science tracking and its physical brake.

        Use the executor's guidance and motion limits so the next planned
        slew starts from the same attitude, at rest. None means the track or
        its brake cannot be flown safely within this planning horizon.
        """
        attitude = (float(slew.endra), float(slew.enddec), float(slew.endroll))
        if not entry.moves:
            return float(entry.end), attitude
        arrival = AttitudeTrajectory.from_slew(slew, slew.motion_limits).state(
            float(slew.slewend)
        )
        try:
            tracking = target_tracking(entry, arrival, entry.roll, slew.motion_limits)
        except AttitudeExecutionError:
            return None
        if tracking is None:
            return float(entry.end), attitude
        if tracking.end > self.uend:
            return None
        for utime in self.steps(float(entry.end), tracking.end):
            if (
                self.attitude_violation(
                    tracking.state(float(utime)).attitude, float(utime), ACSMode.SLEWING
                )
                is not None
            ):
                return None
        return tracking.end, tracking.state(tracking.end).attitude

    def first_science_violation(
        self, entry: PlanEntry, attitude: Attitude, begin: float, end: float
    ) -> float | None:
        """Return the first step in ``[begin, end)`` where observing ``entry`` is not allowed."""
        eclipse = (
            entry.eclipse_violation(begin, end)
            if entry.forbids_eclipse() is True
            else None
        )
        stop = end if eclipse is None else eclipse
        times = [float(utime) for utime in self.steps(begin, stop)]
        constraint = observing_constraint_of(entry, self.config.constraint)
        with constraint.held_over(times):
            for utime in times:
                if self.science_violation(entry, attitude, utime) is not None:
                    return utime
        return eclipse

    def first_slew_violation(self, slew: Slew, mode: ACSMode) -> float | None:
        """Return the first step during a slew where its path violates ``mode``."""
        times = [float(utime) for utime in self.steps(slew.slewstart, slew.slewend)]
        for utime, sample in zip(times, slew.attitudes(times), strict=True):
            attitude = (float(sample[0]), float(sample[1]), float(sample[2]))
            if self.attitude_violation(attitude, utime, mode) is not None:
                return utime
        return None

    def visibility_windows(self, target: PlanEntry) -> list[tuple[float, float]]:
        """Return when a target is clear of its roll-independent constraints.

        Every roll is excluded outside these windows, so a scheduler can skip
        them before checking a specific roll. A mounted instrument's windows
        follow its science line of sight, not the body attitude.
        """
        if isinstance(target, MovingPointing) and not target.track:
            target.fetch_track()
        key = (
            int(target.obsid),
            float(target.ra),
            float(target.dec),
            getattr(target, "step", None),
            target.instrument_name,
            target.own_constraints_key(),
        )
        cached = self._window_cache.get(key)
        if (
            cached is not None
            and cached[1] == len(target.track)
            and (cached[0] is target.track or cached[0] == target.track)
        ):
            return list(cached[2])
        constraint = (
            target.roll_independent_visibility_constraint()
            if target.constraint is not None
            else self.config.constraint.roll_independent_constraint
        )
        if constraint is None:
            windows = [(self.ustart, self.uend)]
        else:
            result: ConstraintResult | MovingVisibilityResult
            if target.track:
                times = list(self.ephem.timestamp)
                ras, decs = positions_along(
                    target.track, [float(t.timestamp()) for t in times]
                )
                result = constraint.evaluate_moving_body(
                    self.ephem,
                    target_ras=ras.tolist(),
                    target_decs=decs.tolist(),
                    times=times,
                    target_roll=None,
                )
            else:
                result = constraint.evaluate(
                    ephemeris=self.ephem,
                    target_ra=target.ra,
                    target_dec=target.dec,
                    target_roll=None,
                )
            windows = [
                (window.start_time.timestamp(), window.end_time.timestamp())
                for window in result.visibility
            ]
        if target.forbids_eclipse() is True:
            windows = target.observing_windows(windows)
        windows = self.without_repoints(target, windows)
        # Keep the track with its windows so another trajectory cannot reuse them.
        self._window_cache[key] = (target.track, len(target.track), list(windows))
        return windows

    def without_repoints(
        self, target: PlanEntry, windows: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """``windows`` less the antenna repoints, for a target whose category
        forbids a repoint during an observation; unchanged otherwise."""
        coverage = self.coverage
        if coverage is None or not coverage.repoints:
            return windows
        if self.config.observation_categories.antenna_repoints(int(target.obsid)) != (
            "forbidden"
        ):
            return windows
        return cut_windows(windows, coverage.repoint_cuts(self.ustart, self.uend))

    # ── Ground passes ─────────────────────────────────────────────────────

    @property
    def passes(self) -> list[Pass] | None:
        """Supplied bookings; None predicts them, while [] books no passes."""
        return self._passes

    @passes.setter
    def passes(self, passes: Sequence[Pass] | None) -> None:
        self._passes = list(passes) if passes is not None else None
        self._coverage = None

    @property
    def coverage(self) -> StationCoverage | None:
        """Link coverage for passes without spacecraft tracking, or None
        when passes require tracking activities.

        Built from the configuration unless the caller gave it, which takes
        a while for a long run (see
        :class:`~conops.simulation.coverage.StationCoverage`).
        """
        if self._coverage is None:
            self._coverage = StationCoverage.for_config(
                self.config,
                scheduled_passes=(
                    [(p.begin, p.end, p.station) for p in self._passes]
                    if self._passes is not None
                    else None
                ),
            )
        return self._coverage

    @coverage.setter
    def coverage(self, coverage: StationCoverage | None) -> None:
        self._coverage = coverage

    # ── Observation timing ────────────────────────────────────────────────

    def register_timing(self, obsid: int, timing: ObservationTiming) -> None:
        """Give observation ``obsid`` its own budgets, in place of its
        category's, and widen the bounds to cover them."""
        self._own_timings[int(obsid)] = timing
        self.setup_seconds = max(self.setup_seconds, float(timing.setup_seconds))
        self.post_collection_seconds = max(
            self.post_collection_seconds, float(timing.post_collection_seconds)
        )

    def timing_for(self, obsid: int) -> ObservationTiming:
        """The setup, cleanup and handoff budgets of observation ``obsid``:
        its own where registered, else its category's."""
        own = self._own_timings.get(int(obsid))
        return own if own is not None else timing_for(self.config, obsid)

    def setup_for(self, obsid: int) -> float:
        return float(self.timing_for(obsid).setup_seconds)

    def post_collection_for(self, obsid: int) -> float:
        return float(self.timing_for(obsid).post_collection_seconds)

    def predict_passes(self) -> Sequence[Pass]:
        """Predict the ground passes in the horizon, as DITL will when executing.

        Uses the configuration's random seed, so the same passes are predicted
        when the plan is executed. Predicting covers the whole simulation and
        takes several seconds a day of it, so a caller that has the run's
        passes gives them as ``passes`` and they are filtered to the horizon
        instead.
        """
        if self._passes is not None:
            return [
                gspass
                for gspass in self._passes
                if self.ustart <= gspass.begin and gspass.end <= self.uend
            ]
        coverage = self.coverage
        if coverage is not None:
            return [
                p
                for p in coverage.pass_times.passes
                if self.ustart <= p.begin and p.end <= self.uend
            ]
        passtimes = PassTimes(config=self.config)
        # PassTimes.get counts days from midnight UTC of the start date.
        day_start = self.origin - self.origin % 86400
        span = self.simulation_end.timestamp() - day_start
        length = max(1, int(np.ceil(span / 86400)))
        start = self.simulation_start
        passtimes.get(start.year, start.timetuple().tm_yday, length)
        return [
            gspass
            for gspass in passtimes.passes
            if self.ustart <= gspass.begin and gspass.end <= self.uend
        ]

    def tracking_rest(
        self, gspass: Pass, profile: Sequence[Attitude], acquire: float
    ) -> tuple[float, Attitude] | None:
        """Return when a tracked contact comes to rest, and the attitude it rests at.

        See :func:`tracking_rest`.
        """
        return tracking_rest(
            gspass, profile, acquire, self.config.spacecraft_bus.attitude_control
        )


def tracking_samples(
    gspass: Pass, profile: Sequence[Attitude], acquire: float
) -> list[tuple[float, Attitude]]:
    """Return the timed attitudes ACS tracks after acquiring at ``acquire``.

    Acquisition holds the attitude the profile calls for at that moment, and
    the profile is picked up from the first sample after it, exactly as
    :meth:`~conops.simulation.acs.ACS._start_pass` builds its trajectory.
    """
    held = gspass.attitude_for_profile_at(list(profile), acquire)
    if held is None:
        return []
    samples: list[tuple[float, Attitude]] = [(float(acquire), held)]
    samples.extend(
        (float(utime), (float(ra), float(dec), float(roll)))
        for utime, (ra, dec, roll) in zip(gspass.utime, profile, strict=True)
        if float(utime) > acquire
    )
    return samples


def tracking_rest(
    gspass: Pass,
    profile: Sequence[Attitude],
    acquire: float,
    attitude_control: AttitudeControlSystem,
) -> tuple[float, Attitude] | None:
    """Return when a tracked contact comes to rest, and the attitude it rests at.

    ACS cannot stop a tracking rate instantly: it brakes past the profile's
    last sample, so a contact neither ends at that sample's attitude nor at the
    contact's end time. Tracking starts from rest at ``acquire``, so a late
    acquisition has to turn harder to catch the profile up. Returns None when
    the profile cannot be flown within the motion limits.
    """
    samples = tracking_samples(gspass, profile, acquire)
    if not samples:
        return None
    if len(samples) < MIN_SAMPLES:
        # A single sample is held, not tracked, so there is nothing to brake.
        return float(gspass.end), samples[-1][1]
    try:
        trajectory = AttitudeTrajectory.tracking(
            samples, attitude_control, initial_rate=(0.0, 0.0, 0.0)
        )
    except AttitudeExecutionError:
        return None
    return float(trajectory.end), trajectory.state(trajectory.end).attitude


def science_tracking(
    entry: PlanEntry, limits: AttitudeControlSystem
) -> AttitudeTrajectory | None:
    """The moving-science trajectory installed by ACS, including its stop."""
    begin = float(entry.begin) + float(entry.slewtime or 0)
    attitude = entry.spacecraft_attitude or entry.target_body_attitude()
    q = attitude_to_quat(*attitude)
    arrival = AttitudeState(
        utime=begin, quaternion=(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    )
    return target_tracking(entry, arrival, entry.roll, limits)


def science_rest(
    entry: PlanEntry, limits: AttitudeControlSystem
) -> tuple[float, Attitude]:
    """Rest after tracking, including the terminal braking used by ACS."""
    trajectory = science_tracking(entry, limits)
    if trajectory is None:
        return float(entry.end), entry.target_body_attitude()
    return float(trajectory.end), trajectory.state(trajectory.end).attitude


def contact_tracking(
    gspass: Pass, acquire: float, limits: AttitudeControlSystem
) -> AttitudeTrajectory | None:
    """The selected body-tracking contact as ACS flies it, including its stop."""
    if not gspass.requires_tracking:
        return None
    profile = list(
        zip(
            gspass.ra,
            gspass.dec,
            gspass.roll or [gspass.gsstartroll] * len(gspass.ra),
            strict=True,
        )
    )
    samples = tracking_samples(gspass, profile, acquire)
    if len(samples) < MIN_SAMPLES:
        return None
    return AttitudeTrajectory.tracking(samples, limits, initial_rate=(0.0, 0.0, 0.0))
