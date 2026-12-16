import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import rust_ephem
from pydantic import BaseModel, ConfigDict

from ..common import ACSMode, unixtime2date, whole_steps
from ..config import (
    AttitudeControlSystem,
    Constraint,
    MissionConfig,
    ObservationTiming,
    ScienceData,
)
from ..config.acs import scheduled_slew_time
from ..config.config import housekeeping_while_waiting
from ..config.data_storage import RecorderView
from ..config.observation_categories import ObservationCategories
from ..config.observation_groups import (
    ObservationGroup,
    ObservationGroups,
    group_start_wait,
)
from ..ditl.ditl_log import DITLLog
from ..simulation.slew import Slew
from . import Pointing
from .merit import MeritBreakdown, MeritModel
from .plan_entry import extra_data_gb, instrument_modes_of, snapshot_min_seconds
from .sequence import ObservationSequence
from .visits import VisitWindow

if TYPE_CHECKING:
    from ..simulation.coverage import StationCoverage


class TargetSlewEstimate(BaseModel):
    """Estimated slew cost used for target selection."""

    model_config = ConfigDict(frozen=True)

    slewtime: float
    slewdist: float
    slewpath: tuple[list[float], list[float]] | None = None
    instrument_roll: float | None = None
    spacecraft_attitude: tuple[float, float, float] | None = None


class TargetQueue:
    """TargetQueue class, contains a list of targets for Spacecraft to observe."""

    targets: list[Pointing]
    ephem: rust_ephem.Ephemeris | None
    utime: float
    log: DITLLog | None
    constraint: Constraint | None
    acs_config: AttitudeControlSystem | None
    config: MissionConfig | None
    random_seed: int
    prefer: Callable[[int], bool | float | None] | None
    """Returns, for an obsid, whether to favour it, such as a target a
    long-range allocation assigns to now: the seconds of its exposure still
    allocated to now, or a bool, or None for a target favoured without limit,
    such as one the allocation never considered. None for the attribute (the
    default) treats all targets alike."""
    allocation_bonus: float
    """Fraction of its value a preferred target gains."""

    def __init__(
        self,
        config: MissionConfig | None = None,
        ephem: rust_ephem.Ephemeris | None = None,
        log: DITLLog | None = None,
    ):
        # Extract config parameters from Config object
        if config is None:
            raise ValueError("Config must be provided to TargetQueue")
        self.config = config
        self.constraint = config.constraint
        self.acs_config = config.spacecraft_bus.attitude_control
        self.observation_timing = config.payload.observation_timing
        self.coverage: "StationCoverage | None" = None
        """The run's link coverage for passes without spacecraft tracking:
        a candidate whose category forbids antenna repoints during an
        observation is kept between them."""

        self.targets = []
        self.ephem = ephem
        self.utime = 0.0
        self._opening_utime: float | None = None
        """When the request openings were last computed."""
        self._opening_allowance: float | None = None
        """The slew allowance those openings were computed with."""
        self._requests_by_obsid: dict[int, Pointing] = {}
        """The requests behind those openings."""
        self._due_requests: list[Pointing] = []
        self._held_outside_group: frozenset[int] = frozenset()
        """The requests whose protected start had come when the openings
        were computed."""
        self.log = log
        # Optional weight to penalize long slews when selecting next target
        self.slew_distance_weight = config.targets.slew_distance_weight
        self.slew_time_weight = config.targets.slew_time_weight
        self.collection_time_weight = config.targets.collection_time_weight
        self.data_volume_weight = config.targets.data_volume_weight
        self.radiator_sun_exposure_weight = config.targets.radiator_sun_exposure_weight
        self.radiator_earth_exposure_weight = (
            config.targets.radiator_earth_exposure_weight
        )
        self.random_seed = config.random_seed if config.random_seed is not None else 0
        self.merit_model = MeritModel(config)
        self._previous_obsid: int | None = None
        self._collected_at: float | None = None
        self.prefer = None
        self.allocation_bonus = 0.5

    def _allocated_seconds(self, target: Pointing) -> float:
        """Seconds of the target's exposure the allocation still gives to
        now: none without a preference, unlimited where the preference does
        not limit the target, as for a request the allocation never
        considered."""
        if self.prefer is None:
            return 0.0
        remaining = self.prefer(int(target.obsid))
        if remaining is None or remaining is True:
            return math.inf
        if remaining is False:
            return 0.0
        return max(0.0, float(remaining))

    def _bonus(
        self, target: Pointing, collection_seconds: float | None = None
    ) -> float:
        """Fraction of its value a target gains for being preferred: the
        allocation bonus for the part of a snapshot of ``collection_seconds``
        the allocated seconds remaining cover, and all of it where the
        snapshot's length is not known, as a bound. Exposure beyond the
        allocation competes at its ordinary merit."""
        remaining = self._allocated_seconds(target)
        if remaining <= 0.0:
            return 0.0
        if collection_seconds is None or collection_seconds <= 0.0:
            return self.allocation_bonus
        return self.allocation_bonus * min(1.0, remaining / collection_seconds)

    def allocation_term(
        self, target: Pointing, value: float, collection_seconds: float | None = None
    ) -> float:
        """What the allocation adds to a candidate's ``value``, for the
        ``collection_seconds`` it would collect now, or a full snapshot
        where that is not known (see :meth:`_bonus`)."""
        if collection_seconds is None:
            exposure = target.exptime if target.exptime is not None else target.ss_max
            collection_seconds = min(float(target.ss_max), float(exposure))
        return self._bonus(target, collection_seconds) * value

    def _with_allocation(
        self, terms: MeritBreakdown, target: Pointing, collection_seconds: float
    ) -> MeritBreakdown:
        """``terms`` with the allocation's term for a snapshot collecting
        ``collection_seconds``."""
        allocation = self.allocation_term(target, terms.value, collection_seconds)
        if not allocation:
            return terms
        return terms.model_copy(update={"allocation": allocation})

    def __getitem__(self, number: int) -> Pointing:
        return self.targets[number]

    def __len__(self) -> int:
        return len(self.targets)

    def append(self, target: Pointing) -> None:
        # The factory binds the runtime configuration before appending its
        # request copies; unnamed modes must satisfy that payload's rules.
        target.check_instrument_modes()
        self.targets.append(target)

    def add_request(self, request: Pointing) -> Pointing:
        """Add a request built elsewhere, prepared as :meth:`add` prepares its pointing."""
        assert self.config is not None
        telescope = self.config.payload.telescope_for_target(request.instrument_name)
        request.instrument_name = telescope.name if telescope is not None else None
        request.config = self.config
        request.constraint = self.config.constraint
        request.ephem = (
            self.ephem if self.ephem is not None else self.config.constraint.ephem
        )
        request.acs_config = self.config.spacecraft_bus.attitude_control
        if request.visit_windows:
            request.exptime = request.visits * request.per_visit_seconds
        elif request.sequence is not None:
            request.exptime = request.visits * request.sequence.science_seconds
        elif request.exptime is None:
            request.exptime = request.ss_max
        request.check_instrument_modes()
        request.visibility()
        self.targets.append(request)
        return request

    def add(
        self,
        ra: float = 0.0,
        dec: float = 0.0,
        obsid: int = 0,
        name: str = "FakeTarget",
        merit: float = 100.0,
        exptime: int = 1000,
        ss_min: int = 300,
        ss_max: int = 86400,
        instrument_name: str | None = None,
        deadline: float | None = None,
        earliest_start: float | None = None,
        science_data: Mapping[str, ScienceData] | None = None,
        sequence: ObservationSequence | None = None,
        visits: int = 1,
        visit_windows: Sequence[VisitWindow] | None = None,
        instrument_modes: Mapping[str, str] | None = None,
        roll_deg: float | None = None,
        roll_offset_deg: float | None = None,
        protect_opening: bool = False,
    ) -> Pointing:
        """Add a pointing target to the queue.

        Creates a new Pointing object with the specified parameters and adds it to the queue.

        Args:
            ra: Right ascension in degrees
            dec: Declination in degrees
            obsid: Observation ID
            name: Target name
            merit: Merit value for scheduling priority
            exptime: Exposure time in seconds
            ss_min: Minimum snapshot size in seconds
            ss_max: Maximum snapshot size in seconds
            instrument_name: Science instrument to observe with
            deadline: Latest time (Unix seconds) science collection may begin
            earliest_start: Earliest time (Unix seconds) science collection
                may begin
            science_data: Science data observing the target generates, keyed
                by instrument name; other instruments generate their own
            sequence: The steps a visit of the target observes, if any
            visits: How many visits of the sequence are wanted
            visit_windows: When each visit may begin collecting, one visit
                per window; the target is selected only while an unvisited
                window is open
            instrument_modes: The instruments the observation uses and the
                mode each is in, by name; instruments not named idle
            roll_deg: The instrument roll to observe at, in degrees, instead
                of the power-optimal roll
            roll_offset_deg: An offset from the power-optimal roll to observe
                at, in degrees; give this or ``roll_deg``, not both
            protect_opening: Keep the target's window from its opening, rather
                than from the latest start that meets its deadline

        Returns:
            The added target.
        """

        assert self.config is not None
        telescope = self.config.payload.telescope_for_target(instrument_name)
        pointing = Pointing(
            config=self.config,
            ra=ra,
            dec=dec,
            obsid=obsid,
            name=name,
            merit=merit,
            ss_min=ss_min,
            ss_max=ss_max,
            instrument_name=telescope.name if telescope is not None else None,
            deadline=deadline,
            earliest_start=earliest_start,
            science_data=dict(science_data or {}),
            sequence=sequence,
            visits=visits,
            instrument_modes=dict(instrument_modes or {}),
            visit_windows=list(visit_windows or []),
            roll_deg=roll_deg,
            roll_offset_deg=roll_offset_deg,
            protect_opening=protect_opening,
        )
        if pointing.visit_windows:
            pointing.exptime = pointing.visits * pointing.per_visit_seconds
        else:
            pointing.exptime = (
                visits * sequence.science_seconds if sequence is not None else exptime
            )
        # A request naming no modes uses every instrument with modes.
        pointing.check_instrument_modes()
        pointing.visibility()
        self.targets.append(pointing)
        return pointing

    def _timing(self, target: Pointing) -> ObservationTiming:
        """The timing budgets of ``target``: its own where it has them, else
        its category's where that sets them, else the queue's, which is the
        payload's unless changed."""
        own = getattr(target, "own_timing", None)
        if isinstance(own, ObservationTiming):
            return own
        categories = getattr(self.config, "observation_categories", None)
        obsid = getattr(target, "obsid", None)
        # A test double's target has no number for an obsid.
        if isinstance(categories, ObservationCategories) and isinstance(
            obsid, (int, float)
        ):
            timing = categories.get_category(int(obsid)).observation_timing
            if timing is not None:
                return timing
        return self.observation_timing

    def _visit_overhead(self, target: Pointing) -> float:
        """Seconds a visit of a sequence target takes beyond its science and
        the payload's budgets; 0 for a plain pointing or a test double."""
        overhead = getattr(target, "sequence_overhead_seconds", None)
        if getattr(target, "sequence", None) is None or not callable(overhead):
            return 0.0
        seconds = overhead(self.acs_config, self._timing(target))
        return float(seconds) if isinstance(seconds, (int, float)) else 0.0

    def _member_seconds(self, target: Pointing) -> float:
        """Seconds ``target`` still takes as a member of a group: the science
        it has left, the calibration steps and step slews of a sequence
        visit, and its setup and cleanup. The slews between members are not
        counted."""
        timing = self._timing(target)
        budgets = (
            getattr(timing, "setup_seconds", 0.0),
            getattr(timing, "cleanup_seconds", 0.0),
        )
        return (
            float(target.exptime or 0.0)
            + self._visit_overhead(target)
            + sum(float(b) for b in budgets if isinstance(b, (int, float)))
        )

    def _repoints_forbidden(self, target: Pointing) -> bool:
        """Whether an antenna repoint must not fall in an observation of ``target``."""
        if self.coverage is None or not self.coverage.repoints:
            return False
        assert self.config is not None
        categories = self.config.observation_categories
        return categories.antenna_repoints(int(target.obsid)) == "forbidden"

    def meritsort(self) -> None:
        """Sort target queue by merit, ranking targets not visible now below
        every visible target."""
        self.targets.sort(
            key=lambda target: (
                target.merit + self.allocation_term(target, target.merit)
                if self._visible_now(target)
                else -900,
                self._target_tie_breaker(target),
            ),
            reverse=True,
        )

    def _visible_now(self, target: Pointing) -> bool:
        """Whether ``target`` is visible at the queue's current time."""
        # Cached per utime: the same utime is checked many times per fetch.
        utime = self.utime
        if getattr(target, "_vis_cache_utime", None) != utime:
            target._vis_cache_utime = utime  # type: ignore[attr-defined]
            # A windowed target is checked at the visit it would be selected
            # for now, which its window may point elsewhere.
            visit = (
                target.visit_pointing(target.next_visit(utime))
                if isinstance(getattr(target, "visit_windows", None), list)
                else target
            )
            target._vis_cache_result = visit.visible(utime, utime)  # type: ignore[attr-defined]
        return getattr(target, "_vis_cache_result", None) is not False

    def _target_tie_breaker(self, target: Pointing) -> int:
        """Return a deterministic tie-break value for equal-merit targets."""
        cached: int | None = getattr(target, "_tie_breaker_cache", None)
        if cached is not None:
            return cached
        identifier = getattr(target, "obsid", None)
        if identifier is None:
            identifier = getattr(target, "targetid", None)
        if identifier is None:
            identifier = getattr(target, "name", "")
        payload = f"{self.random_seed}:{identifier}".encode()
        value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
        target._tie_breaker_cache = value  # type: ignore[attr-defined]
        return value

    def _candidate_collection_seconds(
        self,
        target: Pointing,
        visibility_window: list[float],
        utime: float,
        deadline: float | None = None,
        slewtime: float | None = None,
    ) -> float:
        """Estimate useful science collection available after the slew."""
        end = float(visibility_window[1])
        if deadline is not None:
            end = min(end, float(deadline))
        collection_start, collection_end = self._timing(target).collection_window(
            utime, float(target.slewtime if slewtime is None else slewtime), end
        )
        window_seconds = max(0.0, collection_end - collection_start)
        max_snapshot = float(target.ss_max)
        overhead = self._visit_overhead(target)
        if overhead > 0.0:
            # A sequence visit runs whole or not at all: its science, with
            # the calibration and slews between its steps around it.
            if window_seconds < max_snapshot + overhead:
                return 0.0
            return max_snapshot
        remaining_exposure = target.exptime
        if remaining_exposure is None:
            return min(window_seconds, max_snapshot)
        return min(window_seconds, float(remaining_exposure), max_snapshot)

    def allocation_bound(self, target: Pointing, value: float) -> float:
        """The most the allocation can add to a candidate's ``value``: the
        whole bonus, which a snapshot short enough for the allocated seconds
        to cover gets (see :meth:`_bonus`)."""
        return self._bonus(target) * value

    def _can_fit_min_snapshot_with_zero_slew(
        self,
        target: Pointing,
        utime: float,
        last_unix: float,
        collection_deadline: Callable[[Pointing, float], float | None] | None = None,
    ) -> bool:
        """Check if a candidate can fit under the current rules with no slew.

        This is only an impossibility filter. If zero slew cannot fit the
        immediate visibility/deadline window, any nonnegative slew also cannot.
        """
        zero_slew_endtime = (
            utime
            + float(snapshot_min_seconds(target))
            + self._timing(target).total_seconds
            + self._visit_overhead(target)
        )
        if zero_slew_endtime > last_unix:
            zero_slew_endtime = last_unix

        visibility_window = target.visible(utime, zero_slew_endtime)
        if not visibility_window:
            return False

        # A deadline can only shorten collection. Reject insufficient exposure
        # or visibility before asking the caller to optimize the attitude.
        if self._candidate_collection_seconds(
            target, visibility_window, utime, slewtime=0.0
        ) < float(snapshot_min_seconds(target)):
            return False
        if collection_deadline is None:
            return True
        deadline = collection_deadline(target, utime)
        collection_seconds = self._candidate_collection_seconds(
            target=target,
            visibility_window=visibility_window,
            utime=utime,
            deadline=deadline,
            slewtime=0.0,
        )
        return collection_seconds >= float(snapshot_min_seconds(target))

    def _score_upper_bound_pruning_is_safe(self) -> bool:
        """Return True when configured weights make the score bound conservative."""
        return (
            self.slew_distance_weight >= 0.0
            and self.slew_time_weight >= 0.0
            and self.collection_time_weight >= 0.0
            and self.radiator_sun_exposure_weight >= 0.0
            and self.radiator_earth_exposure_weight >= 0.0
        )

    def _candidate_score_upper_bound(
        self,
        target: Pointing,
        utime: float,
        last_unix: float,
    ) -> float:
        """Calculate a conservative best possible score before slew estimation.

        This ignores all nonnegative penalties and assumes zero slew. If that
        optimistic score cannot beat the current best score, the real score
        cannot either.
        """
        zero_slew_endtime = (
            utime
            + float(snapshot_min_seconds(target))
            + self._timing(target).total_seconds
            + self._visit_overhead(target)
        )
        if zero_slew_endtime > last_unix:
            zero_slew_endtime = last_unix

        visibility_window = target.visible(utime, zero_slew_endtime)
        if not visibility_window:
            return -np.inf

        upper_bound = (float(target.merit) + self.merit_model.max_dynamic_value) * (
            1.0 + self._bonus(target)
        ) + self.merit_model.group_contiguity_weight
        if self.collection_time_weight > 0.0:
            collection_seconds = self._candidate_collection_seconds(
                target=target,
                visibility_window=visibility_window,
                utime=utime,
                slewtime=0.0,
            )
            upper_bound += self.collection_time_weight * (collection_seconds / 60.0)
        return upper_bound

    def _estimate_slew(
        self,
        target: Pointing,
        ra: float,
        dec: float,
        roll: float | None,
        slew_estimator: Callable[[Pointing], TargetSlewEstimate] | None,
    ) -> None:
        if slew_estimator is None:
            assert self.acs_config is not None
            if self.acs_config.direction_dependent_slew:
                target.slewtime = target.calc_slewtime(ra, dec, roll)
            else:
                target.slewtime = target.calc_slewtime(ra, dec)
            if issubclass(type(target), Pointing) and target.uses_mounted_attitude():
                target.spacecraft_attitude = target.target_body_attitude()
            return

        estimate = slew_estimator(target)
        target.slewtime = scheduled_slew_time(estimate.slewtime)
        target.slewdist = estimate.slewdist
        if estimate.instrument_roll is not None:
            target.roll = estimate.instrument_roll
        target.spacecraft_attitude = estimate.spacecraft_attitude
        if estimate.slewpath is not None:
            target.slewpath = estimate.slewpath

    def _bounds(
        self, target: Pointing, utime: float
    ) -> tuple[float | None, float | None]:
        """When ``target`` may begin collecting if selected at ``utime``: its
        next visit window's bounds, or its own earliest start and deadline,
        narrowed by its group's window."""
        start, deadline = self._own_bounds(target, utime)
        group = self.merit_model.group(target)
        group_start, group_deadline = group.bounds if group else (None, None)
        if group_start is not None:
            start = group_start if start is None else max(start, group_start)
        if group_deadline is not None:
            deadline = (
                group_deadline if deadline is None else min(deadline, group_deadline)
            )
        return start, deadline

    @staticmethod
    def _own_bounds(
        target: Pointing, utime: float
    ) -> tuple[float | None, float | None]:
        """:meth:`_bounds` without the target's group."""
        windows = getattr(target, "visit_windows", None)
        # A test double's target has no windows.
        if isinstance(windows, list) and windows:
            return target.window_bounds(utime)
        start = getattr(target, "earliest_start", None)
        deadline = getattr(target, "deadline", None)
        return (
            start if isinstance(start, (int, float)) else None,
            deadline if isinstance(deadline, (int, float)) else None,
        )

    def _open_at(self, target: Pointing, utime: float) -> bool:
        """Whether ``target`` may be selected at ``utime``: at or after its
        earliest start and by its deadline, or within an unvisited visit
        window, and, with cadence counting, a cadence after its last visit;
        a target whose windows are all past or visited is not."""
        windows = getattr(target, "visit_windows", None)
        if (
            isinstance(windows, list)
            and windows
            and self._own_bounds(target, utime)[1] is None
        ):
            return False
        # Its group's window narrows its own.
        start, deadline = self._bounds(target, utime)
        if deadline is not None and utime > deadline:
            return False
        if not self._cadence_due(target, utime):
            return False
        if not self._within_budget(target):
            return False
        # Selected now, it collects after now.
        return start is None or utime >= start

    def _finished(self, target: Pointing) -> bool:
        """Whether ``target`` takes no more science: done, or with less
        exposure left than its minimum snapshot."""
        if target.done:
            return True
        left = getattr(target, "exptime", None)
        return isinstance(left, (int, float)) and left < snapshot_min_seconds(target)

    def _observable_later(self, target: Pointing, utime: float) -> bool:
        """Whether ``target`` can still be selected at or after ``utime``:
        its deadline has not passed, its budget has room for it and it is
        visible again before the ephemeris ends."""
        if not target.merit > 0:
            return False
        windows = getattr(target, "visit_windows", None)
        if (
            isinstance(windows, list)
            and windows
            and self._own_bounds(target, utime)[1] is None
        ):
            return False
        _, deadline = self._bounds(target, utime)
        if deadline is not None and utime > deadline:
            return False
        if not self._within_budget(target):
            return False
        visibility = getattr(target, "windows", None)
        if not isinstance(visibility, list):
            return True
        return any(float(window[1]) > utime for window in visibility)

    def _windows_to_take(self, target: Pointing, utime: float) -> list[float]:
        """When each chance ``target`` still has to be observed closes, at
        ``utime``: the deadline of each visit window not yet visited and
        not yet closed, or the target's own deadline where it has no visit
        windows. Empty for a target with no deadline of either kind, and
        for one that is finished."""
        if self._finished(target):
            return []
        windows = getattr(target, "visit_windows", None)
        if isinstance(windows, list) and windows:
            return [
                float(window.deadline)
                for index, window in enumerate(windows)
                if window.deadline >= utime and not target.visit_complete(index)
            ]
        deadline = getattr(target, "deadline", None)
        if isinstance(deadline, (int, float)) and deadline >= utime:
            return [float(deadline)]
        return []

    def consecutive_holds(self, utime: float) -> dict[int, str]:
        """The targets that a consecutive observation group keeps from being
        selected at ``utime``, each with the reason.

        A consecutive group's targets are observed in the order of its
        members. A member waits for the members before it to finish, and
        once one of the group has collected science, every target outside
        the group waits until the group has finished. The group ends early
        at a member that can no longer be observed, and the members after
        it are then not observed at all.
        """
        groups = getattr(self.merit_model, "groups", None)
        consecutive = (
            groups.consecutive if isinstance(groups, ObservationGroups) else []
        )
        if not consecutive:
            return {}
        queued = {
            int(target.obsid): target
            for target in self.targets
            if isinstance(getattr(target, "obsid", None), (int, float))
        }
        held: dict[int, str] = {}
        open_to: dict[int, str] = {}
        """The member each group under way is waiting for, with the group."""
        for group in consecutive:
            present = [queued[obsid] for obsid in group.members if obsid in queued]
            unfinished = [t for t in present if not self._finished(t)]
            if not unfinished:
                continue
            current = unfinished[0]
            if not self._observable_later(current, utime):
                for target in unfinished:
                    held[int(target.obsid)] = (
                        f"group {group.name!r} ended at member {current.obsid}, "
                        "which can no longer be observed"
                    )
                continue
            for target in unfinished[1:]:
                held[int(target.obsid)] = (
                    f"group {group.name!r} observes {current.obsid} first"
                )
            if len(unfinished) < len(present) or any(
                t.collected_seconds > 0 for t in present
            ):
                open_to[int(current.obsid)] = group.name
            elif not group.has_window:
                # A group with no window of its own can begin later; a
                # request whose window would close while the group runs
                # cannot. The group waits for it (see group_start_wait).
                members = set(group.members)
                needed = sum(self._member_seconds(t) for t in unfinished)
                closing = [
                    (obsid, closes)
                    for obsid, target in queued.items()
                    if obsid not in members
                    for closes in self._windows_to_take(target, utime)
                ]
                wait = group_start_wait(
                    utime, needed, [(float("inf"), closes) for _, closes in closing]
                )
                if wait is not None:
                    first = min(
                        (pair for pair in closing if utime <= pair[1] < utime + needed),
                        key=lambda pair: pair[1],
                    )
                    held[int(current.obsid)] = (
                        f"group {group.name!r} has no window and waits for "
                        f"{first[0]}, whose window closes before the group would end"
                    )
        outside: set[int] = set()
        if open_to:
            names = ", ".join(repr(name) for name in sorted(set(open_to.values())))
            for obsid in queued:
                if obsid not in open_to and obsid not in held:
                    held[obsid] = f"group {names} is under way"
                    outside.add(obsid)
        self._held_outside_group = frozenset(outside)
        return held

    def groups_under_way(self) -> list[tuple[ObservationGroup, list[Pointing]]]:
        """Each consecutive group that has begun and has members still to
        observe, with those members in order. No science of a target outside
        the group is observed until they have finished."""
        groups = getattr(self.merit_model, "groups", None)
        consecutive = (
            groups.consecutive if isinstance(groups, ObservationGroups) else []
        )
        queued = {
            int(target.obsid): target
            for target in self.targets
            if isinstance(getattr(target, "obsid", None), (int, float))
        }
        under_way = []
        for group in consecutive:
            present = [queued[obsid] for obsid in group.members if obsid in queued]
            unfinished = [t for t in present if not self._finished(t)]
            if unfinished and (
                len(unfinished) < len(present)
                or any(t.collected_seconds > 0 for t in present)
            ):
                under_way.append((group, unfinished))
        return under_way

    def science_budget_left(self, target: Pointing) -> float | None:
        """Science the target may still collect within its time budgets; None without one."""
        # Cached for the selection under way: every candidate checks one time.
        if self._collected_at != self.utime:
            self._collected_at = self.utime
            self._collected = self.merit_model.collected(self.targets)
        return self.merit_model.budget_left(target, *self._collected)

    def _within_budget(self, target: Pointing) -> bool:
        """Whether the target's budgets leave room for a visit of it."""
        left = self.science_budget_left(target)
        if left is None:
            return True
        sequence = getattr(target, "sequence", None)
        need = (
            float(sequence.science_seconds)
            if sequence is not None
            else float(snapshot_min_seconds(target))
        )
        return left >= need

    def _cadence_due(self, target: Pointing, utime: float) -> bool:
        """Whether a cadence target's next visit is due: a cadence after its
        last visit, or at once while a visit cut short is still owed, as
        the planners take it again."""
        merit_model = self.merit_model
        if merit_model.cadence_weight <= 0.0:
            return True
        interval = merit_model.category(target).cadence_seconds
        last = getattr(target, "last_collection_time", None)
        if interval is None or not isinstance(last, (int, float)):
            return True
        if self._cut_visit_owed(target, float(last)):
            return True
        return utime >= float(last) + float(interval)

    @staticmethod
    def _cut_visit_owed(target: Pointing, last: float) -> bool:
        """Whether the visit ``target`` last collected in, at ``last``, was
        cut short and is still to be taken again: its window not yet
        visited whole, or, without windows, an interruption since."""
        windows = getattr(target, "visit_windows", None)
        if isinstance(windows, list) and windows:
            index = target.visit_index_at(last)
            return index is not None and not target.visit_complete(index)
        interruptions = getattr(target, "interruptions", None)
        return (
            isinstance(interruptions, tuple)
            and bool(interruptions)
            and interruptions[-1] >= last
        )

    def _slew_allowance(self) -> float | None:
        """The time to allow for reaching any request once its protected
        start comes: the dispatch step on which it is selected, since an
        observation ends on a step, and the ACS slew upper bound. None where
        the configuration gives no bound."""
        assert self.config is not None
        try:
            bound = Slew.duration_upper_bound(
                self.config.spacecraft_bus.attitude_control
            )
        except (ValueError, TypeError):
            return None
        if not isinstance(bound, (int, float)):
            return None
        step = getattr(self.ephem, "step_size", None)
        # A test double's ephemeris has no step.
        if isinstance(step, (int, float)) and not isinstance(step, bool):
            return float(bound) + float(step)
        return float(bound)

    def _request_seconds(self, target: Pointing) -> float:
        """What a request must collect once it starts: a whole visit for a
        target with visit windows, else its minimum snapshot."""
        windows = getattr(target, "visit_windows", None)
        if isinstance(windows, list) and windows:
            seconds = getattr(target, "per_visit_seconds", None)
            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
                return float(seconds)
        return float(snapshot_min_seconds(target))

    def _latest_visible_start(
        self, target: Pointing, opening: float, latest: float
    ) -> float | None:
        """The latest time in ``[opening, latest]`` from which ``target`` is
        visible for what it must collect, from its visibility windows; None
        when it has no such time, or no windows to speak of."""
        windows = getattr(target, "windows", None)
        if not isinstance(windows, list):
            return None
        need = self._request_seconds(target)
        best: float | None = None
        for window in windows:
            try:
                begin, end = float(window[0]), float(window[1])
            except (TypeError, ValueError, IndexError):
                return None
            if begin > latest or end < opening:
                continue
            start = min(latest, end - need)
            if start >= max(begin, opening) and (best is None or start > best):
                best = start
        return best

    def _protected_start(
        self, target: Pointing, utime: float, allowance: float | None
    ) -> float | None:
        """The time dispatch keeps for ``target`` to start: the latest start
        that still meets its deadline, less the slew ``allowance`` (see
        :meth:`_slew_allowance`) and its setup, floored at its opening; its
        opening itself when it asks (``protect_opening``). A target not
        visible then is kept from the latest earlier time it is visible for
        what it must collect, or, without one, from its first visibility
        after. None for a target with no deadline that does not ask, which
        is not protected, and for one that cannot meet its deadline."""
        start, deadline = self._bounds(target, utime)
        protect = getattr(target, "protect_opening", False) is True
        if deadline is None and not protect:
            return None
        opening = max(float(start), utime) if start is not None else utime
        latest = opening
        if deadline is not None and not protect:
            setup = self._timing(target).setup_seconds
            latest = max(opening, float(deadline) - (allowance or 0.0) - setup)
        protected = target.next_vis(latest)
        if not isinstance(protected, (int, float)) or isinstance(protected, bool):
            return None
        if protected > latest:
            # Not visible at its latest start: kept from the latest earlier
            # time it is visible for what it must collect, if there is one.
            earlier = self._latest_visible_start(target, opening, latest)
            if earlier is not None:
                protected = earlier
        if deadline is not None and protected > deadline:
            return None
        return float(protected)

    def _can_wait_for(
        self,
        target: Pointing,
        utime: float,
        allowance: float | None,
        opening: float,
        other: Pointing,
    ) -> bool:
        """Whether ``target`` still meets its own deadline if it begins after
        ``other``, a request kept from ``opening``: with no deadline it can;
        else its latest start, its deadline less the slew allowance and its
        setup, must be at or after the other's start plus the allowance,
        the other's overheads and what the other must collect."""
        _, deadline = self._bounds(target, utime)
        if deadline is None:
            return True
        allow = allowance or 0.0
        latest = float(deadline) - allow - self._timing(target).setup_seconds
        after_other = (
            opening
            + allow
            + self._timing(other).total_seconds
            + self._request_seconds(other)
        )
        return latest >= after_other

    def request_openings(self, utime: float) -> list[tuple[float, float, int]]:
        """The requests dispatch keeps time for after ``utime``, as
        ``(start, value, obsid)`` in time order: each request's protected
        start (see :meth:`_protected_start`), where that is still to come."""
        openings: list[tuple[float, float, int]] = []
        allowance = self._slew_allowance()
        self._opening_allowance = allowance
        self._opening_utime = utime
        self._requests_by_obsid = {}
        self._due_requests = []
        # A consecutive group under way takes no other science until it has
        # finished, so no time is kept for a request it holds back: the
        # group's own members would otherwise give way to a request that
        # cannot be observed, and the group would stand idle.
        self.consecutive_holds(utime)
        held_outside = self._held_outside_group
        for other in self.targets:
            if other.done or other.merit <= 0:
                continue
            if int(other.obsid) in held_outside:
                continue
            # A windowed request is kept for the visit it would be selected
            # for now, which its window may point elsewhere.
            visit = (
                other.visit_pointing(other.next_visit(utime))
                if isinstance(getattr(other, "visit_windows", None), list)
                else other
            )
            protected = self._protected_start(visit, utime, allowance)
            if protected is None:
                continue
            if protected <= utime:
                # Its protected start has come: a candidate that can wait
                # for it gives way to it now.
                self._due_requests.append(other)
                continue
            value = float(other.merit) * (1.0 + self._bonus(other))
            openings.append((protected, value, int(other.obsid)))
            self._requests_by_obsid[int(other.obsid)] = other
        openings.sort()
        return openings

    def _due_request_to_wait_for(
        self,
        target: Pointing,
        utime: float,
        candidates: Sequence[Pointing],
        last_unix: float,
    ) -> Pointing | None:
        """A request whose protected start has come, selectable now and
        ranked below ``target``, that ``target`` can wait for (see
        :meth:`_can_wait_for`); None when there is none. A request ranked
        above the target is selected before it by merit anyway."""
        if not self._due_requests:
            return None
        merit = getattr(target, "merit", None)
        if not isinstance(merit, (int, float)) or isinstance(merit, bool):
            return None
        value = float(merit) * (1.0 + self._bonus(target))
        obsid = int(target.obsid)
        for request in self._due_requests:
            if int(request.obsid) == obsid or request not in candidates:
                continue
            if float(request.merit) * (1.0 + self._bonus(request)) > value:
                continue
            if not self._can_fit_min_snapshot_with_zero_slew(
                target=request, utime=utime, last_unix=last_unix
            ):
                continue
            if self._can_wait_for(
                target, utime, self._opening_allowance, utime, request
            ):
                return request
        return None

    def request_cut(
        self,
        target: Pointing,
        openings: list[tuple[float, float, int]],
        end: float,
        *,
        yield_to_lower: bool = True,
    ) -> tuple[float, int] | None:
        """When, before ``end``, a request must start that ``target`` gives
        way to, and that request's obsid; None when none must. A request
        ranked above the target always cuts it; one ranked below cuts it
        where the target still meets its own deadline after the request
        (see :meth:`_can_wait_for`), so two requests that both fit are
        taken in order of their deadlines, unless ``yield_to_lower`` is
        False: a visit under way is not cut for a request ranked below it,
        since a visit cut short is void."""
        merit = getattr(target, "merit", None)
        # A test double's target has no number for a merit.
        if not openings or not isinstance(merit, (int, float)):
            return None
        value = float(merit) * (1.0 + self._bonus(target))
        obsid = int(target.obsid)
        for opening, other_value, other in openings:
            if opening >= end:
                return None
            if other == obsid:
                continue
            if other_value > value:
                return opening, other
            if not yield_to_lower:
                continue
            request = self._requests_by_obsid.get(other)
            utime = (
                self._opening_utime if self._opening_utime is not None else self.utime
            )
            if request is not None and self._can_wait_for(
                target, utime, self._opening_allowance, opening, request
            ):
                return opening, other
        return None

    def get(
        self,
        ra: float,
        dec: float,
        utime: float,
        collection_deadline: Callable[[Pointing, float], float | None] | None = None,
        slew_estimator: Callable[[Pointing], TargetSlewEstimate] | None = None,
        roll: float | None = None,
        recorder_room_gb: float | Mapping[str, float] | None = None,
    ) -> Pointing | None:
        """Get the next best target to observe from the queue.

        Given current position (ra, dec), roll, and time, returns the next
        highest-merit target that is visible for the minimum exposure time.

        Args:
            ra: Current right ascension in degrees.
            dec: Current declination in degrees.
            utime: Current time in Unix seconds.
            collection_deadline: Optional callback returning the latest time
                science may be collected for a candidate target after its slew.
            slew_estimator: Optional callback returning attitude-aware slew
                cost for a candidate target.
            roll: Current roll in degrees. Required when body-axis slew limits
                are configured and no attitude-aware slew estimator is supplied.
            recorder_room_gb: Gb the recorder can take before its next
                contact, under its planning limit, beyond the housekeeping
                it generates at the nominal rate until then. A candidate
                collects no more than the room holds of its science, at its
                own rates, and of the housekeeping its visit generates beyond
                that nominal rate; one that cannot collect its minimum
                snapshot within it is passed over, as the schedulers pass
                over what the recorder cannot hold. A shortened snapshot's
                whole seconds are set as the target's ``collection_limit``
                for the dispatcher to keep to. None checks nothing.

        A candidate's snapshot ends when a request ranked above it must
        start, if that is sooner, so a long observation does not make a
        request miss its deadline: the latest start that meets the deadline,
        less a slew and the setup, or the opening of a request that asks for
        it (see :meth:`_protected_start`). A candidate whose minimum snapshot
        does not fit before then is passed over, for a shorter one or for
        nothing.

        Returns:
            Next target to observe, or None if no suitable target found.
        """
        assert self.ephem is not None, (
            "Ephemeris must be set in TargetQueue before get()"
        )
        self.utime = utime
        self.meritsort()
        merit_model = self.merit_model

        # Select targets from queue
        targets = [
            t
            for t in self.targets
            if t.merit > 0
            and self._visible_now(t)
            and not t.done
            and self._open_at(t, utime)
        ]
        held = self.consecutive_holds(utime)
        if held:
            kept = [t for t in targets if int(t.obsid) not in held]
            if len(kept) < len(targets) and self.log is not None:
                self.log.log_event(
                    utime=utime,
                    event_type="QUEUE",
                    description=(
                        f"{len(targets) - len(kept)} targets held back: "
                        + "; ".join(
                            sorted(
                                {
                                    held[int(t.obsid)]
                                    for t in targets
                                    if int(t.obsid) in held
                                }
                            )
                        )
                    ),
                    obsid=None,
                    acs_mode=None,
                )
            targets = kept
        # Candidates are scored, rather than the first in merit order taken,
        # when anything beyond base merit tells them apart. An allocation
        # does: its bonus is for the collection a candidate would make now,
        # which the merit order, from a full snapshot, cannot tell.
        score_candidates = (
            self.slew_distance_weight != 0.0
            or self.slew_time_weight != 0.0
            or self.collection_time_weight != 0.0
            or self.data_volume_weight != 0.0
            or self.radiator_sun_exposure_weight != 0.0
            or self.radiator_earth_exposure_weight != 0.0
            or merit_model.is_dynamic
            or self.merit_model.group_contiguity_weight > 0.0
            or (self.prefer is not None and self.allocation_bonus > 0.0)
        )
        overfill = 0
        """Candidates passed over because the recorder cannot hold their data."""
        openings = self.request_openings(utime)
        blocked: list[tuple[float, int]] = []
        """The openings that candidates were passed over for."""
        waiting: list[tuple[int, int]] = []
        """Candidates passed over for a request due now, with the request."""
        cuts: dict[int, tuple[float, int]] = {}
        """The opening each shortened candidate ends at, by obsid."""
        delivered_shares = (
            merit_model.delivered_shares(self.targets)
            if merit_model.completion_deficit_weight > 0.0
            else None
        )

        msg = (
            f"{unixtime2date(self.utime)} Searching {len(targets)} targets in queue..."
        )
        if self.log is not None:
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=msg,
                obsid=None,
                acs_mode=None,
            )
        else:
            print(msg)
        best_target = None
        best_breakdown: MeritBreakdown | None = None
        best_score = -np.inf
        last_unix = self.ephem.timestamp[-1].timestamp()
        prune_by_score_bound = (
            score_candidates and self._score_upper_bound_pruning_is_safe()
        )

        # Check each candidate target
        for target in targets:
            # Skip targets with remaining exposure less than minimum snapshot
            if target.exptime is not None and target.exptime < snapshot_min_seconds(
                target
            ):
                continue
            windows = getattr(target, "visit_windows", None)
            if isinstance(windows, list) and windows:
                # The visit this selection would be, evaluated at the
                # visit's own pointing and roll where its window gives one.
                target.visit = target.next_visit(utime)
                target = target.visit_pointing(target.visit)

            # Reject score-bound losers before the deadline callback can compute
            # their roll and ground-pass ingress geometry.
            if prune_by_score_bound:
                upper_bound = self._candidate_score_upper_bound(
                    target=target,
                    utime=utime,
                    last_unix=last_unix,
                )
                if upper_bound <= best_score:
                    continue

            if not self._can_fit_min_snapshot_with_zero_slew(
                target=target,
                utime=utime,
                last_unix=last_unix,
                collection_deadline=collection_deadline if score_candidates else None,
            ):
                continue

            self._estimate_slew(
                target,
                ra,
                dec,
                roll,
                # The recorder's room depends on the slew the target will
                # fly: the attitude-aware estimate, where one is given.
                slew_estimator
                if score_candidates
                or target.uses_mounted_attitude() is True
                or recorder_room_gb is not None
                else None,
            )

            # A target must start collecting by its deadline.
            _, deadline = self._bounds(target, utime)
            if (
                deadline is not None
                and utime + float(target.slewtime) + self._timing(target).setup_seconds
                > deadline
            ):
                continue

            # Calculate observation window
            timing = self._timing(target)
            endtime = (
                utime
                + target.slewtime
                + snapshot_min_seconds(target)
                + timing.total_seconds
                + self._visit_overhead(target)
            )

            # If the end time exceeds ephemeris, clamp it
            if endtime > last_unix:
                endtime = last_unix

            # Check if target is visible for full observation
            visibility_window = target.visible(utime, endtime)
            if visibility_window and self._repoints_forbidden(target):
                # Not during a repoint, and the minimum snapshot before the
                # next one; the window then ends where the repoint begins.
                assert self.coverage is not None
                collection_start = utime + target.slewtime + timing.setup_seconds
                cut = self.coverage.next_repoint_cut(collection_start)
                if cut is not None and (
                    cut[0] <= collection_start
                    or cut[0] < collection_start + snapshot_min_seconds(target)
                ):
                    continue
                if cut is not None:
                    visibility_window = [
                        float(visibility_window[0]),
                        min(
                            float(visibility_window[1]),
                            cut[0] + timing.post_collection_seconds,
                        ),
                    ]
            due = (
                self._due_request_to_wait_for(target, utime, targets, last_unix)
                if visibility_window
                else None
            )
            if due is not None:
                # The request's start has come and this candidate can wait
                # for it: passed over, for the request.
                waiting.append((int(target.obsid), int(due.obsid)))
                continue
            cut = (
                self.request_cut(target, openings, float(visibility_window[1]))
                if visibility_window and openings
                else None
            )
            if visibility_window and cut is not None:
                # The snapshot ends where a request ranked above this
                # candidate opens.
                visibility_window = [float(visibility_window[0]), cut[0]]
                cuts[int(target.obsid)] = cut
            if visibility_window:
                target.begin = int(utime)
                windows = getattr(target, "visit_windows", None)
                if isinstance(windows, list) and windows:
                    # The visit this selection would be.
                    target.visit = target.next_visit(utime)
                collection = self._candidate_collection_seconds(
                    target, visibility_window, utime
                )
                if collection < snapshot_min_seconds(target):
                    if cut is not None:
                        blocked.append(cut)
                    continue
                target.collection_limit = None
                if recorder_room_gb is not None:
                    # Collect no more than the recorder can hold from its
                    # fill now; a snapshot shorter than the minimum waits.
                    within = self.collection_within(target, recorder_room_gb)
                    if within < collection:
                        # Whole seconds, as the visit is executed: the data
                        # of the fraction dropped keeps the limit below.
                        collection = float(math.floor(within))
                        if collection < snapshot_min_seconds(target):
                            overfill += 1
                            continue
                        # The dispatcher applies the slew it flies and its
                        # own deadlines, but keeps to this.
                        target.collection_limit = collection
                target.end = min(
                    float(visibility_window[1]),
                    utime
                    + target.slewtime
                    + collection
                    + timing.total_seconds
                    + self._visit_overhead(target),
                )
                target.set_collection_window(timing)
                terms = merit_model.value_terms(
                    target,
                    utime,
                    visibility_window=visibility_window,
                    delivered_shares=delivered_shares,
                )
                value = self._with_allocation(terms, target, collection)
                # If nothing beyond merit order matters, return the first
                # visible target in merit order (fast path)
                if not score_candidates:
                    self._log_blocked(utime, blocked, waiting)
                    self._select(target, value, cut)
                    return target
                # Otherwise, score all visible targets and pick best
                slewdist = getattr(target, "slewdist", 0.0)
                slew_minutes = float(target.slewtime) / 60.0
                slew_end = utime + float(target.slewtime)
                deadline = (
                    collection_deadline(target, slew_end)
                    if collection_deadline is not None
                    else None
                )
                collection_seconds = min(
                    collection,
                    self._candidate_collection_seconds(
                        target=target,
                        visibility_window=visibility_window,
                        utime=utime,
                        deadline=deadline,
                    ),
                )
                if collection_deadline is not None and collection_seconds < float(
                    snapshot_min_seconds(target)
                ):
                    continue
                if collection_seconds != collection:
                    value = self._with_allocation(terms, target, collection_seconds)
                collection_minutes = collection_seconds / 60.0
                data_gb = (
                    self._snapshot_science_gb(target, collection_seconds)
                    if self.data_volume_weight != 0.0
                    else 0.0
                )

                radiator = 0.0
                if (
                    self.radiator_sun_exposure_weight > 0.0
                    or self.radiator_earth_exposure_weight > 0.0
                ):
                    assert self.config is not None
                    radiators = self.config.spacecraft_bus.radiators
                    if radiators.num_radiators() > 0 and self.ephem is not None:
                        target_is_pointing = issubclass(type(target), Pointing)
                        spacecraft_attitude = (
                            target.spacecraft_attitude
                            if target_is_pointing
                            and target.spacecraft_attitude is not None
                            else (target.ra, target.dec, getattr(target, "roll", 0.0))
                        )
                        metrics = radiators.exposure_metrics(
                            ra_deg=spacecraft_attitude[0],
                            dec_deg=spacecraft_attitude[1],
                            utime=utime,
                            ephem=self.ephem,
                            roll_deg=spacecraft_attitude[2],
                        )
                        sun_exposure = cast(float, metrics.get("sun_exposure", 0.0))
                        earth_exposure = cast(float, metrics.get("earth_exposure", 0.0))
                        radiator = -(
                            self.radiator_sun_exposure_weight * sun_exposure
                            + self.radiator_earth_exposure_weight * earth_exposure
                        )

                breakdown = value.model_copy(
                    update={
                        "slew_distance": -(self.slew_distance_weight * slewdist),
                        "slew_time": -(self.slew_time_weight * slew_minutes),
                        "collection": self.collection_time_weight * collection_minutes,
                        "radiator": radiator,
                        "data": -(self.data_volume_weight * data_gb),
                        "group": self.merit_model.contiguity_bonus(
                            target, self._previous_obsid
                        ),
                    }
                )
                if breakdown.score > best_score:
                    best_score = breakdown.score
                    best_target = target
                    best_breakdown = breakdown

        if overfill and self.log is not None:
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=(
                    f"{overfill} targets passed over: the recorder can take "
                    f"{recorder_room_gb} Gb of science (by store when configured)"
                ),
                obsid=None,
                acs_mode=None,
            )
        self._log_blocked(utime, blocked, waiting)
        if best_target is not None:
            assert best_breakdown is not None
            self._select(best_target, best_breakdown, cuts.get(int(best_target.obsid)))
            self._previous_obsid = int(best_target.obsid)
        return best_target

    def _log_blocked(
        self,
        utime: float,
        blocked: list[tuple[float, int]],
        waiting: list[tuple[int, int]] | None = None,
    ) -> None:
        """Log the candidates passed over because their minimum snapshot
        does not fit before a request must start, and those passed over
        for a request due now that they can wait for."""
        if self.log is None:
            return
        if blocked:
            opening, request = min(blocked)
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=(
                    f"{len(blocked)} targets passed over: their minimum snapshot "
                    f"does not fit before request {request} must start at "
                    f"{unixtime2date(opening)}"
                ),
                obsid=None,
                acs_mode=None,
            )
        if waiting:
            requests = sorted({request for _, request in waiting})
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=(
                    f"{len(waiting)} targets passed over: they can wait for "
                    f"request {', '.join(str(r) for r in requests)}, due now"
                ),
                obsid=None,
                acs_mode=None,
            )

    def collection_within(
        self, target: Pointing, room_gb: float | Mapping[str, float]
    ) -> float:
        if isinstance(room_gb, Mapping):
            assert self.config is not None
            views = self.config.recorder_views()
            return min(
                (
                    self._collection_within_store(target, room, views[name])
                    for name, room in room_gb.items()
                ),
                default=float("inf"),
            )
        return self._collection_within_store(target, room_gb)

    def _collection_within_store(
        self,
        target: Pointing,
        room_gb: float,
        config: MissionConfig | RecorderView | None = None,
    ) -> float:
        """Seconds of collection whose data fits in ``room_gb``: without
        limit when the visit generates nothing per second, and negative when
        not even its fixed data fits.

        The data is the snapshot's science, at the target's own rates, and
        the housekeeping the visit generates beyond the waiting rate the
        room is already net of (see
        :meth:`MissionConfig.housekeeping_while_waiting`): at the
        ``SLEWING`` rate for the slew, for ``target.slewtime``, and at the
        ``SCIENCE`` rate from setup through cleanup. The simulation
        generates housekeeping for each whole step at the rate of the mode
        the step starts in, so the slew counts in whole steps, and the
        science mode for up to a step more than it lasts. A mode that
        generates less than the waiting rate is not credited with the
        saving: the spans are upper bounds, so a saving over them is not
        one execution is certain to deliver. Admission asks again with the
        slew it flies.
        """
        config = self.config if config is None else config
        assert config is not None
        step = self._step_size()
        timing = self._timing(target)
        modes = instrument_modes_of(target)
        base = config.science_generated(0.0, target.science_data, modes)
        fixed = (
            base
            + extra_data_gb(target, config)
            + self._housekeeping_excess_gb(
                ACSMode.SLEWING, whole_steps(float(target.slewtime), step), config
            )
            + self._housekeeping_excess_gb(
                ACSMode.SCIENCE, timing.total_seconds + (step or 0.0), config
            )
        )
        per_second = (
            config.science_generated(1.0, target.science_data, modes)
            - base
            + self._housekeeping_excess_gb(ACSMode.SCIENCE, 1.0, config)
        )
        if per_second <= 0.0:
            # The room keeps the limit below already: no tolerance here,
            # which would give a fixed amount the limit exactly.
            return float("inf") if fixed <= room_gb else -1.0
        return (room_gb - fixed) / per_second

    def _housekeeping_excess_gb(
        self,
        mode: ACSMode,
        seconds: float,
        config: MissionConfig | RecorderView | None = None,
    ) -> float:
        """Gb of housekeeping ``seconds`` in ``mode`` generates beyond the
        waiting rate the room is net of; zero where the mode's rate is
        below it, as the saving is not counted on."""
        config = self.config if config is None else config
        assert config is not None
        if seconds <= 0.0:
            return 0.0
        return max(
            0.0,
            float(config.housekeeping_generated(seconds, mode=mode))
            - housekeeping_while_waiting(config, seconds),
        )

    def _step_size(self) -> float | None:
        """The simulation step in seconds, where the ephemeris has one."""
        step = getattr(self.ephem, "step_size", None)
        return float(step) if isinstance(step, (int, float)) and step > 0 else None

    def _snapshot_science_gb(
        self, target: Pointing, collection_seconds: float
    ) -> float:
        """Gb of science a snapshot of ``target`` collecting for
        ``collection_seconds`` puts on the recorder, at the target's own
        rates: its rate for the seconds plus its fixed amount per observation."""
        assert self.config is not None
        return float(
            self.config.science_generated(
                collection_seconds, target.science_data, instrument_modes_of(target)
            )
        ) + extra_data_gb(target)

    def _select(
        self,
        target: Pointing,
        breakdown: MeritBreakdown,
        cut: tuple[float, int] | None = None,
    ) -> None:
        """Freeze the selected target's value and log its terms, and the
        request its snapshot ends for, if any."""
        target.merit_breakdown = breakdown
        if self.log is None:
            return
        self.log.log_event(
            utime=self.utime,
            event_type="QUEUE",
            description=f"Selected {target.obsid}: {breakdown.describe()}",
            obsid=target.obsid,
            acs_mode=None,
        )
        if cut is not None:
            self.log.log_event(
                utime=self.utime,
                event_type="QUEUE",
                description=(
                    f"Snapshot of {target.obsid} ends at "
                    f"{unixtime2date(cut[0])}, when request {cut[1]} must start"
                ),
                obsid=target.obsid,
                acs_mode=None,
            )

    def reset(self) -> None:
        """Reset queue by resetting target status.

        Resets done flags on remaining targets for reuse in subsequent
        scheduling cycles.
        """
        for target in self.targets:
            target.reset()


Queue = TargetQueue
