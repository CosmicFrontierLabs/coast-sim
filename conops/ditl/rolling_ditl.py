"""Simulate a spacecraft that follows a plan rebuilt on a rolling horizon."""

import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from enum import Enum
from functools import partial

import numpy as np
import rust_ephem
from pydantic import BaseModel, ConfigDict

from ..common import ACSMode, ObsType
from ..config import MissionConfig, ObservationTiming
from ..config.data_storage import DataStorage, RecorderView
from ..config.solar_panel import SolarArrayDriveState
from ..schedulers.allocator import Allocation, LongRangeAllocator
from ..schedulers.battery import Addition, BatteryLedger
from ..schedulers.context import (
    Attitude,
    SchedulingContext,
    contact_tracking,
    science_rest,
    science_tracking,
    tracking_rest,
)
from ..schedulers.local_search_scheduler import LocalSearchScheduler
from ..schedulers.priority_scheduler import PriorityScheduler, StartState
from ..schedulers.recorder import (
    RecorderAmount,
    RecorderLedger,
    activity_data_time,
    combine_amounts,
)
from ..simulation.attitude import AttitudeState, AttitudeTrajectory
from ..simulation.passes import Pass
from ..simulation.slew import Slew
from ..targets import Plan, PlanEntry, Pointing, ScheduledActivity, assign_obsids
from ..targets.merit import MeritModel
from ..targets.plan_entry import ParallelActivity
from ..targets.too import PLAIN_SNAPSHOT_MIN_S, UNBOUNDED_SNAPSHOT_S, TOORequest
from .ditl import DITL
from .ditl_log import DITLLog
from .plan_validator import PLAN_SCIENCE_OBSTYPES, entry_obstype


class ReplanReason(str, Enum):
    """Why a plan was rebuilt."""

    INITIAL = "initial"
    SCHEDULED = "scheduled"
    RAPID = "rapid"


class ReplanRecord(BaseModel):
    """What one replan changed.

    Attributes:
        utime: When the replan ran.
        reason: Why it ran.
        cutoff: Activities starting before this time were already committed
            and kept.
        kept: Committed entries not yet finished when the replan ran.
        dropped: Planned entries that had not been committed, replaced.
        added: Entries in the new plan.
        unplaced: Targets the new plan could not fit.
        planning_seconds: Wall-clock time spent building the plan.
        trigger_obsid: The urgent ToO that triggered the replan or interrupt.
        interrupted_obsid: The observation cut short for it, if any.
        seed_entries: How many entries of the run's start plan seeded the
            replan's scheduler.
    """

    model_config = ConfigDict(frozen=True)

    utime: float
    reason: ReplanReason
    cutoff: float
    kept: int
    dropped: int
    added: int
    unplaced: int
    planning_seconds: float
    trigger_obsid: int | None = None
    interrupted_obsid: int | None = None
    seed_entries: int = 0
    """How many entries of the run's start plan seeded this replan's scheduler."""


class RollingHorizonDITL(DITL):
    """Follow a plan rebuilt from the spacecraft's actual state as time passes.

    This models a ground-planned mission. A plan for the next ``horizon`` is
    built with ``scheduler`` (by default
    :class:`~conops.schedulers.PriorityScheduler`) at the start and
    every ``replan_interval`` after that. Each replan keeps everything already
    commanded or due to start within ``commit_lead_time`` (the time a new plan
    takes to reach the spacecraft), and plans the rest again from the
    spacecraft's attitude and each target's remaining exposure. The first plan
    is built before the run starts, so it takes effect at once.

    Targets of Opportunity (see :meth:`submit_too`) join the target pool when
    they are submitted and go into the next scheduled plan. A ToO whose
    deadline falls before that plan could start collecting it (after the
    activities it keeps, a worst-case slew and the setup time) triggers a
    rapid replan at once, or an interrupt in a scheduled replan due then.
    The observation running at the commit cutoff is cut there if
    ``allow_interrupts`` is set, the ToO allows it (its ``interrupt`` flag),
    the observation's category is ``interruptible``, the ToO's value,
    evaluated now, beats the value frozen onto that observation, the ToO
    would not begin collecting by its deadline with the observation left
    whole, the new plan can collect the ToO, and the value frozen onto the
    ToO's first snapshot in that plan beats the observation's; a ToO the plan
    collects by its deadline after the observation waits for it, as in
    dispatch. When several ToOs need a rapid replan at once, they are tried
    highest-ranked first, and the first that qualifies and can be placed
    interrupts. A ToO that may not interrupt does not take the cut
    observation's place either: it is planned in after the interrupting ToO.
    A rejected attempt leaves no events in the log. Science
    already collected is kept, and the cut
    observation's cleanup follows it.

    Each replan is recorded in :attr:`replans`, and
    :meth:`too_response_times` reports how long each ToO waited for its first
    collection. :meth:`validate_plan_matches_execution` compares everything
    executed with the plans that were followed.

    The targets' remaining exposure is updated as science is collected, as in
    a :class:`~conops.targets.TargetQueue`.

    Args:
        config: Mission configuration.
        targets: Pool of targets to plan from. Obsids must be unique.
        ephem: Ephemeris; defaults to the one on the config's constraint.
        begin: Simulation start.
        end: Simulation end.
        horizon: How far ahead each plan looks.
        replan_interval: Time between scheduled replans.
        commit_lead_time: Time between building a plan and it taking effect.
            Activities starting before then are kept from the previous plan.
        rapid_replans: Whether a ToO with a close deadline triggers an
            immediate replan.
        allow_interrupts: Whether a rapid replan may cut short the
            observation in progress.
        include_passes: Whether plans reserve spacecraft tracking activities for passes.
        scheduler: Scheduler class that builds each plan:
            :class:`~conops.schedulers.PriorityScheduler` or a subclass such as
            :class:`~conops.schedulers.LocalSearchScheduler` or
            :class:`~conops.schedulers.CpSatScheduler`.
        scheduler_options: Extra keyword arguments for the scheduler, such as
            ``{"time_limit": 5.0}`` for a local-search scheduler or
            ``{"solver_time_limit": 10.0}`` for the CP-SAT scheduler.
        start_plan: A plan each replan starts from, such as the plan a
            dispatch run executed: the local-search and CP-SAT schedulers
            improve on the better of it and their own first plan. Each replan
            is given the entries of it inside the horizon it plans.
        allocator: Long-range allocator over the whole run. If given, each
            replan allocates the remaining exposure again from when the new
            plan starts, and the scheduler plans each request's allocated
            seconds in their bin, worth ``allocation_bonus`` more (see
            :class:`~conops.schedulers.LongRangeAllocator`).
        allocation: A long-range allocation to follow instead, made
            elsewhere, such as a weekly long-range plan. Each replan plans each
            request's allocated seconds in their bin, less what has been
            collected or committed in the bin. Not with ``allocator``.
        allocation_bonus: Fraction of a request's value its allocated time
            gains; how strongly plans follow the allocation.
        calculate_field_of_regard: Whether to compute field-of-regard telemetry.
    """

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        ephem: rust_ephem.Ephemeris | None = None,
        begin: datetime | None = None,
        end: datetime | None = None,
        *,
        horizon: timedelta = timedelta(days=1),
        replan_interval: timedelta = timedelta(hours=12),
        commit_lead_time: timedelta = timedelta(0),
        rapid_replans: bool = True,
        allow_interrupts: bool = True,
        include_passes: bool = True,
        scheduler: type[PriorityScheduler] = PriorityScheduler,
        scheduler_options: Mapping[str, object] | None = None,
        start_plan: Plan | None = None,
        allocator: LongRangeAllocator | None = None,
        allocation: Allocation | None = None,
        allocation_bonus: float = 0.5,
        calculate_field_of_regard: bool = False,
        activities: Sequence[ScheduledActivity] = (),
    ) -> None:
        if horizon <= timedelta(0) or replan_interval <= timedelta(0):
            raise ValueError("horizon and replan_interval must be positive")
        if allocator is not None and allocation is not None:
            raise ValueError("give allocator or allocation, not both")
        if commit_lead_time < timedelta(0):
            raise ValueError("commit_lead_time must not be negative")
        if start_plan is not None and not issubclass(scheduler, LocalSearchScheduler):
            # As a planned run refuses it: a seed silently dropped looks
            # like a seeded run.
            raise ValueError("only the local-search schedulers take a start plan")
        super().__init__(
            config=config,
            ephem=ephem,
            plan=Plan(),
            begin=begin,
            end=end,
            calculate_field_of_regard=calculate_field_of_regard,
        )
        self.targets = list(targets)
        self.activities = assign_obsids(activities)
        """Fixed-time activities every plan reserves."""
        self.horizon = horizon
        self.replan_interval = replan_interval
        self.commit_lead_time = commit_lead_time
        self.rapid_replans = rapid_replans
        self.allow_interrupts = allow_interrupts
        self.include_passes = include_passes
        self.scheduler = scheduler
        self.scheduler_options = dict(scheduler_options or {})
        self._run_passes: list[Pass] | None = None
        """The interval's ground passes, predicted once for every plan in it."""
        self.start_plan = start_plan
        """A plan each replan starts from, such as a dispatch run's: the
        entries of it inside the replan's horizon seed the scheduler."""
        self._last_seed_entries = 0
        self.allocator = allocator
        self.allocation_bonus = allocation_bonus
        self.allocation: Allocation | None = allocation
        """The allocation the plans follow: the one given, or the one made at
        the last replan if there is an allocator."""
        self.merit_model = MeritModel(config)
        self.too_register: list[TOORequest] = []
        self.replans: list[ReplanRecord] = []
        self._too_targets: dict[int, Pointing] = {}
        # When each ToO counts as submitted: no earlier than the run it joined.
        self._too_submitted: dict[int, float] = {}
        self._first_collection: dict[int, float] = {}
        self._pending_interruptions: dict[int, float] = {}
        """Science cutoff of an accepted cut, recorded only once it is flown."""
        self._next_replan: float | None = None
        self.parallel_activities: list[dict[str, object]] = []
        """Each stretch of a scheduled activity taken beside an observation
        (``ScheduledActivity.parallel_lead_seconds``), in time order: the
        activity's name and obsid, the observation's obsid and name, when
        the stretch begins and ends, and whether it completed the activity."""
        self._parallel_done: dict[int, float] = {}
        """Seconds of each parallel activity taken so far, by its obsid."""
        self._parallel_complete: set[int] = set()
        self._parallel_slews: list[float] = []
        """When each slew flown ended."""
        self._parallel_host: PlanEntry | None = None
        self._parallel_taken = False
        """Whether an activity was completed beside an observation since the
        last plan, whose block the next plan leaves out."""
        self._parallel_whole: dict[int, ScheduledActivity] = {}
        for activity in self.activities:
            if not activity.parallel or activity.obsid is None:
                continue
            name = activity.for_instrument
            assert name is not None
            instrument = next(
                (i for i in self.config.payload.instruments if i.name == name), None
            )
            own = (
                instrument.mode(activity.instrument_modes[name])
                if instrument is not None
                else None
            )
            if own is None or not own.internal:
                raise ValueError(
                    f"parallel activity {activity.name!r} needs "
                    f"{activity.instrument_modes[name]!r} to be an internal mode "
                    f"of {name!r} (InstrumentMode.internal)"
                )
            self._parallel_whole[activity.obsid] = activity

    # ── Public API ────────────────────────────────────────────────────────

    def too_response_times(self) -> dict[int, float | None]:
        """Seconds from each ToO's submission to its first science, by obsid.

        None means the ToO collected no science in the simulation.
        """
        responses: dict[int, float | None] = {}
        for too in self.too_register:
            first = self._first_collection.get(too.obsid)
            submitted = self._too_submitted.get(id(too))
            responses[too.obsid] = (
                None if first is None or submitted is None else first - submitted
            )
        return responses

    def calc(self) -> bool:
        """Run the simulation, building and rebuilding the plan as it goes.

        Calling it again for a later interval continues from where the last
        one left off: targets keep their collected science, and ToOs already
        in the target pool are neither added again nor re-run.
        """
        self.plan = Plan(ground_contacts=self._booked_ground_contacts())
        self.replans = []
        self._next_replan = None
        self._pending_interruptions.clear()
        # The passes belong to the interval: a later one predicts its own.
        self._run_passes = None
        return super().calc()

    # ── Execution hooks ──────────────────────────────────────────────────

    def _execute_plan(self, utime: float) -> bool:
        """Replan if one is due, then issue the commands the plan makes due."""
        changed = False
        if not self.acs.in_safe_mode:
            reason, triggers = self._replan_reason(utime)
            if reason is not None:
                had_active = self._active_entry is not None
                self._replan(utime, reason, triggers)
                self.ppt = self.plan.which_ppt(utime)
                # An interrupt may have cut the observation in progress to now.
                self._finish_expired_entry(utime)
                changed = had_active and self._active_entry is None
        changed = super()._execute_plan(utime) or changed
        if self._parallel_whole and not self.acs.in_safe_mode:
            self._take_activities_in_parallel(utime)
        return changed

    def _command_entry(self, entry: PlanEntry, utime: float) -> bool:
        """Leave out the block of an activity already completed beside
        observations, where a plan committed before then still holds it."""
        if (
            entry_obstype(entry) == ObsType.ACTIVITY
            and int(entry.obsid) in self._parallel_complete
        ):
            self.plan.entries = [e for e in self.plan.entries if e is not entry]
            return False
        return super()._command_entry(entry, utime)

    def _activity_block_ahead(self, obsid: int, utime: float) -> bool:
        """Whether the plan holds the whole of the activity's block after
        ``utime``: none of it begun, and some of it planned."""
        blocks = [
            entry
            for entry in self.plan.entries
            if entry_obstype(entry) == ObsType.ACTIVITY and int(entry.obsid) == obsid
        ]
        return bool(blocks) and all(float(entry.begin) > utime for entry in blocks)

    def _settled_for(self, activity: ScheduledActivity, utime: float) -> bool:
        """Whether the spacecraft has been at rest long enough for
        ``activity`` since the last slew that counts for it."""
        if activity.settled_seconds <= 0.0:
            return True
        stopped = self._parallel_slews[-1] if self._parallel_slews else self.ustart
        return utime - stopped >= activity.settled_seconds

    def _take_activities_in_parallel(self, utime: float) -> None:
        """Take a step of the first parallel activity that can be taken beside
        the observation the plan is collecting now
        (``ScheduledActivity.parallel_lead_seconds``).

        An activity is taken while the plan still holds its whole block
        ahead, its instrument is in a non-observing mode in the observation,
        and the spacecraft has been settled for as long as the activity
        asks. The stretch is recorded on the observation's entry and its
        data stored. Once the whole activity is taken its block is left out:
        the next plan, built at once where rapid replans are on, does not
        hold it, and a block already committed is not commanded."""
        host = self._active_entry
        if host is not None and host is not self._parallel_host:
            self._parallel_host = host
            if float(host.slewtime or 0.0) > 0.0:
                self._parallel_slews.append(float(host.begin) + float(host.slewtime))
        if (
            host is None
            or entry_obstype(host) not in PLAN_SCIENCE_OBSTYPES
            or self.acs.acsmode != ACSMode.SCIENCE
            or host.collection_begin is None
            or host.collection_end is None
            or not float(host.collection_begin) <= utime < float(host.collection_end)
        ):
            return
        host_modes = host.instrument_modes_at(utime)
        payload = self.config.payload
        for obsid, activity in self._parallel_whole.items():
            if obsid in self._parallel_complete or activity.parallel_from > utime:
                continue
            name = activity.for_instrument
            assert name is not None
            host_mode = host_modes.get(name)
            if host_mode is not None and payload.observes_in(name, host_mode):
                continue
            if not self._activity_block_ahead(obsid, utime):
                continue
            if not self._settled_for(activity, utime):
                continue
            self._take_parallel_step(activity, host, utime)
            return

    def _take_parallel_step(
        self, activity: ScheduledActivity, host: PlanEntry, utime: float
    ) -> None:
        assert activity.obsid is not None and host.collection_end is not None
        whole = float(activity.duration_seconds)
        before = self._parallel_done.get(activity.obsid, 0.0)
        left = whole - before
        taken = min(float(self.step_size), left, float(host.collection_end) - utime)
        if taken <= 0.0:
            return
        data_gb = float(activity.data_gb) * taken / whole
        if data_gb > 0.0:
            piece = activity.model_copy(update={"data_gb": data_gb})
            self._add_activity_data(
                data_gb,
                piece.plan_entry(
                    self.config,
                    (float(self.acs.ra), float(self.acs.dec), float(self.acs.roll)),
                    begin=utime,
                ),
            )
        end = utime + taken
        stretches = host.parallel_activities
        last = stretches[-1] if stretches else None
        record = self.parallel_activities[-1] if self.parallel_activities else None
        if (
            last is not None
            and record is not None
            and last.obsid == activity.obsid
            and last.end == utime
            and record["host_obsid"] == host.obsid
            and record["end"] == utime
        ):
            stretches[-1] = last.model_copy(
                update={"end": end, "data_gb": last.data_gb + data_gb}
            )
            record["end"] = end
        else:
            stretches.append(
                ParallelActivity(
                    name=activity.name,
                    obsid=activity.obsid,
                    begin=utime,
                    end=end,
                    instrument_modes=activity.parallel_mode,
                    data_gb=data_gb,
                )
            )
            record = {
                "name": activity.name,
                "obsid": activity.obsid,
                "host_obsid": host.obsid,
                "host_name": host.name,
                "begin": utime,
                "end": end,
                "completed": False,
            }
            self.parallel_activities.append(record)
            self.log.log_event(
                utime=utime,
                event_type="ACTIVITY",
                description=(
                    f"Scheduled activity {activity.name} taken beside "
                    f"{host.name} (obsid={host.obsid}), "
                    f"{before:.0f}s of {whole:.0f}s done before"
                ),
                obsid=activity.obsid,
                acs_mode=self.acs.acsmode,
            )
        self._parallel_done[activity.obsid] = before + taken
        if left <= taken:
            record["completed"] = True
            self._parallel_complete.add(activity.obsid)
            self._parallel_taken = True
            self.log.log_event(
                utime=end,
                event_type="ACTIVITY",
                description=(
                    f"Scheduled activity {activity.name} completed beside "
                    "observations: no block is held for it"
                ),
                obsid=activity.obsid,
                acs_mode=self.acs.acsmode,
            )

    def _credit_collection(self, entry: PlanEntry, start: float, stop: float) -> None:
        """Credit collected science to the target that requested it."""
        target = self._target_for(int(entry.obsid))
        if target is None:
            return
        if entry.calibration:
            target.record_calibration(stop, stop - start)
        else:
            target.record_collection(
                stop, stop - start, visit=entry.visit, step=self.step_size
            )
        self._first_collection.setdefault(int(entry.obsid), start)
        for too in self.too_register:
            if too.obsid == entry.obsid:
                too.executed = True

    def _finish_active_entry(self, utime: float) -> None:
        entry = self._active_entry
        assert entry is not None
        interrupted = self._pending_interruptions.pop(id(entry), None)
        super()._finish_active_entry(utime)
        target = self._target_for(int(entry.obsid))
        if interrupted is not None:
            at = min(interrupted, utime)
            if target is not None:
                # The visit this entry flew: a cut before it collected
                # anything leaves the target's earlier visits as they were.
                target.record_interruption(at, visit=entry.visit)
            if entry is not target:
                # Record this entry without a Pointing's parent delegation.
                PlanEntry.record_interruption(entry, at)
        elif target is not None:
            # Ended without an interruption: a later one is not of the visit
            # this entry collected.
            target.end_visit_attempt()

    # ── Replanning ───────────────────────────────────────────────────────

    def _target_for(self, obsid: int) -> Pointing | None:
        for target in self.targets:
            if int(target.obsid) == obsid:
                return target
        return None

    def _activate_toos(self, utime: float) -> list[TOORequest]:
        """Add newly submitted ToOs to the target pool and return them."""
        activated = []
        for too in self.too_register:
            if id(too) in self._too_targets or too.submit_time > utime:
                continue
            target = too.target_for(self.config)
            assert isinstance(target, Pointing)
            if target.ss_max >= UNBOUNDED_SNAPSHOT_S and target.exptime is not None:
                # A plain ToO is planned as one snapshot of its exposure.
                target.ss_min = min(PLAIN_SNAPSHOT_MIN_S, int(target.exptime))
                target.ss_max = int(target.exptime)
            self._too_targets[id(too)] = target
            self._too_submitted[id(too)] = max(too.submit_time, self.ustart)
            self.targets.append(target)
            activated.append(too)
            self.log.log_event(
                utime=utime,
                event_type="TOO",
                description=f"ToO {too.name} (obsid={too.obsid}) joined the target pool",
                obsid=too.obsid,
            )
        return activated

    def _replan_reason(
        self, utime: float
    ) -> tuple[ReplanReason | None, list[TOORequest]]:
        """Return why a replan is due at ``utime``, and the urgent ToOs behind
        it, highest-ranked first."""
        activated = self._activate_toos(utime)
        if self._next_replan is None:
            return ReplanReason.INITIAL, []
        scheduled = utime >= self._next_replan
        triggers: list[TOORequest] = []
        if self.rapid_replans and activated:
            # The next plan could start collecting no sooner than the
            # activities it keeps allow, plus a slew and setup.
            next_effect = (
                self._plan_start(utime if scheduled else self._next_replan)
                + Slew.duration_upper_bound(self.config.spacecraft_bus.attitude_control)
                + ObservationTiming.bound(
                    self.config.observation_timings()
                ).setup_seconds
                + self.step_size
            )
            urgent = [
                too
                for too in activated
                if too.deadline is not None and too.deadline < next_effect
            ]
            if urgent:
                # One replan serves them all. They are tried in rank order to
                # interrupt the observation in progress.
                shares = self.merit_model.delivered_shares(self.targets)
                triggers = sorted(
                    urgent,
                    key=lambda too: (
                        self.merit_model.value_terms(
                            self._too_targets[id(too)],
                            utime,
                            delivered_shares=shares,
                        ).value
                    ),
                    reverse=True,
                )
        # A block no longer needed frees its time for science.
        taken, self._parallel_taken = self._parallel_taken, False
        if scheduled:
            return ReplanReason.SCHEDULED, triggers
        if triggers or (taken and self.rapid_replans):
            return ReplanReason.RAPID, triggers
        return None, []

    def _plan_start(self, plan_time: float) -> float:
        """Return when a plan built at ``plan_time`` could take over."""
        cutoff = self._cutoff(plan_time)
        committed, _ = self._committed_at(cutoff)
        start_state = self._start_state(committed, plan_time, cutoff)
        return start_state.time if start_state is not None else cutoff

    def _ceil_step(self, utime: float) -> float:
        """Return the first simulation step at or after ``utime``."""
        steps = np.ceil((utime - self.ustart) / self.step_size - 1e-9)
        return self.ustart + float(steps) * self.step_size

    def _cutoff(self, utime: float) -> float:
        """Return the first step a new plan can change."""
        return self._ceil_step(utime + self.commit_lead_time.total_seconds())

    def _committed_at(self, cutoff: float) -> tuple[list[PlanEntry], list[PlanEntry]]:
        """The plan's entries a new plan keeps, and those it may drop.

        An entry beginning before ``cutoff`` is kept. So are the remaining
        steps of a sequence visit one of them belongs to: a visit is taken
        whole, with nothing inserted inside it, so a replan does not cut it
        after its current step and leave a visit no later plan redoes. The
        steps of a visit are consecutive entries of its target that follow
        the sequence's steps in order; the visit is over once its last step
        has begun, so a closing step named like the first does not start a
        new visit.
        """
        entries = sorted(self.plan.entries, key=lambda e: float(e.begin))
        committed: list[PlanEntry] = []
        dropped: list[PlanEntry] = []
        visit: tuple[int, int] | None = None
        """The target of the visit under way and the index of its next step."""
        for entry in entries:
            step = entry.step
            begin = entry.visit_begin if entry.visit_begin is not None else entry.begin
            if float(begin) < cutoff:
                committed.append(entry)
                visit = self._visit_step(entry, visit) if step is not None else None
                continue
            if visit is not None and step is not None and int(entry.obsid) == visit[0]:
                following = self._visit_step(entry, visit, continuing=True)
                if following is not None:
                    # The rest of the visit under way at the cutoff.
                    committed.append(entry)
                    visit = following
                    continue
            visit = None
            dropped.append(entry)
        return committed, dropped

    def _visit_step(
        self,
        entry: PlanEntry,
        visit: tuple[int, int] | None,
        *,
        continuing: bool = False,
    ) -> tuple[int, int] | None:
        """Where a step entry leaves the visit it belongs to: its target and
        the index of the step after it in the sequence. The entry continues
        ``visit`` where it is the same target's and its step comes at or
        after the next expected one in the sequence's order; otherwise it
        begins a new visit at its step, or, with ``continuing``, none."""
        obsid = int(entry.obsid)
        names = self._step_names(obsid)
        if names is None:
            return None
        expected = visit[1] if visit is not None and visit[0] == obsid else None
        if expected is not None:
            position = next(
                (k for k in range(expected, len(names)) if names[k] == entry.step),
                None,
            )
            if position is not None:
                return obsid, position + 1
        if continuing:
            return None
        position = next((k for k, name in enumerate(names) if name == entry.step), 0)
        return obsid, position + 1

    def _step_names(self, obsid: int) -> list[str] | None:
        """The step names of the sequence of target ``obsid``, in order, or
        None for a target without a sequence."""
        for target in self.targets:
            if int(target.obsid) == obsid:
                sequence = target.sequence
                return (
                    [s.name for s in sequence.steps] if sequence is not None else None
                )
        return None

    def _replan(
        self, utime: float, reason: ReplanReason, triggers: Sequence[TOORequest]
    ) -> None:
        """Keep committed activities and plan the rest of the horizon again."""
        # The first plan is built before the run, so nothing waits for it.
        cutoff = (
            self._ceil_step(utime)
            if reason is ReplanReason.INITIAL
            else self._cutoff(utime)
        )
        trigger = triggers[0] if triggers else None
        interrupted = None
        planned = None

        began = time.perf_counter()
        # The plan with the observation under way left whole, built before any cut.
        whole_log = DITLLog()
        whole = (
            self._plan_after(utime, cutoff, whole_log)
            if triggers and self.allow_interrupts
            else None
        )
        whole_seed_entries = self._last_seed_entries
        for too in triggers:
            # Each attempt logs privately, so a rejected one leaves no trace
            # in the live log or its store.
            attempt = DITLLog()
            cut = self._interrupt_for(too, utime, cutoff, attempt)
            if cut is None:
                continue
            entry, original = cut
            waited = whole and self._placed(whole[2], too.obsid)
            if waited is not None and self._collects_by_deadline(waited, too):
                entry.end, entry.collection_begin, entry.collection_end = original
                self.log.log_event(
                    utime=utime,
                    event_type="TOO",
                    description=(
                        f"ToO {too.name} (obsid={too.obsid}) waits for observation "
                        f"{entry.obsid} under way at the commit cutoff: it is "
                        "collected by its deadline after it"
                    ),
                    obsid=too.obsid,
                )
                break
            planned = self._plan_interrupt(too, utime, cutoff, attempt, cut_entry=entry)
            if planned is not None:
                replacement = self._placed(planned[2], too.obsid)
                assert replacement is not None
                # The planned snapshot carries its actual allocation bonus,
                # after the horizon's proration and collected/committed
                # seconds have been accounted for by _plan_after().
                if float(replacement.merit) <= float(entry.merit):
                    planned = None
            if planned is not None:
                trigger, interrupted = too, int(entry.obsid)
                self._pending_interruptions[id(entry)] = float(
                    entry.collection_end
                    if entry.collection_end is not None
                    else entry.end
                )
                self.log.add_events(attempt.events)
                break
            # This ToO cannot be placed at a higher value after all, so the
            # observation stays whole unless a lower-ranked one can replace it.
            entry.end, entry.collection_begin, entry.collection_end = original
        if planned is None:
            if whole is not None:
                planned = whole
                self._last_seed_entries = whole_seed_entries
                self.log.add_events(whole_log.events)
            else:
                planned = self._plan_after(utime, cutoff, self.log)
        committed, dropped, new_entries, unplaced = planned
        planning_seconds = time.perf_counter() - began

        self._splice(committed, dropped, new_entries)
        record = ReplanRecord(
            utime=utime,
            reason=reason,
            cutoff=cutoff,
            kept=sum(1 for e in committed if float(e.end) > utime),
            dropped=len(dropped),
            added=len(new_entries),
            unplaced=unplaced,
            planning_seconds=planning_seconds,
            trigger_obsid=trigger.obsid if trigger is not None else None,
            interrupted_obsid=interrupted,
            seed_entries=self._last_seed_entries,
        )
        self.replans.append(record)
        self.log.log_event(
            utime=utime,
            event_type="SCHEDULER",
            description=(
                f"{reason.value.capitalize()} replan: kept {record.kept}, "
                f"dropped {record.dropped}, added {record.added} entries "
                f"in {planning_seconds:.2f}s"
            ),
            obsid=record.trigger_obsid,
        )
        if reason is not ReplanReason.RAPID:
            self._next_replan = utime + self.replan_interval.total_seconds()

    def _plan_interrupt(
        self,
        too: TOORequest,
        utime: float,
        cutoff: float,
        log: DITLLog,
        *,
        cut_entry: PlanEntry | None = None,
    ) -> tuple[list[PlanEntry], list[PlanEntry], list[PlanEntry], int] | None:
        """Plan the horizon after an interrupt for ``too``, or None if the
        plan cannot collect it.

        ToOs submitted with ``interrupt=False`` wait for the observation in
        progress, so they may not take its place either: a higher-ranked one
        would push the interrupting ToO past its deadline and undo the cut.
        They are held back while the interrupting ToO is placed, then the
        plan up to and including its entry is pinned and the rest of the
        horizon planned again with them; one whose deadline falls before the
        entry ends waits for the next plan.
        """
        waiting = [
            self._too_targets[id(request)]
            for request in self.too_register
            if not request.interrupt
            and id(request) in self._too_targets
            and not self._too_targets[id(request)].done
        ]
        first = DITLLog()
        planned = self._plan_after(
            utime, cutoff, first, held=waiting, cut_entry=cut_entry
        )
        placed = self._placed(planned[2], too.obsid)
        if placed is None:
            return None
        if not waiting:
            log.add_events(first.events)
            return planned
        follow = float(placed.end)
        held = [t for t in waiting if t.deadline is not None and t.deadline < follow]
        pinned = planned[2][: planned[2].index(placed) + 1]
        again = DITLLog()
        replanned = self._plan_after(
            utime, cutoff, again, held=held, pinned=pinned, cut_entry=cut_entry
        )
        log.add_events(again.events)
        return replanned

    @staticmethod
    def _collects_by_deadline(entry: PlanEntry, too: TOORequest) -> bool:
        """Whether a ToO's planned entry begins collecting by its deadline."""
        if too.deadline is None:
            return True
        begins = (
            float(entry.collection_begin)
            if entry.collection_begin is not None
            else float(entry.begin) + float(entry.slewtime)
        )
        return begins <= too.deadline

    @staticmethod
    def _placed(entries: Sequence[PlanEntry], obsid: int) -> PlanEntry | None:
        """The first science entry for ``obsid`` among ``entries``, if any."""
        return next(
            (
                e
                for e in entries
                if int(e.obsid) == obsid and entry_obstype(e) in PLAN_SCIENCE_OBSTYPES
            ),
            None,
        )

    def _plan_after(
        self,
        utime: float,
        cutoff: float,
        log: DITLLog,
        *,
        held: Sequence[Pointing] = (),
        pinned: Sequence[PlanEntry] = (),
        cut_entry: PlanEntry | None = None,
    ) -> tuple[list[PlanEntry], list[PlanEntry], list[PlanEntry], int]:
        """Plan the horizon after the committed activities.

        ``held`` targets are not placed by this plan, though their science,
        collected and committed, still counts towards their programs' shares:
        one of them may be the observation being interrupted. ``pinned``
        entries, planned earlier for this replan, lead the new entries as
        they are: the plan takes over where the last of them leaves the
        spacecraft, and their science counts as collected. Returns the
        committed and dropped entries, the new entries and how many targets
        could not be placed.
        """
        committed, dropped = self._committed_at(cutoff)
        leading = [*committed, *pinned]
        targets = self._planning_targets(leading, cut_entry=cut_entry)
        start_state = self._start_state(leading, utime, cutoff)
        start = start_state.time if start_state is not None else cutoff
        horizon_end = min(utime + self.horizon.total_seconds(), self.uend)
        if horizon_end <= start:
            # Committed entries fill this horizon; keep them without scheduling more.
            return committed, dropped, list(pinned), 0
        start_deficit_wh, start_drive_state = self._battery_start(utime, start, leading)
        if self.include_passes and self._run_passes is None:
            # Predicted once, as every plan would predict them for itself:
            # the same seed, start and length give the same passes. Every
            # contact the plans hold comes from them, so they are also the
            # passes to command, and DITL need not predict them again.
            self._run_passes = list(
                self.coverage.pass_times.passes
                if self.coverage is not None
                else SchedulingContext(
                    self.config, self.begin, self.end
                ).predict_passes()
            )
            self._predicted_passes = list(self._run_passes)
        reserved = self._reserved_seconds(leading, utime)
        options = dict(self.scheduler_options)
        used = None
        if self.allocator is not None:
            if self.allocator.passes is None and self._run_passes is not None:
                # The allocator's data budget predicts the run's passes for
                # itself otherwise; they are the ones just predicted.
                self.allocator.passes = list(self._run_passes)
            if self.coverage is not None:
                # The run's coverage, so the allocator does not build its own.
                self.allocator.ctx.coverage = self.coverage
            # Allocated from the exposure that remains, so nothing is used.
            self.allocation = self.allocator.allocate(
                targets,
                start,
                reserved,
                unplanned={int(t.obsid) for t in self._too_targets.values()},
                start_volume_gb=self._recorder_volume_at(utime, start, committed),
            )
        elif self.allocation is not None:
            used = self._used_by_bin(self.allocation, leading)
        if self.allocation is not None:
            options["allocated"] = self.allocation.allocated(
                [int(t.obsid) for t in targets if not t.done],
                start,
                horizon_end,
                used,
            )
            options["allocation_bonus"] = self.allocation_bonus
        # The first committed fragment fixes when an activity actually started.
        activity_starts: dict[int, float] = {}
        for entry in leading:
            if entry_obstype(entry) == ObsType.ACTIVITY:
                obsid = int(entry.obsid)
                began = float(
                    entry.activity_hold_begin
                    if entry.activity_hold_begin is not None
                    else entry.begin
                )
                activity_starts[obsid] = min(activity_starts.get(obsid, began), began)
        activity_holds: dict[int, tuple[float, float]] = {}
        activities = []
        for activity in self.activities:
            assert activity.obsid is not None
            actual_start = activity_starts.get(activity.obsid)
            if activity.begin < self.ustart:
                assumed = activity.hold_start_for_run(self.ustart)
                if assumed < self.ustart and actual_start is None:
                    actual_start = assumed
            if (
                activity.skippable
                and actual_start is None
                and activity.latest_start < start
            ):
                # Its start window closed without the activity being
                # committed: an earlier plan skipped it, its instrument not
                # being in use. It is not offered again, since it could no
                # longer be reserved.
                continue
            if activity.obsid in self._parallel_complete:
                continue  # Taken whole beside observations.
            begin = max(start, activity.begin)
            # A queued request still needs its full duration, even if overdue.
            duration = activity.duration_seconds
            beside = 0.0
            if actual_start is not None:
                duration -= begin - actual_start
            else:
                # What was taken beside observations is not held again.
                beside = min(duration, self._parallel_done.get(activity.obsid, 0.0))
                duration -= beside
            if duration <= 0:
                continue  # Already completed by the committed entries.
            if actual_start is not None:
                activity_holds[activity.obsid] = (
                    actual_start,
                    actual_start + activity.duration_seconds,
                )
            partial_open = (
                activity.begin < self.ustart <= activity.latest_start
                and actual_start is None
            )
            activities.append(
                activity.model_copy(
                    update={
                        "begin": begin,
                        "duration_seconds": duration,
                        # Data is added once, when the activity first starts,
                        # less the share stored with what was taken beside
                        # observations.
                        "data_gb": activity.data_gb
                        * (1.0 - beside / activity.duration_seconds)
                        if actual_start is None
                        else 0.0,
                        "slide_seconds": 0.0
                        if partial_open
                        else max(0.0, activity.latest_start - begin),
                    }
                )
            )
        self._last_seed_entries = 0
        if self.start_plan is not None and "start_plan" not in options:
            # The start plan's entries overlapping this horizon.
            seed = Plan(
                entries=[
                    entry
                    for entry in self.start_plan
                    if float(entry.end) > start and float(entry.begin) < horizon_end
                ]
            )
            self._last_seed_entries = len(seed)
            if seed.entries:
                options["start_plan"] = seed
        scheduler = self.scheduler(
            self.config,
            # Finished and held targets too: the scheduler does not place
            # them, but their science counts towards their programs' shares.
            targets,
            _as_datetime(start),
            _as_datetime(horizon_end),
            step_size=self.step_size,
            include_passes=self.include_passes,
            log=log,
            simulation_start=self.begin,
            simulation_end=self.end,
            start_state=start_state,
            reserved_seconds=reserved,
            reserved_visits=self._reserved_visits(leading, utime),
            reserved_visit_windows=self._reserved_visit_windows(leading, utime),
            held=[int(t.obsid) for t in held],
            start_volume_gb=self._recorder_volume_at(utime, start, leading),
            start_momentum_eci_n_m_s=self._momentum_start(utime, start, committed),
            start_deficit_wh=start_deficit_wh,
            start_drive_state=start_drive_state,
            passes=self._run_passes,
            coverage=self.coverage,
            activities=activities,
            **options,  # type: ignore[arg-type]
        )
        entries = scheduler.schedule().entries
        for entry in entries:
            hold = activity_holds.get(int(entry.obsid))
            if entry_obstype(entry) == ObsType.ACTIVITY and hold is not None:
                entry.activity_hold_begin, entry.activity_hold_end = hold
        return (committed, dropped, [*pinned, *entries], len(scheduler.unplaced))

    def _planning_targets(
        self, committed: Sequence[PlanEntry], *, cut_entry: PlanEntry | None = None
    ) -> list[Pointing]:
        """Project accepted or proposed cuts without changing flown history."""
        cuts = {
            int(entry.obsid): self._pending_interruptions[id(entry)]
            for entry in committed
            if id(entry) in self._pending_interruptions
        }
        if cut_entry is not None:
            cuts[int(cut_entry.obsid)] = float(
                cut_entry.collection_end
                if cut_entry.collection_end is not None
                else cut_entry.end
            )
        targets = []
        for target in self.targets:
            at = cuts.get(int(target.obsid))
            if at is None:
                targets.append(target)
                continue
            # Share runtime bindings that cannot be copied.
            memo: dict[int, object] = {}
            for runtime in (
                target.config,
                target.constraint,
                target.acs_config,
                target.ephem,
                target.saa,
            ):
                if runtime is not None:
                    memo[id(runtime)] = runtime
            projected = deepcopy(target, memo)
            projected.record_interruption(at)
            targets.append(projected)
        return targets

    def _interrupt_for(
        self, too: TOORequest, utime: float, cutoff: float, log: DITLLog
    ) -> tuple[PlanEntry, tuple[float, float | None, float | None]] | None:
        """Tentatively cut the observation if the ToO could outrank it.

        That observation is committed but may not have started yet, when the
        commit lead time reaches into it. Collection stops no earlier than
        ``utime``, as science before then is already collected, and the
        observation ends after its cleanup. Returns the cut entry with its
        original end and collection window. A sequence visit is never cut:
        the ToO waits for it.
        """
        entry = next(
            (
                e
                for e in self.plan.entries
                if entry_obstype(e) in PLAN_SCIENCE_OBSTYPES
                and float(e.begin) < cutoff < float(e.end)
            ),
            None,
        )
        if not self.allow_interrupts or not too.interrupt or entry is None:
            return None
        if entry.visit_begin is not None or entry.step is not None:
            # A step of a sequence visit: the visit is taken whole, with
            # nothing inserted inside it, so the ToO waits for it as it does
            # in dispatch. Cutting the step would leave the visit's remaining
            # steps committed after a shortened one. A decision, not an
            # attempt, so it goes to the live log.
            self.log.log_event(
                utime=utime,
                event_type="TOO",
                description=(
                    f"ToO {too.name} (obsid={too.obsid}) waits for the visit of "
                    f"{entry.obsid} under way at the commit cutoff"
                ),
                obsid=too.obsid,
            )
            return None
        category = self.merit_model.categories.get_category(int(entry.obsid))
        if not category.interruptible:
            return None
        if self.merit_model.groups.position(int(entry.obsid)) is not None:
            # No other science goes between the observations of a
            # consecutive group: the ToO waits for the group.
            return None
        target = self._too_targets[id(too)]
        too_value = self.merit_model.value_terms(
            target,
            utime,
            delivered_shares=self.merit_model.delivered_shares(self.targets),
        ).value
        # An upper bound only: the candidate plan determines the bonus from
        # the snapshot it can place and the allocation it can still use.
        # _replan compares that entry's frozen value before keeping the cut.
        if self.allocation is not None or self.allocator is not None:
            too_value += max(too_value, 0.0) * max(self.allocation_bonus, 0.0)
        if too_value <= float(entry.merit):
            return None
        # A slew under way finishes first, so the cut is at the step after the
        # observation's slew ends, if that is after the cutoff.
        arrival = float(entry.begin) + float(entry.slewtime)
        cut = max(cutoff, self._ceil_step(arrival))
        end = cut
        collection = None
        if entry.collection_begin is not None and entry.collection_end is not None:
            post = self._timing_for(entry).post_collection_seconds
            begin = min(float(entry.collection_begin), cut)
            # Science before ``utime`` is already collected, so collection
            # cannot stop before then; cleanup follows wherever it stops.
            collected = min(float(entry.collection_end), max(begin, utime))
            stop = max(collected, min(float(entry.collection_end), cut - post))
            if stop > begin:
                end = max(cut, self._ceil_step(stop + post))
            collection = (begin, stop)
        if end >= float(entry.end):
            return None
        original = (float(entry.end), entry.collection_begin, entry.collection_end)
        entry.end = end
        if collection is not None:
            entry.collection_begin, entry.collection_end = collection
        log.log_event(
            utime=utime,
            event_type="TOO",
            description=(
                f"ToO {too.name} (obsid={too.obsid}) interrupts observation "
                f"{entry.obsid} at the commit cutoff"
            ),
            obsid=too.obsid,
        )
        return entry, original

    def _recorder_volume_at(
        self, utime: float, start: float, committed: Sequence[PlanEntry]
    ) -> float | dict[str, float]:
        """What is on the recorder when a new plan starts.

        The committed activities run on until then, generating data and
        downlinking during their contacts, so the plan starts from what they
        leave rather than from the volume now.
        """
        if isinstance(self.config.data_storage, DataStorage):
            return {
                name: self._project_store_volume(view, utime, start, committed)
                for name, view in self.config.recorder_views().items()
            }
        return self._project_store_volume(self.config, utime, start, committed)

    def _project_store_volume(
        self,
        config: MissionConfig | RecorderView,
        utime: float,
        start: float,
        committed: Sequence[PlanEntry],
    ) -> float:
        now = float(config.recorder.current_volume_gb)
        if start <= utime:
            return now
        contacts = [e for e in committed if entry_obstype(e) == ObsType.GSP]
        ledger = RecorderLedger(
            config,
            utime,
            start,
            contacts,
            start_volume_gb=now,
            step_size=self.step_size,
            origin=self.ustart,
            coverage=self.coverage,
        )
        volumes: list[RecorderAmount] = [0.0] * ledger.segments
        for entry in committed:
            if (
                entry_obstype(entry) == ObsType.ACTIVITY
                and utime <= activity_data_time(entry) < start
            ):
                for segment, volume in ledger.activity_additions(entry):
                    volumes[segment] = combine_amounts(volumes[segment], volume)
                continue
            if entry.collection_begin is None or entry.collection_end is None:
                continue
            begin = max(float(entry.collection_begin), utime)
            end = min(float(entry.collection_end), start)
            if end <= begin:
                continue
            for segment, volume in ledger.science_additions(
                entry,
                end - begin,
                begin,
                # Already collecting: its fixed amount is on the recorder.
                include_fixed=float(entry.collection_begin) >= utime,
            ):
                volumes[segment] = combine_amounts(volumes[segment], volume)
        for entry in contacts:
            # The slew into a contact still to come, flown in PASS mode.
            k = ledger.ingress_segment(entry)
            volumes[k] = combine_amounts(volumes[k], ledger.ingress_volume(entry))
        return ledger.level_at(volumes, start)

    def _battery_start(
        self, utime: float, start: float, committed: Sequence[PlanEntry]
    ) -> tuple[float, SolarArrayDriveState]:
        """The battery's deficit and the solar-array drive's state when a new
        plan starts.

        The committed activities run on until then, drawing and charging as
        they go and turning the drive, so the plan starts from what they
        leave rather than from the battery now; the part of each already
        past ``utime`` is in the battery's charge already. The idle time
        between them, and after the last of them, is flown as ACS flies it:
        holding the attitude the activity before leaves (the attitude held
        now, before the first), in ``IDLE`` mode, with the drive tracking
        the Sun if its control lists that mode and the panels generating
        at the angles it reaches.
        """
        battery = self.config.battery
        now = max(0.0, float(battery.watthour) - float(battery.charge_level))
        drive = self.acs.solar_array_drive_state
        if start <= utime:
            return now, drive
        ledger = BatteryLedger(
            self.config,
            utime,
            start,
            start_deficit_wh=now,
            step_size=self.step_size,
            origin=self.ustart,
            drive_state=drive,
        )
        planned: list[list[Addition]] = [[] for _ in range(ledger.segments)]

        def add(addition: Addition | None) -> None:
            if addition is not None:
                planned[ledger.segment(addition.begin)].append(addition)

        # Each slew starts where the entry before leaves the spacecraft, and
        # the idle time before it is held there.
        previous: Attitude = (
            float(self.acs.ra),
            float(self.acs.dec),
            float(self.acs.roll),
        )
        cursor = utime
        for entry in sorted(committed, key=lambda e: float(e.begin)):
            # A contact flies its tracking profile and brakes to rest after
            # it, which is what turns the drive and generates meanwhile.
            gspass = self._entry_passes.get(id(entry))
            is_contact = entry_obstype(entry) == ObsType.GSP and gspass is not None
            slew = self._committed_slew(entry, previous, utime)
            addition = ledger.addition(
                entry,
                after=utime,
                rest=self._rest_after(entry)[0] if is_contact else None,
                track=gspass.attitude_at if is_contact and gspass is not None else None,
                path=slew.attitude if slew is not None else None,
                path_start=(
                    (float(slew.startra), float(slew.startdec), float(slew.startroll))
                    if slew is not None
                    else None
                ),
            )
            if addition is not None:
                if addition.begin > cursor:
                    add(
                        ledger.hold_addition(
                            previous, ACSMode.IDLE, cursor, addition.begin
                        )
                    )
                add(addition)
                cursor = max(cursor, addition.end)
            previous = self._rest_after(entry)[1]
        if start > cursor:
            add(ledger.hold_addition(previous, ACSMode.IDLE, cursor, start))
        energy = tuple(tuple(sorted(g)) for g in planned)
        return (
            ledger.level_at(energy, start),
            ledger.drive_state_at(energy, start) or drive,
        )

    def _momentum_start(
        self, utime: float, start: float, committed: Sequence[PlanEntry]
    ) -> tuple[float, float, float] | None:
        """The stored momentum when the plan takes over at ``start``, in
        inertial coordinates, for the plan's forecast: the momentum now,
        with the committed ingress slews and holds integrated along their
        body attitudes. Gaps hold the pose left by the preceding command.
        None where momentum is not tracked or no sample has set it yet."""
        tracker = self._stored_momentum_tracker
        if tracker is None:
            return None
        momentum = tracker.momentum_eci_n_m_s
        if momentum is None:
            return None
        if start <= utime:
            return (float(momentum[0]), float(momentum[1]), float(momentum[2]))
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        ahead = np.asarray(momentum, dtype=np.float64)
        cursor = utime
        previous: Attitude = (
            float(self.acs.ra),
            float(self.acs.dec),
            float(self.acs.roll),
        )

        def integrate(
            end: float,
            attitude_at: Callable[[float], Attitude],
            slew: Slew | None = None,
        ) -> None:
            nonlocal ahead, cursor
            if end <= cursor:
                return
            after = self._forecast_momentum(
                cursor, end, attitude_at, start_eci_n_m_s=ahead, slew=slew
            ).end_eci_n_m_s
            if after is not None:
                ahead = after
            cursor = end

        for entry in sorted(committed, key=lambda e: float(e.begin)):
            if float(entry.begin) >= start:
                continue
            tracking = self._committed_tracking_motion(entry)
            rest_time = tracking[1] if tracking is not None else float(entry.end)
            if rest_time <= utime:
                continue
            # Idle before an unflown command holds the preceding body pose.
            integrate(min(start, float(entry.begin)), lambda at: previous)
            slew = self._committed_slew(entry, previous, utime)
            end = min(start, float(entry.end))
            if slew is not None:
                integrate(min(end, float(slew.slewend)), slew.attitude, slew)
            pose = entry.spacecraft_attitude or entry.target_body_attitude()
            if tracking is not None:
                track_begin, _, attitude_at = tracking
                integrate(min(start, track_begin), lambda at: pose)
                integrate(min(start, rest_time), attitude_at)
                pose = attitude_at(rest_time)
            else:
                integrate(end, lambda at: pose)
            if (
                dump is not None
                and entry.desaturation
                and entry.activity_finishes
                and utime < float(entry.end) <= start
            ):
                ahead = ahead * dump.residual_fraction
            previous = (
                self._rest_after(entry)[1]
                if tracking is None and entry_obstype(entry) == ObsType.GSP
                else pose
            )
        integrate(start, lambda at: previous)
        return (float(ahead[0]), float(ahead[1]), float(ahead[2]))

    def _committed_tracking_motion(
        self, entry: PlanEntry
    ) -> tuple[float, float, Callable[[float], Attitude]] | None:
        """Acquisition, rest and attitude along tracked science or a contact."""
        end = float(entry.end)
        limits = self.config.spacecraft_bus.attitude_control
        predict: Callable[[float], AttitudeState | None]
        future: Callable[[], AttitudeTrajectory | None]
        if entry.moves:
            acquire = float(entry.begin) + float(entry.slewtime or 0)
            predict = partial(self.acs.science_tracking_state, entry)
            future = partial(science_tracking, entry, limits)
        elif entry_obstype(entry) == ObsType.GSP:
            gspass = self._entry_passes.get(id(entry))
            if gspass is None or not gspass.requires_tracking:
                return None
            acquire = float(entry.contact_begin or entry.begin)
            predict = partial(self.acs.pass_tracking_state, gspass)
            future = partial(contact_tracking, gspass, acquire, limits)
        else:
            return None
        state = predict(end)
        if state is not None:
            # Brake from the installed motion's actual terminal state.
            brake = AttitudeTrajectory.braking(state, limits)
            rest = float(brake.end) if brake is not None else end

            def installed(at: float) -> Attitude:
                if at > end and brake is not None:
                    return brake.state(at).attitude
                predicted = predict(min(at, end))
                assert predicted is not None
                return predicted.attitude

            return acquire, rest, installed
        trajectory = future()
        if trajectory is None:
            return None
        return (
            float(trajectory.start),
            max(end, float(trajectory.end)),
            lambda at: trajectory.state(at).attitude,
        )

    def _committed_slew(
        self, entry: PlanEntry, start: Attitude, utime: float
    ) -> Slew | None:
        """The slew into a committed entry, as ACS flies it: the one under
        way now if it is this entry's, else as it will be flown from
        ``start``, where the entry before leaves the spacecraft. None for an
        entry without a slew, or whose slew is over by ``utime``: what it
        generated is in the battery already.

        The forecast flies it so that the drive turns along it as it does in
        the simulation, in ``PASS`` mode into a contact and ``SLEWING``
        otherwise, and the panels generate along the way.
        """
        begin = float(entry.begin)
        slewtime = float(entry.slewtime or 0)
        if slewtime <= 0.0 or begin + slewtime <= utime:
            return None
        flying = self.acs.last_slew
        if (
            flying is not None
            and flying.is_slewing(utime)
            and abs(float(flying.slewstart) - begin) <= self.step_size
        ):
            return flying
        slew = Slew(config=self.config)
        slew.startra, slew.startdec, slew.startroll = start
        slew.slewstart = begin
        if entry_obstype(entry) == ObsType.GSP:
            slew.endra, slew.enddec, slew.endroll = (
                float(entry.ra),
                float(entry.dec),
                float(entry.roll),
            )
            slew.obstype = (
                ObsType.IDLE if entry.contact_ingress == "reposition" else ObsType.GSP
            )
        else:
            slew.endra, slew.enddec, slew.endroll = entry.target_body_attitude()
        slew.obsid = entry.obsid
        slew.calc_slewtime()
        return slew

    def _start_state(
        self, committed: Sequence[PlanEntry], utime: float, cutoff: float
    ) -> StartState | None:
        """Return where the new plan takes over from the committed activities."""
        pending = [e for e in committed if float(e.end) > utime]
        if pending:
            rest_time, attitude = max(
                (self._rest_after(e) for e in pending), key=lambda rest: rest[0]
            )
            return StartState(
                time=max(cutoff, rest_time),
                attitude=attitude,
                instrument_last_used=self._instrument_last_used(committed, cutoff),
            )
        # Before the first command, keep the pose the ACS actually holds.
        return StartState(
            time=cutoff,
            attitude=(float(self.acs.ra), float(self.acs.dec), float(self.acs.roll)),
            instrument_last_used=self._instrument_last_used(committed, cutoff),
        )

    def _instrument_last_used(
        self, committed: Sequence[PlanEntry], cutoff: float
    ) -> dict[str, float]:
        """When each instrument last observes before ``cutoff``, among the
        science flown and the science committed, by instrument name."""
        last: dict[str, float] = {}
        for entry in [*self.plan.entries, *committed]:
            name = entry.instrument_name
            if name is None or entry_obstype(entry) not in PLAN_SCIENCE_OBSTYPES:
                continue
            if float(entry.begin) >= cutoff:
                continue
            ended = min(float(entry.end), cutoff)
            last[name] = max(last.get(name, ended), ended)
        return last

    @property
    def skipped_activities(self) -> list[ScheduledActivity]:
        """The activities that may be skipped while their instrument is
        unused (``ScheduledActivity.skip_if_unused_seconds``), are past
        their latest end and were not held."""
        held = {
            entry.obsid
            for entry in self.plan.entries
            if entry_obstype(entry) == ObsType.ACTIVITY
        }
        return [
            activity
            for activity in self.activities
            if activity.skippable
            and activity.obsid not in held
            and activity.latest_start + activity.duration_seconds <= self.uend
        ]

    def _rest_after(self, entry: PlanEntry) -> tuple[float, Attitude]:
        """Return when an entry leaves the spacecraft at rest, and where.

        A ground contact brakes past its tracking profile, so it comes to rest
        after the contact ends and away from the profile's last sample.
        """
        gspass = self._entry_passes.get(id(entry))
        if entry_obstype(entry) == ObsType.GSP and gspass is not None:
            # The profile the plan selected, which ACS flies.
            profile = list(
                zip(
                    gspass.ra,
                    gspass.dec,
                    gspass.roll or [gspass.gsstartroll] * len(gspass.ra),
                    strict=True,
                )
            )
            acquire = float(entry.contact_begin or entry.begin)
            rest = tracking_rest(
                gspass, profile, acquire, self.config.spacecraft_bus.attitude_control
            )
            if rest is not None:
                rest_time, attitude = rest
                return max(float(entry.end), rest_time), attitude
        if entry.moves:
            handoff = self.acs.science_handoff_state(entry, float(entry.end))
            if handoff is not None:
                return handoff.utime, handoff.attitude
            return science_rest(entry, self.config.spacecraft_bus.attitude_control)
        return float(entry.end), _final_attitude(entry)

    @staticmethod
    def _used_by_bin(
        allocation: Allocation, committed: Sequence[PlanEntry]
    ) -> dict[int, dict[int, float]]:
        """Science collected or committed, by obsid and the bin it starts in."""
        used: dict[int, dict[int, float]] = {}
        for entry in committed:
            begin, end = entry.collection_begin, entry.collection_end
            if entry.calibration or begin is None or end is None:
                continue
            for k, (b0, b1) in enumerate(allocation.bins):
                if b0 <= begin < b1:
                    per_bin = used.setdefault(int(entry.obsid), {})
                    per_bin[k] = per_bin.get(k, 0.0) + float(end) - float(begin)
                    break
        return used

    @staticmethod
    def _reserved_seconds(
        committed: Sequence[PlanEntry], utime: float
    ) -> dict[int, float]:
        """Exposure committed entries will still collect after ``utime``, by obsid."""
        reserved: dict[int, float] = {}
        for entry in committed:
            if entry.calibration or entry_obstype(entry) not in PLAN_SCIENCE_OBSTYPES:
                continue
            remaining = entry.collection_seconds_between(utime, float(entry.end))
            if remaining > 0:
                obsid = int(entry.obsid)
                reserved[obsid] = reserved.get(obsid, 0.0) + remaining
        return reserved

    @staticmethod
    def _reserved_visits(
        committed: Sequence[PlanEntry], utime: float
    ) -> dict[int, float]:
        """When committed entries still collecting after ``utime`` finish, by obsid."""
        visits: dict[int, float] = {}
        for entry in committed:
            if (
                entry_obstype(entry) not in PLAN_SCIENCE_OBSTYPES
                or entry.collection_end is None
                or float(entry.collection_end) <= utime
            ):
                continue
            obsid = int(entry.obsid)
            visits[obsid] = max(visits.get(obsid, 0.0), float(entry.collection_end))
        return visits

    def _reserved_visit_windows(
        self, committed: Sequence[PlanEntry], utime: float
    ) -> dict[int, int]:
        """Recorded windows of whole visits still committed to collect after now."""
        targets = {int(t.obsid): t for t in self.targets if t.visit_windows}
        windows: dict[int, int] = {}
        sequence_seconds: dict[tuple[int, int], float] = {}
        pending_sequences: set[tuple[int, int]] = set()
        for entry in committed:
            if (
                entry_obstype(entry) not in PLAN_SCIENCE_OBSTYPES
                or entry.calibration
                or entry.visit is None
                or entry.collection_end is None
                or int(entry.obsid) not in targets
            ):
                continue
            obsid = int(entry.obsid)
            seconds = entry.collection_seconds_between(
                float(entry.begin), float(entry.end)
            )
            if seconds <= 0:
                continue
            pending = float(entry.collection_end) > utime
            if entry.step is not None:
                key = (obsid, entry.visit)
                sequence_seconds[key] = sequence_seconds.get(key, 0.0) + seconds
                if pending:
                    pending_sequences.add(key)
            elif pending and seconds >= targets[obsid].per_visit_seconds - 1e-6:
                windows[obsid] = max(windows.get(obsid, -1), entry.visit)
        for obsid, visit in pending_sequences:
            if (
                sequence_seconds[obsid, visit]
                >= targets[obsid].per_visit_seconds - 1e-6
            ):
                windows[obsid] = max(windows.get(obsid, -1), visit)
        return windows

    def _splice(
        self,
        committed: Sequence[PlanEntry],
        dropped: Sequence[PlanEntry],
        new_entries: Sequence[PlanEntry],
    ) -> None:
        """Replace the uncommitted part of the plan, in the plan and the executor."""
        dropped_ids = {id(e) for e in dropped}
        for entry_id in dropped_ids:
            self._entry_passes.pop(entry_id, None)
        self.plan.entries = [*committed, *new_entries]

        committed_ids = {id(e) for e in committed}
        commanded = self._entries_to_command[: self._next_entry_index]
        # The committed entries still to command: those before the cutoff
        # and the rest of a visit under way at it.
        pending = [
            e
            for e in self._entries_to_command[self._next_entry_index :]
            if id(e) in committed_ids
        ]
        self._entries_to_command = [
            *commanded,
            *pending,
            *sorted(new_entries, key=lambda e: float(e.begin)),
        ]
        self._sync_planned_passes()


def _final_attitude(entry: PlanEntry) -> tuple[float, float, float]:
    """Return the attitude the spacecraft holds when an entry ends."""
    if entry_obstype(entry) == ObsType.GSP:
        assert entry.track_end_ra is not None and entry.track_end_dec is not None
        return (
            float(entry.track_end_ra),
            float(entry.track_end_dec),
            float(entry.track_end_roll or 0.0),
        )
    return entry.target_body_attitude()


def _as_datetime(utime: float) -> datetime:
    return datetime.fromtimestamp(utime, tz=timezone.utc)
