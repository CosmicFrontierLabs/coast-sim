"""Improve a priority-first plan by local search over its observation sequence.

A plan's science can be described by the order of its snapshots alone. A
decoder turns an order into a timeline by placing each snapshot at the earliest
time it fits after the one before, with the checks
:class:`~conops.schedulers.PriorityScheduler` applies, so every decoded timeline
executes as planned. Decoding in time order also closes the gaps that placing
requests in priority order leaves behind, and lets each snapshot's merit follow
the plan before it: its completion deficit counts the program shares delivered
so far, and a cadence target's visits wait for their cadence, as in
:class:`~conops.schedulers.PriorityScheduler`.

:class:`LocalSearchScheduler` starts from the priority-first plan and searches
for a better order by inserting, replacing, removing, swapping and moving snapshots,
keeping the best plan it finds within a time or iteration budget.
"""

import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from datetime import datetime
from itertools import pairwise

from pydantic import BaseModel, ConfigDict

from ..common import ObsType
from ..common.numerics import TIME_TOLERANCE_S
from ..config import MissionConfig
from ..ditl.ditl_log import DITLLog
from ..ditl.plan_validator import PLAN_SCIENCE_OBSTYPES, entry_obstype
from ..targets import Plan, PlanEntry, Pointing, ScheduledActivity
from ..targets.merit import MeritBreakdown
from ..targets.plan_entry import snapshot_min_seconds
from .battery import Additions
from .priority_scheduler import (
    ActivitySchedulingError,
    PriorityScheduler,
    _Block,
    _collection_seconds,
    _Request,
    program_shares,
)
from .recorder import RecorderAmount

# A move is drawn uniformly from [0, 1) and its kind read off these
# cumulative bounds: insert a snapshot, replace one, release one, remove
# one, swap two, else move one.
_INSERT_BELOW = 0.25
_REPLACE_BELOW = 0.35
_RELEASE_BELOW = 0.55
_REMOVE_BELOW = 0.65
_SWAP_BELOW = 0.85


class _Snapshot(BaseModel):
    """One snapshot in the sequence: its request, length and release time."""

    model_config = ConfigDict(frozen=True)

    obsid: int
    seconds: float
    """Longest collection to place; shorter if exposure or the gap runs out."""
    release: float | None = None
    """Earliest slew start, which keeps the snapshot where an earlier plan had
    it until a move releases it."""
    visit: int | None = None
    """An explicit visit window for an insertion; None selects the next open one."""
    interrupted_window: tuple[float, float] | None = None
    """Science interval of an interrupted seed fragment, valid only while pinned."""
    remainder: bool = False
    """Whether the snapshot is the short end of a request's exposure, placed
    earlier in time than the rest of it. The priority-first scheduler places
    the rest first and then lets what is left be shorter than ``ss_min``; the
    decoder meets the remainder first, and takes it on the condition that a
    full snapshot of the request follows (see :attr:`_State.owed`)."""


class _PendingWindow(BaseModel):
    """One admissible request window which an exact insertion may recover."""

    model_config = ConfigDict(frozen=True)

    obsid: int
    visit: int | None
    opens: float
    deadline: float


class _State(BaseModel):
    """The timeline after decoding a prefix of the sequence."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    timeline: list[_Block]
    cursor: int
    """Timeline position after the last placed snapshot; the next goes after it."""
    remaining: dict[int, float]
    score: float
    """Merit-weighted science seconds."""
    programs: dict[str, float]
    """Science collected and planned so far, by program."""
    categories: dict[str, float] = {}
    """Science collected and planned so far, by category, for the
    categories' time budgets."""
    groups: dict[str, float] = {}
    """The same by observation group, for the groups' time budgets."""
    last_visit: dict[int, float]
    """When each cadence target was last observed, collected or planned."""
    last_visit_window: dict[int, int] = {}
    """The actual window of each timed visit, independent of sequence overhead."""
    volumes: tuple[RecorderAmount, ...]
    """Science production planned in each segment of the recorder ledger."""
    energy: tuple[Additions, ...]
    """What the plan draws from the battery, by segment of the battery ledger."""
    allocated_left: dict[tuple[int, int], float]
    """Allocated seconds not yet used, by obsid and span (see ``allocated``)."""
    owed: frozenset[int] = frozenset()
    """Requests with only remainders shorter than ``ss_min`` placed so far
    (see :attr:`_Snapshot.remainder`). A full snapshot of each must follow:
    a final state that still owes one is not a valid plan."""


class _Decoded(BaseModel):
    """A sequence and the timeline states it decodes to."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sequence: list[_Snapshot]
    """Snapshots in time order."""
    states: list[_State]
    """``states[k]`` is the state before snapshot ``k``; the last is final."""

    @property
    def final(self) -> _State:
        return self.states[-1]


def _wants_more(request: _Request, remaining: float, exposure: float) -> bool:
    """Whether ``remaining`` seconds are enough for another snapshot of
    ``request``, of ``exposure`` to place at the start: once some of the
    exposure has been placed, a remainder of any length but shorter than
    the step, which is rounding."""
    if remaining <= 0:
        return False
    if remaining < exposure:
        return remaining >= request.step
    return remaining >= float(snapshot_min_seconds(request.target, request.step))


class LocalSearchScheduler(PriorityScheduler):
    """Build a priority-first plan, then improve it by local search.

    The search changes the order of the plan's science snapshots and decodes
    each order into a timeline (see the module description). It tries:

    * inserting a snapshot of a request with exposure left to place,
    * replacing a snapshot with one of another request with exposure left,
    * releasing a snapshot from the time and length the priority-first plan
      gave it,
    * removing a snapshot,
    * swapping two nearby snapshots, and
    * moving a snapshot to a nearby position.

    A change is kept by late-acceptance hill climbing: when it is no worse than
    the current plan, or than the plan of ``history_length`` evaluated changes
    ago, so the search can cross plateaus. The objective is merit-weighted
    science time.
    By default, science retains its value anywhere within its allowed window;
    equal-valued plans prefer earlier delivery. With an explicit positive
    ``earliness_weight``, a snapshot is worth less the later it starts:
    starting at the deadline
    rather than the start of the horizon, or its earliest start if later,
    costs ``earliness_weight`` of its value. With ``allocated`` time, a
    snapshot's seconds that use what is left of the span its collection starts
    in are worth ``allocation_bonus`` more. The best plan
    found is returned, and never one worse than the priority-first plan.

    Before the random search in each momentum pass, exact decoding may
    recover one profitable timed visit hidden behind a long snapshot. This
    construction pass uses the same resource and commitment checks and does
    not consume random proposals or change their configured budget.

    Each plan entry's merit is the value its snapshot has where the decoder
    places it, with the program shares the plan delivers before it; a Target
    of Opportunity in a rolling run must beat it to interrupt.

    Ground passes and locked entries stay where the priority-first plan put
    them. Takes the same arguments as
    :class:`~conops.schedulers.PriorityScheduler`, plus:

    Args:
        time_limit: Seconds of search after the priority-first plan is built.
        max_iterations: Changes to try at most. Set this rather than
            ``time_limit`` alone for reproducible plans.
        seed: Random seed; defaults to the configuration's.
        neighborhood: How many positions apart a swap or move can be.
        history_length: Evaluated changes retained in the late-acceptance history.
            No-op proposals still consume the max_iterations attempt budget.
        earliness_weight: Optional fraction of a deadline request's value lost
            by starting at its deadline, in [0, 1]; defaults to zero. Values
            below 1 keep a late snapshot worth more than none.
        additional_start_plans: Other plans to decode and compare with the
            priority-first and primary start plans before searching. Each
            contender uses the current request state and its own reservations.
    """

    scheduler_name = "local_search"
    _fixed: list[_Block]
    _by_obsid: dict[int, _Request]
    _best: _Decoded

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        time_limit: float = 10.0,
        max_iterations: int | None = None,
        seed: int | None = None,
        neighborhood: int = 3,
        history_length: int = 50,
        earliness_weight: float = 0.0,
        start_plan: Plan | None = None,
        additional_start_plans: Sequence[Plan] = (),
        **options: object,
    ) -> None:
        super().__init__(config, targets, begin, end, **options)  # type: ignore[arg-type]
        self.start_plan = start_plan
        """A supplied plan, such as executed dispatch, rechecked at the current
        horizon state. Its decoded science seeds the search; its independently
        feasible complete timeline, including supporting dumps, also remains
        an incumbent until a better complete feasible plan replaces it."""
        self.additional_start_plans = tuple(additional_start_plans)
        """Other feasible starts to compare without replacing the primary seed."""
        self.seed_score: float | None = None
        """Objective of ``start_plan`` decoded, where one was given."""
        if time_limit < 0:
            raise ValueError("time_limit must not be negative")
        if max_iterations is not None and max_iterations < 0:
            raise ValueError("max_iterations must not be negative")
        if neighborhood < 1 or history_length < 1:
            raise ValueError("neighborhood and history_length must be positive")
        if not 0.0 <= earliness_weight <= 1.0:
            raise ValueError("earliness_weight must be between 0 and 1")
        self.time_limit = time_limit
        self.max_iterations = max_iterations
        self.seed = seed if seed is not None else (config.random_seed or 0)
        self.neighborhood = neighborhood
        self.history_length = history_length
        self.earliness_weight = earliness_weight
        self.iterations = 0
        """Changes tried in the last search pass."""
        self.accepted = 0
        """Changes kept in the last search pass."""
        self.search_iterations: list[int] = []
        """Changes tried in each search pass of the last schedule."""
        self.search_limits: list[str] = []
        """What ended each pass: iteration budget, wall clock, or disabled."""
        self.initial_score = 0.0
        """Objective of the priority-first plan."""
        self.start_score = 0.0
        """Objective of the chosen decoded start, including any better seed."""
        self.score = 0.0
        """Objective of the returned plan."""
        self.incumbent_score: float | None = None
        """Whole-horizon value of the best complete seed or independent plan."""
        self.incumbent_retained = False
        """Whether the complete incumbent beat the finalized search result."""
        self._initial_volumes: tuple[RecorderAmount, ...] = ()
        self._initial_energy: tuple[Additions, ...] = ()
        self._by_obsid = {}
        self._window_repaired = False
        self._recovered_window: _PendingWindow | None = None
        self._kept_priority_plan = False

    def schedule(self) -> Plan:
        """Build the priority-first plan, then search for a better one, within
        the wheels' momentum where the configuration tracks it."""
        self.search_iterations.clear()
        self.search_limits.clear()
        self._window_repaired = False
        self._recovered_window = None
        return self._schedule_with_incumbents()

    def _schedule_with_incumbents(self) -> Plan:
        """Compare complete feasible plans, each with its own support activities.

        Momentum passes repair a proposed plan around its new dumps. Their
        local tail scores do not certify improvement over a different complete
        seed. Keep that seed independently until the final plan is feasible and
        better over the same whole horizon.
        """
        self.incumbent_score = None
        self.incumbent_retained = False
        self._seed_value: float | None = None
        incumbent: LocalSearchScheduler | None = None
        for seed in (self.start_plan, *self.additional_start_plans):
            if seed is None:
                continue
            trial = self._complete_seed(seed)
            if trial is None:
                continue
            if incumbent is None or trial._improves(
                trial.score, trial.timeline, incumbent.score, incumbent.timeline
            ):
                incumbent = trial

        independent = None
        if incumbent is not None and incumbent.dumps:
            # Retain the separately feasible priority baseline even if a native
            # search fails or loses value while repairing its momentum. Keep
            # its support available to the ordinary seeded search too.
            priority = self._priority_incumbent()
            if priority is not None and priority._improves(
                priority.score, priority.timeline, incumbent.score, incumbent.timeline
            ):
                incumbent = priority
            # A weaker priority baseline can still lead to a better optimized
            # plan, so also search without advisory seed science or support.
            independent = self._independent_incumbent()

        if incumbent is not None:
            # Give the optimizer the feasible incumbent's support layout too;
            # retaining it only as a final fallback wastes searches repairing
            # a different proposal around unrelated dump reservations.
            self.dumps = list(incumbent.dumps)

        try:
            plan = self._plan_within_momentum(self._plan_once)
            plan = self._refine_settled_plan(plan)
            plan = self._augment_selected_plan(plan)
            plan = self._prefer_filled_priority_plan(plan)
        except ActivitySchedulingError:
            if incumbent is None:
                raise
            # A reconstructed proposal can make an activity unreachable. Its
            # failed reservations must not invalidate a separately checked seed.
            plan = None
        if incumbent is None:
            assert plan is not None
            return plan

        if independent is not None and independent._improves(
            independent.score, independent.timeline, incumbent.score, incumbent.timeline
        ):
            incumbent = independent

        self.incumbent_score = (
            incumbent._seed_value
            if incumbent._seed_value is not None
            else incumbent.score
        )
        committed = incumbent._selected_contract(
            [block for block in incumbent._fixed if not block.is_fixed]
        )
        proposed_score = (
            incumbent._complete_score(self.timeline) if plan is not None else 0
        )
        if (
            plan is not None
            and not (committed - self._selected_contract(self.timeline))
            and self._complete_feasible()
            and incumbent._improves(
                proposed_score, self.timeline, incumbent.score, incumbent.timeline
            )
        ):
            self.score = incumbent._complete_score(self.timeline, freeze_merits=True)
            return plan

        # The executable winner keeps its own reservations and forecast, not
        # the rejected proposal's dumps or a score for only its unlocked tail.
        self.incumbent_retained = True
        self.score = incumbent.score
        self.timeline, self.plan = incumbent.timeline, incumbent.plan
        self.dumps, self.unplaced = incumbent.dumps, incumbent.unplaced
        self.ctx = incumbent.ctx
        self._ledger, self._battery = incumbent._ledger, incumbent._battery
        self._momentum = incumbent._momentum
        self._fixed = incumbent._fixed
        self._by_obsid = incumbent._by_obsid
        self._best = incumbent._best
        self._origin = incumbent._origin
        self._slew_caps = incumbent._slew_caps
        self._owned_locked = incumbent._owned_locked
        self._kept = incumbent._kept
        self._kept_visits = incumbent._kept_visits
        self._kept_visit_windows = incumbent._kept_visit_windows
        self._resume_from = incumbent._resume_from
        # Keep subsequent resource audits and exact redecoding anchored to
        # the winning horizon state, including recovery before a first build.
        initial = incumbent._best.states[0]
        self._initial_remaining = initial.remaining
        self._initial_allocated = initial.allocated_left
        self._initial_last_visit = initial.last_visit
        self._initial_last_visit_window = initial.last_visit_window
        self._initial_categories = initial.categories
        self._initial_groups = initial.groups
        self._initial_volumes = initial.volumes
        self._initial_energy = initial.energy
        self._delivered = initial.programs
        self.log.add_events(incumbent.log.events)
        self._log(self.ctx.ustart, "Retained the complete feasible incumbent")
        # Fill the winner's gaps too, reserving its selected science and holds.
        return self._augment_selected_plan(self.plan)

    def _independent_trial(self) -> "LocalSearchScheduler":
        """Isolate a contender's reservations and momentum-repair state."""
        trial = copy(self)
        trial.log = DITLLog()
        trial._momentum_cache = {}
        trial._momentum_rejected = set()
        trial._slew_caps = {}
        trial._owned_locked = None
        trial._momentum_seed = None
        trial._kept = []
        trial._kept_visits = {}
        trial._kept_visit_windows = {}
        trial._resume_from = None
        return trial

    def _priority_incumbent(self) -> "LocalSearchScheduler | None":
        """Retain a complete priority plan with its own feasible support."""
        trial = self._independent_trial()
        trial.dumps = []
        try:
            plan = PriorityScheduler._plan_within_momentum(
                trial, lambda: PriorityScheduler._plan_once(trial)
            )
        except ActivitySchedulingError:
            return None
        return self._complete_seed(plan)

    def _independent_incumbent(self) -> "LocalSearchScheduler | None":
        """Optimize without advisory support, retaining mandatory commitments.

        Search inventories remain shared with the calling schedule, so even a
        rejected contender's iterations and solver endings are reported.
        """
        trial = self._independent_trial()
        trial.dumps = []
        trial.start_plan = None
        trial.additional_start_plans = ()
        try:
            plan = trial._plan_within_momentum(trial._plan_once)
            plan = trial._refine_settled_plan(plan)
            plan = trial._augment_selected_plan(plan)
        except ActivitySchedulingError:
            return None
        completed = self._complete_seed(plan)
        if completed is not None:
            completed.log.add_events(trial.log.events)
        return completed

    def _complete_seed(self, seed: Plan) -> "LocalSearchScheduler | None":
        """Recheck a seed under the current state without running an optimizer."""
        trial = self._independent_trial()
        trial.dumps = trial._seed_dumps(seed)
        try:
            trial._reserve_fixed()
            trial._fixed = [trial._copy_block(block) for block in trial.timeline]
            trial._initialize_decoder()
            trial._settle_from(seed)
            decoded = trial._decode_plan(seed)
            if not decoded.sequence:
                return None
            trial._finish(decoded.final.timeline)
            trial._best = decoded
        except ActivitySchedulingError:
            # A seed is advisory: new commitments or hardware constraints may
            # make its support unreachable. The ordinary planner still runs.
            return None
        if not trial._complete_feasible():
            return None
        trial.score = trial._complete_score(trial.timeline, freeze_merits=True)
        trial._set_unplaced(decoded.final.remaining)
        # A seed can have unused time where the plan it came from observed a
        # request this horizon does not have, such as a Target of Opportunity
        # not yet submitted. Fill it before the seed is compared: with the
        # hole left open a fresh plan can score a little higher and replace
        # everything the seed held after it. The seed's own value, before
        # the filling, is what is reported as the incumbent's.
        trial._seed_value = trial.score
        trial._augment_selected_plan(trial.plan)
        return trial

    def _seed_dumps(self, seed: Plan) -> list[ScheduledActivity]:
        """Retain whole in-horizon firings using the current firing policy."""
        momentum = self.config.spacecraft_bus.attitude_control.stored_momentum
        firing = momentum.thruster_dump
        if not momentum.enabled or firing is None:
            return []
        begin = max(
            self.begin.timestamp(),
            self.start_state.time
            if self.start_state is not None
            else self.begin.timestamp(),
        )
        occupied = {activity.obsid for activity in self.activities}
        occupied.update(int(target.obsid) for target in self.targets)
        dumps = []
        for entry in seed:
            start, end = entry.activity_hold_begin, entry.activity_hold_end
            if (
                entry_obstype(entry) != ObsType.ACTIVITY
                or not entry.desaturation
                or entry.obsid in occupied
                or start is None
                or end is None
                or start < begin
                or end > self.end.timestamp()
                or abs(end - start - firing.duration_seconds) > TIME_TOLERANCE_S
            ):
                continue
            dumps.append(
                ScheduledActivity(
                    name=entry.name or "Desaturation",
                    begin=start,
                    duration_seconds=firing.duration_seconds,
                    attitude=firing.attitude,
                    desaturation=True,
                    obsid=int(entry.obsid),
                )
            )
            occupied.add(entry.obsid)
        return dumps

    def _complete_feasible(self) -> bool:
        """Check final recorder, battery and strict wheel-capacity bounds."""
        volumes = self._ledger.initial_volumes(
            [entry for block in self.timeline for entry in block.steps or [block.entry]]
        )
        if not self._ledger.fits_all(volumes, []):
            return False
        if not self._within_level(self._timeline_energy(self.timeline)):
            return False
        forecast = self._momentum
        return (
            forecast is None
            or forecast.capacity_n_m_s is None
            or forecast.first_crossing(
                self.timeline, forecast.capacity_n_m_s, demand=True
            )
            is None
        )

    def _complete_score(
        self, timeline: Sequence[_Block], *, freeze_merits: bool = False
    ) -> float:
        """Score future science against the seed's original horizon state."""
        fixed = {self._science_key(block) for block in self._fixed}
        science = [
            block
            for block in timeline
            if not block.is_fixed and self._science_key(block) not in fixed
        ]
        return self._timeline_score(science, freeze_merits=freeze_merits)

    def _plan_once(self) -> Plan:
        start = self._repair_window(self._start_from_priority_plan())
        best = self._best = self._search(start)
        return self._finish_best(best)

    def _start_from_priority_plan(self) -> _Decoded:
        """Build the priority-first plan and return it as a decoded sequence."""
        self._reserve_fixed()
        # Copies, because placing science reconnects the fixed blocks' slews.
        fixed = [self._copy_block(block) for block in self.timeline]
        fixed_entries = {id(block.entry) for block in self.timeline}
        requests = self._initialize_decoder()

        self._place_requests(self._with_allocated_time(requests))
        self._greedy_timeline = list(self.timeline)
        # Not the locked entries, and not an activity placed again, as a
        # copy, to hold the attitude of science placed before it.
        science = [
            b
            for b in self._greedy_timeline
            if not b.is_fixed and id(b.entry) not in fixed_entries
        ]
        self._fixed = fixed
        self.initial_score = self._timeline_score(science)
        # A failed window was ruled out only for the priority order. The
        # optimizers try different orders, where it may fit. Completed and
        # committed visits are already excluded from visit_candidates.
        for request in self._by_obsid.values():
            request.skipped.clear()
        # An activity that may begin late is held where the priority-first
        # plan held it. Left where it was reserved, at its latest, a snapshot
        # the plan placed after it would be decoded before it, and the
        # activity and every snapshot after it would then land later. A
        # start plan is settled from the reservations as they were made: it
        # may have held an activity later than the priority-first plan did.
        reserved_fixed = [self._copy_block(block) for block in self._fixed]
        reserved_volumes, reserved_energy = self._initial_volumes, self._initial_energy
        self._settle_from(block.entry for block in self._greedy_timeline)
        # Released at their priority-first times, the snapshots decode to
        # the priority-first plan; moves release them one at a time.
        start = self._decode(
            [
                _Snapshot(
                    obsid=int(b.entry.obsid),
                    seconds=_collection_seconds(b),
                    release=float(b.entry.begin),
                    visit=b.entry.visit,
                    remainder=self._below_minimum(
                        self._by_obsid[int(b.entry.obsid)], _collection_seconds(b)
                    ),
                )
                for b in science
            ]
        )
        self.start_score = self._objective(start.final)
        priority_fixed = self._fixed
        priority_volumes, priority_energy = self._initial_volumes, self._initial_energy
        best_fixed = priority_fixed
        best_volumes, best_energy = priority_volumes, priority_energy
        self.seed_score = None
        for candidate, dispatch_seed in (
            (self.start_plan, True),
            *((plan, False) for plan in self.additional_start_plans),
            (self._momentum_seed, False),
        ):
            if candidate is None:
                continue
            # Each contender owns its hold reservations. A new dump can
            # change the priority order while the preceding optimized plan
            # still fits. Repair it with the same exact decoder checks.
            self._fixed = [self._copy_block(block) for block in reserved_fixed]
            self._initial_volumes, self._initial_energy = (
                reserved_volumes,
                reserved_energy,
            )
            self._settle_from(candidate)
            seeded = self._decode_plan(candidate)
            candidate_score = self._objective(seeded.final)
            if dispatch_seed:
                self.seed_score = candidate_score
            if self._improves(
                candidate_score,
                seeded.final.timeline,
                self.start_score,
                start.final.timeline,
            ):
                start, self.start_score = seeded, candidate_score
                best_fixed = self._fixed
                best_volumes, best_energy = self._initial_volumes, self._initial_energy
            self._fixed = best_fixed
            self._initial_volumes, self._initial_energy = best_volumes, best_energy
        return start

    def _below_minimum(self, request: _Request, seconds: float) -> bool:
        """Whether a plain snapshot of ``seconds`` is shorter than the
        request's minimum, as only the remainder of its exposure may be."""
        return (
            not request.timed
            and not request.whole
            and request.target.sequence is None
            and 0 < seconds < snapshot_min_seconds(request.target, self.ctx.step_size)
        )

    def _initialize_decoder(self) -> list[_Request]:
        """Snapshot the horizon state before placing candidate science."""
        requests = self._requests()
        self._by_obsid = {int(r.target.obsid): r for r in requests}
        self._initial_remaining = {
            obsid: r.remaining for obsid, r in self._by_obsid.items()
        }
        allocated = self.allocated or {}
        self._initial_allocated = {
            (obsid, n): span.seconds
            for obsid, spans in allocated.items()
            if obsid in self._by_obsid
            for n, span in enumerate(spans)
            # As in priority placement, an allowance too short for one
            # admissible snapshot earns no bonus for unallocated science.
            if min(span.seconds, self._initial_remaining[obsid])
            >= snapshot_min_seconds(self._by_obsid[obsid].target)
        }
        self._initial_last_visit = dict(self._last_visit)
        self._initial_last_visit_window = dict(self._last_visit_window)
        self._initial_categories = dict(self._category_seconds)
        self._initial_groups = dict(self._group_seconds)
        self._initial_volumes = tuple(self._volumes)
        self._initial_energy = tuple(self._energy)

        return requests

    def _settle_from(self, plan: Iterable[PlanEntry]) -> None:
        """Hold each fixed block that may begin late where ``plan``, a plan
        or its entries, held its
        activity, within the block's reservation, and reserve it there: the
        plan's science around the activity then decodes at its own times,
        before and after the block as the plan had it. The fixed blocks
        around it stand: a block whose held time the one before it, such as
        a locked entry or science kept from the pass before, runs past is
        held when that ends, and one that would then run into the block
        after it is left where it was reserved."""
        original = [self._copy_block(block) for block in self._fixed]
        held = {
            int(entry.obsid): (
                entry.activity_hold_begin
                if entry.activity_hold_begin is not None
                else float(entry.begin) + entry.slewtime
            )
            for entry in plan
            if entry_obstype(entry) == ObsType.ACTIVITY
        }
        for index, block in enumerate(self._fixed):
            activity = block.activity
            if activity is None or activity.obsid is None:
                continue
            begin = held.get(int(activity.obsid))
            if begin is None:
                continue
            if index > 0:
                begin = max(begin, self._fixed[index - 1].end)
            settled = self._copy_block(block)
            if (
                settled.slew is not None
                and settled.slew.slewtime > 0
                and begin < self.ctx.ceil_step(float(settled.slew.slewend))
            ):
                # The block was reserved with a slew into it that arrives
                # later than the plan held the activity. The slew is found
                # again for the earlier hold; a block that no slew reaches
                # then stays where it was reserved.
                pred = self._fixed[index - 1] if index > 0 else self._origin
                hold = max(
                    activity.begin,
                    self.ctx.ceil_step(self.ctx.ustart),
                    self.ctx.ceil_step(begin),
                )
                settled.ready = hold
                settled.end = self._activity_end(activity, hold)
                slew = self._connect(pred, settled, self._earliest_start(pred))
                if slew is None:
                    continue
                self._apply_slew(settled, slew)
            self._settle_block(settled, begin)
            following = self._fixed[index + 1] if index + 1 < len(self._fixed) else None
            if following is not None and settled.end > following.ready:
                continue
            settled.latest_ready = settled.ready
            self._fixed[index] = settled
        changes = self._fixed_data_changes(original, self._fixed)
        self._initial_volumes = self._ledger.add_all(self._initial_volumes, changes)
        self._initial_energy = self._charged_energy(self._fixed)

    def _decode_plan(self, plan: Plan) -> _Decoded:
        """Decode a plan's science as a start sequence: one snapshot per
        observation, a visit's steps as one, each released at its entry's
        start, for the requests being planned; entries of other targets,
        such as the ToOs a dispatch run observed, are left out."""
        snapshots: list[_Snapshot] = []
        visit_of: int | None = None
        """The target whose visit the last snapshot is, while its steps follow."""
        entries = sorted(
            (e for e in plan if entry_obstype(e) in PLAN_SCIENCE_OBSTYPES),
            key=lambda e: float(e.begin),
        )
        for entry in entries:
            obsid = int(entry.obsid)
            request = self._by_obsid.get(obsid)
            if request is None:
                visit_of = None
                continue
            seconds = (
                0.0
                if entry.calibration
                else entry.collection_seconds_between(
                    float(entry.begin), float(entry.end)
                )
            )
            sequence = request.target.sequence
            if entry.step is not None and sequence is not None:
                if visit_of == obsid and entry.step != sequence.steps[0].name:
                    # Another step of the visit under way.
                    last = snapshots[-1]
                    snapshots[-1] = _Snapshot(
                        obsid=obsid,
                        seconds=last.seconds + seconds,
                        release=last.release,
                        visit=last.visit,
                    )
                    continue
                visit_of = obsid
                snapshots.append(
                    _Snapshot(
                        obsid=obsid,
                        seconds=seconds,
                        release=float(entry.begin),
                        visit=entry.visit,
                    )
                )
                continue
            visit_of = None
            if seconds > 0.0:
                window = None
                if (
                    entry.collection_begin is not None
                    and entry.collection_end is not None
                    and seconds
                    < snapshot_min_seconds(request.target, self.ctx.step_size)
                    and any(
                        abs(t - float(entry.end)) <= TIME_TOLERANCE_S
                        for t in entry.interruptions
                    )
                ):
                    window = (entry.collection_begin, entry.collection_end)
                snapshots.append(
                    _Snapshot(
                        obsid=obsid,
                        seconds=seconds,
                        release=float(entry.begin),
                        visit=entry.visit,
                        interrupted_window=window,
                        remainder=window is None
                        and self._below_minimum(request, seconds),
                    )
                )
        decoded = self._decode_where_planned(snapshots)
        if decoded.final.owed:
            # A remainder whose full snapshot the timeline no longer takes is
            # left out, as any other snapshot it cannot take.
            owed = decoded.final.owed
            decoded = self._decode_where_planned(
                [s for s in snapshots if not (s.remainder and s.obsid in owed)]
            )
        return decoded

    def _decode_where_planned(self, snapshots: Sequence[_Snapshot]) -> _Decoded:
        """Decode a plan's snapshots, keeping those the timeline takes where
        the plan had them."""
        # Each snapshot where the plan had it, before the plan's next one
        # begins: one the timeline cannot take there is left out, where
        # decoding it at its next fit would push everything after it later;
        # so is one it cannot take at all.
        kept: list[_Snapshot] = []
        states = [self._initial_state()]
        for snapshot, following in pairwise([*snapshots, None]):
            assert snapshot is not None
            state = self._step(states[-1], snapshot)
            if state.cursor == states[-1].cursor:
                continue
            block = state.timeline[state.cursor - 1]
            assert snapshot.release is not None
            before = (
                following.release
                if following is not None and following.release is not None
                else self.ctx.uend
            )
            if float(block.entry.begin) >= max(
                before, snapshot.release + self.ctx.step_size
            ):
                continue
            kept.append(snapshot)
            states.append(state)
        return _Decoded.model_construct(sequence=kept, states=states)

    def _finish_best(self, best: _Decoded) -> Plan:
        """Return the best plan found, or the priority-first plan if better."""
        best_score = self._objective(best.final)
        if self._improves(
            best_score, best.final.timeline, self.initial_score, self._greedy_timeline
        ):
            self.score = best_score
            self._set_unplaced(best.final.remaining)
            timeline = best.final.timeline
            self._kept_priority_plan = False
        else:
            self.score = self.initial_score
            timeline = self._greedy_timeline
            self._kept_priority_plan = True

        return self._finish(timeline)

    def _prefer_filled_priority_plan(self, plan: Plan) -> Plan:
        """Return the priority-first plan with its idle time filled where
        that scores more than the searched plan with its idle time filled.

        :meth:`_finish_best` compares the searched plan with the
        priority-first plan before :meth:`_augment_selected_plan` fills the
        idle time of the one chosen. Filling can add more science to the
        priority-first plan than to a searched plan that scored only a little
        more, so the comparison is repeated here between the two filled
        plans. The priority-first plan is finished, rebuilt around settled
        activities and filled on a copy of the scheduler, from copies of its
        blocks, and replaces the searched plan only with a higher score.
        """
        if self._kept_priority_plan or not plan.entries or not self._by_obsid:
            return plan
        trial = copy(self)
        trial.log = DITLLog()
        trial.score = self.initial_score
        filled = trial._finish(
            [self._copy_for_reconnection(block) for block in self._greedy_timeline]
        )
        filled = trial._refine_settled_plan(filled)
        filled = trial._augment_selected_plan(filled)
        if trial.score <= self.score:
            return plan
        self.score = trial.score
        self.timeline, self.plan = trial.timeline, filled
        self.unplaced = trial.unplaced
        self._kept_priority_plan = True
        self.log.add_events(trial.log.events)
        self._log(
            self.ctx.ustart,
            "Kept the priority-first plan: with its idle time filled it scores "
            "more than the searched plan with its idle time filled",
        )
        return filled

    @staticmethod
    def _science_key(block: _Block) -> tuple[tuple[object, ...], ...]:
        """Identify a retained visit by its collection windows, not its ingress."""
        return tuple(
            (e.obsid, e.collection_begin, e.collection_end, e.visit, e.step)
            for e in block.steps or [block.entry]
        )

    @staticmethod
    def _selected_contract(
        timeline: Sequence[_Block], *, inherited_poses: bool = False
    ) -> Counter[tuple[object, ...]]:
        """Science and settled holds an augmentation must leave unchanged."""
        return Counter(
            (
                e.obsid,
                e.obstype,
                e.step,
                e.calibration,
                e.visit,
                e.end,
                e.collection_begin,
                e.collection_end,
                e.activity_hold_begin,
                e.activity_hold_end,
                None
                if inherited_poses and block.is_activity and block.follows
                else e.ra,
                None
                if inherited_poses and block.is_activity and block.follows
                else e.dec,
                None
                if inherited_poses and block.is_activity and block.follows
                else e.roll,
                None
                if inherited_poses and block.is_activity and block.follows
                else e.spacecraft_attitude,
                e.instrument_name,
                tuple(sorted(e.instrument_modes.items())),
                e.fixed_data_gb,
                e.desaturation,
            )
            for block in timeline
            for e in block.steps or [block.entry]
        )

    def _augment_selected_plan(self, plan: Plan) -> Plan:
        """Fill unused time while preserving every already selected visit/hold.

        A following hold normally inherits a newly inserted observation's
        attitude. Keeping its selected pose instead can leave room for science
        and a return slew before the hold, without delaying the observation
        after it. Treat the selected plan as reserved, then use the ordinary
        priority placement checks for its unused exposure. This is a final,
        deterministic construction pass, separate from the search budget.
        """
        if not plan.entries or not self._by_obsid:
            return plan
        original = list(self.timeline)
        trial, requests = self._placement_trial(original, keep_poses=True)
        if not requests:
            return plan
        trial._place_requests(trial._with_allocated_time(requests))
        return self._consider_placement(trial, plan, original)

    def _refine_settled_plan(self, plan: Plan) -> Plan:
        """Rebuild once where settling released time hidden from the search.

        The earlier search reserves a sliding activity at its latest start.
        Once it settles earlier, a whole visit previously unable to fit may
        become feasible. Keep its settled time and every committed science
        window; inherited holds may follow the newly chosen science as usual.
        """
        if not plan.entries or not self._by_obsid:
            return plan
        reserved = {b.entry.obsid: b.ready for b in self._fixed if b.is_activity}
        if not any(
            b.is_activity and b.ready < reserved.get(b.entry.obsid, b.ready)
            for b in self.timeline
        ):
            return plan
        fixed = {self._science_key(b) for b in self._fixed}
        retained = [
            b for b in self.timeline if b.is_fixed or self._science_key(b) in fixed
        ]
        trial, requests = self._placement_trial(retained, keep_poses=False)
        # Removing future science must not leave an implicit change of pose
        # into a retained hold. Rebuild each ingress from the real predecessor.
        pred = trial._origin
        for block in trial.timeline:
            slew = trial._connect(pred, block, trial._earliest_start(pred))
            if slew is None:
                return plan
            trial._apply_slew(block, slew)
            pred = block
        trial._volumes = trial._ledger.initial_volumes(
            [e for b in trial.timeline for e in b.steps or [b.entry]]
        )
        trial._energy = trial._timeline_energy(trial.timeline)
        trial._place_requests(trial._with_allocated_time(requests))
        return self._consider_placement(trial, plan, retained, inherited_poses=True)

    def _placement_trial(
        self, reserved: Sequence[_Block], *, keep_poses: bool
    ) -> tuple["LocalSearchScheduler", list[_Request]]:
        """Copy a reserved timeline and count its future exposure and budgets."""
        trial = copy(self)
        trial.log = DITLLog()
        trial.timeline = [self._copy_for_reconnection(b) for b in reserved]
        for block in trial.timeline:
            if block.is_activity:
                # Keep settled times. Augmentation reserves a return to the
                # selected pose; reconstruction retains inherited guidance.
                if keep_poses:
                    block.follows = False
                block.activity = None
        trial._resume_from = None
        trial._movable = {}
        trial._rest_of = {}
        trial.unplaced = []
        trial._kept_visits = {}
        trial._kept_visit_windows = {}
        trial._locked_visits = defaultdict(list)
        selected_visits: dict[int, set[int]] = defaultdict(set)
        for block in trial.timeline:
            ends = [
                float(e.collection_end)
                for e in block.steps or [block.entry]
                if not e.calibration and e.collection_end is not None
            ]
            if block.is_fixed or not ends:
                continue
            obsid = int(block.entry.obsid)
            end = max(ends)
            # Future reservations space visits on either side through the
            # locked-visit checks. Treating them as past history would hide
            # unused earlier windows and forbid earlier cadence visits.
            trial._locked_visits[obsid].append((float(block.entry.begin), end))
            if block.entry.visit is not None:
                selected_visits[obsid].add(block.entry.visit)
        trial._volumes = trial._ledger.initial_volumes(
            [e for b in trial.timeline for e in b.steps or [b.entry]]
        )
        trial._energy = trial._timeline_energy(trial.timeline)
        requests = trial._requests()
        for request in requests:
            if request.timed:
                request.visit_candidates = [
                    v
                    for v in request.visit_candidates
                    if v not in selected_visits[int(request.target.obsid)]
                ]
                request.remaining = request.target.per_visit_seconds * len(
                    request.visit_candidates
                )
        shares = program_shares(trial._delivered)
        positive = [r for r in requests if r.wants_more and trial._value(r, shares) > 0]
        return trial, positive

    def _consider_placement(
        self,
        trial: "LocalSearchScheduler",
        plan: Plan,
        retained: Sequence[_Block],
        *,
        inherited_poses: bool = False,
    ) -> Plan:
        """Accept only a better finalized plan with its retained contracts intact."""
        # Charging and settling can reconnect blocks too. Validate the plan
        # execution will receive, rather than an intermediate placement.
        trial._finish(trial.timeline)
        fixed = {self._science_key(b) for b in self._fixed}
        science = [
            b
            for b in trial.timeline
            if not b.is_fixed and self._science_key(b) not in fixed
        ]
        score = trial._timeline_score(science)
        if score <= self.score:
            return plan
        before = self._selected_contract(retained, inherited_poses=inherited_poses)
        after = self._selected_contract(trial.timeline, inherited_poses=inherited_poses)
        if before - after:
            return plan
        volumes = trial._ledger.initial_volumes(
            [e for b in trial.timeline for e in b.steps or [b.entry]]
        )
        if not trial._ledger.fits_all(volumes, []):
            return plan
        if not trial._within_level(trial._timeline_energy(trial.timeline)):
            return plan
        forecast = trial._momentum
        if (
            forecast is not None
            and forecast.capacity_n_m_s is not None
            and forecast.first_crossing(
                trial.timeline, forecast.capacity_n_m_s, demand=True
            )
            is not None
        ):
            return plan
        self.score = trial._timeline_score(science, freeze_merits=True)
        remaining = dict(self._initial_remaining)
        for block in science:
            obsid = int(block.entry.obsid)
            remaining[obsid] -= _collection_seconds(block)
        self._set_unplaced(remaining)
        self.log.add_events(trial.log.events)
        message = (
            "Rebuilt science around settled activities; retained windows and holds "
            "are unchanged, with inherited attitudes following the new science"
            if inherited_poses
            else f"Filled idle time with {sum((after - before).values())} additional "
            "entries; selected science and settled holds are unchanged"
        )
        self._log(self.ctx.ustart, message)
        self.timeline, self.plan = trial.timeline, trial.plan
        return self.plan

    # ── Objective ────────────────────────────────────────────────────────

    @staticmethod
    def _objective(state: _State) -> float:
        """The state's score, or minus infinity for a plan that is not valid
        because a remainder's full snapshot never followed."""
        return -math.inf if state.owed else state.score

    def _improves(
        self,
        score: float,
        timeline: Sequence[_Block],
        incumbent_score: float,
        incumbent: Sequence[_Block],
        *,
        accept_equal_timing: bool = False,
    ) -> bool:
        """Prefer more value, then earlier science, retaining an exact tie.

        Postponing equal-valued science can lose it at a rolling commitment
        boundary. Complete timing ties may reproduce a solver hint; the
        search's best plan retains its incumbent on a complete tie.
        A lower primary score is never accepted by this comparison.
        """
        if score < incumbent_score:
            return False
        if score > incumbent_score:
            return True
        early = (
            self._deadline_earliness(timeline),
            self._frontloaded_science(timeline),
        )
        previous = (
            self._deadline_earliness(incumbent),
            self._frontloaded_science(incumbent),
        )
        return early > previous or (accept_equal_timing and early == previous)

    def _deadline_earliness(self, timeline: Sequence[_Block]) -> float:
        """Prefer earlier windowed science only after primary value ties."""
        total = 0.0
        for block in timeline:
            if block.is_fixed or block.entry.collection_begin is None:
                continue
            request = self._by_obsid.get(int(block.entry.obsid))
            if request is None:
                continue
            if request.timed and request.visit != block.entry.visit:
                request = request.model_copy(update={"visit": block.entry.visit})
            deadline = request.deadline
            if deadline is None:
                continue
            opens = max(self.ctx.ustart, request.earliest_start or self.ctx.ustart)
            available = deadline - opens
            if available <= 0:
                continue
            delay = max(0.0, float(block.entry.collection_begin) - opens)
            total += (
                float(request.target.merit)
                * _collection_seconds(block)
                * (1.0 - min(1.0, delay / available))
            )
        return total

    def _frontloaded_science(self, timeline: Sequence[_Block]) -> float:
        """Integral of fixed-merit science delivered before the horizon ends."""
        total = 0.0
        for block in timeline:
            if block.is_fixed:
                continue
            request = self._by_obsid.get(int(block.entry.obsid))
            merit = float(
                request.target.merit if request is not None else block.entry.merit
            )
            for entry in block.steps or [block.entry]:
                if entry.calibration:
                    continue
                begin, end = entry.collection_interval_between(
                    float(entry.begin), float(entry.end)
                )
                total += merit * (end - begin) * (self.ctx.uend - (begin + end) * 0.5)
        return total

    def _timeline_score(
        self,
        science: Sequence[_Block],
        *,
        freeze_merits: bool = False,
    ) -> float:
        """Score a priority-first timeline's science blocks, in time order."""
        total = 0.0
        science = sorted(
            (b for b in science if int(b.entry.obsid) in self._by_obsid),
            key=lambda b: float(b.entry.begin),
        )
        retained = sorted(self._fixed, key=lambda block: block.end)
        cursor = 0
        programs = dict(self._delivered)
        left = dict(self._initial_allocated)
        for block in science:
            request = self._by_obsid[int(block.entry.obsid)]
            before = float(block.entry.begin)
            while cursor < len(retained) and retained[cursor].end <= before:
                self._add_program_collection(programs, [retained[cursor]], before)
                cursor += 1
            value = self._value(request, program_shares(programs), block.entry)
            total += self._scored(
                left, request, block, value, freeze_merits=freeze_merits
            )
            self._add_program_collection(programs, [block], block.end)
        return total

    def _scored(
        self,
        left: dict[tuple[int, int], float],
        request: _Request,
        block: _Block,
        value: float,
        *,
        freeze_merits: bool = False,
    ) -> float:
        """Return a snapshot's contribution to the score.

        Its seconds, up to what is left of the allocated time of the span its
        collection starts in, are worth ``_allocated_factor`` more, and use up
        that time in ``left``.
        """
        scale = self._allocation_scale(left, request, block)
        value = MeritBreakdown.allocated_value(value, scale)
        if freeze_merits:
            for entry in [block.entry, *block.steps]:
                entry.merit = value
        return self._contribution(request, block, value)

    def _allocation_scale(
        self, left: dict[tuple[int, int], float], request: _Request, block: _Block
    ) -> float:
        """What a snapshot's value is multiplied by for the allocated time
        it uses: ``_allocated_factor`` over the part of its seconds that what
        is left of the allocated time of the span its collection starts in
        covers, which it uses up in ``left``; 1 where none does."""
        entry = block.entry
        seconds = _collection_seconds(block)
        span = self._span_of(int(entry.obsid), entry.collection_begin)
        counted = min(seconds, left.get(span, 0.0)) if span is not None else 0.0
        if counted <= 0.0 or span is None or seconds <= 0.0:
            return 1.0
        left[span] -= counted
        return 1.0 + (self._allocated_factor - 1.0) * counted / seconds

    def _span_of(
        self, obsid: int, collection_begin: float | None
    ) -> tuple[int, int] | None:
        """The span of allocated time a collection starting then falls in."""
        if self.allocated is None or collection_begin is None:
            return None
        for n, span in enumerate(self.allocated.get(obsid, [])):
            if span.begin <= collection_begin < span.end:
                return obsid, n
        return None

    def _contribution(self, request: _Request, block: _Block, value: float) -> float:
        """Return a snapshot's merit-weighted science, discounted for lateness.

        ``value`` is the value of a snapshot of the request where it is
        placed (see :meth:`_value`).
        """
        entry = block.entry
        # A request's selected visit is mutable placement state. Historical
        # blocks must use their own window, not whichever visit was tried last.
        if request.timed and request.visit != entry.visit:
            request = request.model_copy(update={"visit": entry.visit})
        worth = value * _collection_seconds(block)
        deadline = request.deadline
        if deadline is None or self.earliness_weight == 0.0:
            return worth
        # Lateness counts from when the request could first start.
        opens = max(self.ctx.ustart, request.earliest_start or self.ctx.ustart)
        available = deadline - opens
        if available <= 0.0 or entry.collection_begin is None:
            return worth
        delay = max(0.0, float(entry.collection_begin) - opens)
        return worth * (1.0 - self.earliness_weight * min(1.0, delay / available))

    def _set_unplaced(self, remaining: Mapping[int, float]) -> None:
        self.unplaced = [
            request.target
            for obsid, request in self._by_obsid.items()
            if _wants_more(request, remaining[obsid], self._initial_remaining[obsid])
        ]

    # ── Decoding ─────────────────────────────────────────────────────────

    @staticmethod
    def _copy_block(block: _Block) -> _Block:
        """Copy a block and its plan entry, so the copy can be changed alone."""
        return block.model_copy(update={"entry": block.entry.model_copy()})

    def _initial_state(self) -> _State:
        return _State.model_construct(
            timeline=list(self._fixed),
            cursor=0,
            remaining=dict(self._initial_remaining),
            score=0.0,
            programs=dict(self._delivered),
            categories=dict(self._initial_categories),
            groups=dict(self._initial_groups),
            last_visit=dict(self._initial_last_visit),
            last_visit_window=dict(self._initial_last_visit_window),
            volumes=self._initial_volumes,
            energy=self._initial_energy,
            allocated_left=dict(self._initial_allocated),
        )

    def _decode(self, sequence: list[_Snapshot]) -> _Decoded:
        """Decode a whole sequence from the start."""
        states = [self._initial_state()]
        for snapshot in sequence:
            states.append(self._step(states[-1], snapshot))
        return _Decoded.model_construct(sequence=sequence, states=states)

    def _step(self, state: _State, snapshot: _Snapshot) -> _State:
        """Place the next snapshot at its earliest fit after the cursor.

        Returns ``state`` unchanged if the snapshot does not fit.
        """
        obsid = snapshot.obsid
        request = self._by_obsid[obsid]
        fragment = (
            snapshot.interrupted_window is not None
            and snapshot.release is not None
            and 0
            < snapshot.seconds
            < snapshot_min_seconds(request.target, self.ctx.step_size)
            and not request.timed
            and not request.whole
            and request.target.sequence is None
            and request.category.interruptible
        )
        if fragment:
            # Dispatch retains useful science cut short by an interruption.
            # Recheck only that original interval; ordinary proposals retain
            # the request's minimum and never inherit this local exception.
            request = request.model_copy()
        remaining = state.remaining[obsid]
        exposure = self._initial_remaining[obsid]
        if not _wants_more(request, remaining, exposure):
            return state

        # _fit_in_gap sizes the snapshot from the request's remaining exposure.
        request.remaining = min(remaining, snapshot.seconds)
        request.placed_before = remaining < exposure or fragment or snapshot.remainder
        request.budget_left = self._budget_left_in(
            request, state.categories, state.groups
        )
        if (
            request.budget_left is not None
            and request.budget_left < request.budget_takes
        ):
            return state
        not_before = snapshot.release
        last = state.last_visit.get(obsid)
        if request.cadence is not None and last is not None:
            due = last + request.cadence
            not_before = due if not_before is None else max(not_before, due)
        if request.timed:
            # The next window still open where the decoding has got to.
            cursor_time = (
                state.timeline[state.cursor - 1].end
                if state.cursor > 0
                else self.ctx.ustart
            )
            if snapshot.visit is None:
                visit = request.next_visit(
                    last,
                    max(cursor_time, not_before or cursor_time),
                    after_visit=state.last_visit_window.get(obsid),
                )
            else:
                admissible = request.open_visits(
                    last,
                    max(cursor_time, not_before or cursor_time),
                    after_visit=state.last_visit_window.get(obsid),
                )
                visit = snapshot.visit if snapshot.visit in admissible else None
            request.select_visit(visit, self.ctx)
            if request.visit is None:
                return state

        timeline = state.timeline
        for index in range(state.cursor, len(timeline) + 1):
            pred = timeline[index - 1] if index > 0 else self._origin
            succ = timeline[index] if index < len(timeline) else None
            fit = self._fit_in_gap(
                request, pred, succ, not_before, beyond=timeline[index + 1 :]
            )
            if fit is None:
                continue
            # Only where the battery stays above its planning level, charging
            # first in the gap if that is what it takes.
            charged = self._fit_within_battery(
                request, pred, succ, not_before, fit, timeline, index
            )
            if charged is None:
                continue
            block, slew, succ_slew = charged
            if fragment:
                window = snapshot.interrupted_window
                assert window is not None
                begin, end = block.entry.collection_begin, block.entry.collection_end
                if (
                    begin is None
                    or end is None
                    or abs(begin - window[0]) > TIME_TOLERANCE_S
                    or abs(end - window[1]) > TIME_TOLERANCE_S
                ):
                    continue
                block.entry.record_interruption(block.end)
            # And only where the recorder has room for it; later gaps may be
            # after a contact that makes room.
            additions = [
                *self._block_additions(block),
                *self._following_data_changes(block, timeline[index:], succ_slew),
            ]
            if not self._ledger.fits_all(state.volumes, additions):
                continue

            # Put the snapshot in place, reconnecting the fixed block after
            # it, with the chain it leads where it follows.
            self._apply_slew(block, slew)
            placed = [*timeline[:index], block]
            if succ is not None:
                assert succ_slew is not None
                placed.extend(self._reconnected(block, timeline[index:], succ_slew))

            # Freeze the value the snapshot has here onto its entry, with the
            # allocation's share, as the priority-first scheduler does: a
            # Target of Opportunity must beat it to interrupt the observation.
            programs = dict(state.programs)
            self._add_program_collection(
                programs, timeline[state.cursor : index], float(block.entry.begin)
            )
            value = self._value(request, program_shares(programs), block.entry)
            allocated_left = dict(state.allocated_left)
            scale = self._allocation_scale(allocated_left, request, block)
            value = MeritBreakdown.allocated_value(value, scale)
            for entry in [block.entry, *block.steps]:
                entry.merit = value
            score = state.score + self._contribution(request, block, value)

            left = dict(state.remaining)
            left[obsid] = remaining - _collection_seconds(block)
            self._add_program_collection(programs, [block], block.end)
            categories = dict(state.categories)
            name = request.category.name
            categories[name] = categories.get(name, 0.0) + _collection_seconds(block)
            groups = dict(state.groups)
            if request.group is not None:
                groups[request.group.name] = groups.get(
                    request.group.name, 0.0
                ) + _collection_seconds(block)
            last_visit = state.last_visit
            last_visit_window = state.last_visit_window
            if (
                request.cadence is not None or request.timed
            ) and block.entry.collection_end is not None:
                last_visit = {**last_visit, obsid: float(block.entry.collection_end)}
                if block.entry.visit is not None:
                    last_visit_window = {**last_visit_window, obsid: block.entry.visit}
            owed = state.owed
            if snapshot.remainder or obsid in owed:
                full = _collection_seconds(block) >= snapshot_min_seconds(
                    request.target, self.ctx.step_size
                )
                if full:
                    owed = owed - {obsid}
                elif remaining >= exposure:
                    # Nothing of the request is placed before this remainder.
                    owed = owed | {obsid}
            return _State.model_construct(
                timeline=placed,
                cursor=index + 1,
                remaining=left,
                score=score,
                programs=programs,
                categories=categories,
                groups=groups,
                last_visit=last_visit,
                last_visit_window=last_visit_window,
                volumes=self._ledger.add_all(state.volumes, additions),
                energy=self._charged_energy(placed),
                allocated_left=allocated_left,
                owed=owed,
            )
        return state

    def _same_state(self, a: _State, b: _State) -> bool:
        """Return whether decoding continues identically from two states.

        Equal remaining exposure means equal program totals, so the program
        shares, and with them every later snapshot's value, agree too. Scores
        and recorder histories must match exactly: rebasing cumulative values
        can change an unchanged plan through floating-point cancellation.
        """
        if (
            a.score != b.score
            or a.remaining != b.remaining
            or a.volumes != b.volumes
            or a.last_visit != b.last_visit
            or a.last_visit_window != b.last_visit_window
            or a.allocated_left != b.allocated_left
            or a.owed != b.owed
            or len(a.timeline) - a.cursor != len(b.timeline) - b.cursor
        ):
            return False
        if self._battery.active and a.energy != b.energy:
            return False
        if a.cursor == 0 or b.cursor == 0:
            return a.cursor == b.cursor
        last_a, last_b = a.timeline[a.cursor - 1], b.timeline[b.cursor - 1]
        return last_a is last_b or (
            last_a.entry.obsid == last_b.entry.obsid
            and last_a.entry.begin == last_b.entry.begin
            and last_a.end == last_b.end
            and last_a.attitude_out == last_b.attitude_out
        )

    def _redecode(
        self,
        current: _Decoded,
        sequence: list[_Snapshot],
        first: int,
        last: int,
        shift: int,
    ) -> _Decoded:
        """Decode a changed sequence, reusing the current decoding where it agrees.

        Positions before ``first`` are unchanged. After ``last``, position ``k``
        holds what the current sequence holds at ``k - shift``; once the states
        there agree, the rest of the current decoding is reused.
        """
        states = current.states[: first + 1]
        for k in range(first, len(sequence)):
            if k > last:
                old = k - shift
                previous = current.states[old]
                if self._same_state(states[-1], previous):
                    return self._splice(current, sequence, states, old)
            states.append(self._step(states[-1], sequence[k]))
        return _Decoded.model_construct(sequence=sequence, states=states)

    def _splice(
        self,
        current: _Decoded,
        sequence: list[_Snapshot],
        states: list[_State],
        old: int,
    ) -> _Decoded:
        """Reuse a suffix after its exact score/resource state was reached."""
        here = states[-1]
        there = current.states[old]
        prefix = here.timeline[: here.cursor]
        offset = here.cursor - there.cursor
        for later in current.states[old + 1 :]:
            # Keep cumulative values unchanged. Even adding and subtracting
            # the same prefix can introduce a rounding difference.
            states.append(
                _State.model_construct(
                    timeline=[*prefix, *later.timeline[there.cursor :]],
                    cursor=later.cursor + offset,
                    remaining=later.remaining,
                    score=later.score,
                    programs=later.programs,
                    categories=later.categories,
                    groups=later.groups,
                    last_visit=later.last_visit,
                    last_visit_window=later.last_visit_window,
                    volumes=later.volumes,
                    energy=self._charged_energy(
                        [*prefix, *later.timeline[there.cursor :]]
                    ),
                    allocated_left=later.allocated_left,
                    owed=later.owed,
                )
            )
        return _Decoded.model_construct(sequence=sequence, states=states)

    # ── Search ───────────────────────────────────────────────────────────

    def _search(self, start: _Decoded) -> _Decoded:
        """Late-acceptance hill climbing over the snapshot sequence."""
        rng = random.Random(self.seed)
        current = best = start
        current_score = best_score = self._objective(start.final)
        history = [current_score] * self.history_length
        deadline = time.perf_counter() + self.time_limit
        self.iterations = self.accepted = 0
        evaluated = 0

        while time.perf_counter() < deadline and (
            self.max_iterations is None or self.iterations < self.max_iterations
        ):
            move = self._random_move(current, rng)
            self.iterations += 1
            if move is None:
                continue
            slot = evaluated % self.history_length
            evaluated += 1
            candidate = self._redecode(current, *move)
            score = self._objective(candidate.final)
            if score >= current_score or score >= history[slot]:
                current, current_score = candidate, score
                self.accepted += 1
                if self._improves(
                    score, candidate.final.timeline, best_score, best.final.timeline
                ):
                    best, best_score = candidate, score
            history[slot] = current_score
        self.search_iterations.append(self.iterations)
        if self.time_limit == 0 or self.max_iterations == 0:
            ending = "disabled"
        elif self.max_iterations is not None and self.iterations >= self.max_iterations:
            ending = "iteration budget"
        else:
            ending = "wall clock"
        self.search_limits.append(ending)
        return best

    def _window_insertion(
        self, current: _Decoded, rng: random.Random
    ) -> tuple[list[_Snapshot], int, int, int] | None:
        """Propose one missing visit before its deadline is crossed.

        This consumes one ordinary search trial; the exact decoder still checks
        ingress, collection, resources and the suffix displaced by the visit.
        """
        missing = [
            window
            for window in self._pending_windows(current)
            if window.visit is None
            or not any(
                int(block.entry.obsid) == window.obsid
                and block.entry.visit == window.visit
                for block in current.final.timeline
            )
        ]
        if not missing:
            return None
        window = rng.choice(missing)
        crossing = len(current.sequence)
        for index, (before, after) in enumerate(
            zip(current.states[:-1], current.states[1:], strict=True)
        ):
            if (
                after.cursor > before.cursor
                and after.timeline[after.cursor - 1].end > window.deadline
            ):
                crossing = index
                break
        # A slow ingress can span several preceding snapshots. Restricting
        # insertion to the deadline's neighbours cannot discover that legal
        # placement; let the ordinary trial explore any earlier position.
        at = rng.randrange(crossing + 1)
        added = self._released(window.obsid).model_copy(update={"visit": window.visit})
        return [*current.sequence[:at], added, *current.sequence[at:]], at, at, 1

    def _random_move(
        self, current: _Decoded, rng: random.Random
    ) -> tuple[list[_Snapshot], int, int, int] | None:
        """Return a changed sequence and the span it changed, or None.

        The span is as :meth:`_redecode` takes it: the first and last changed
        positions, and how far the positions after it shifted.
        """
        sequence = current.sequence
        size = len(sequence)
        kind = rng.random()

        if kind < _INSERT_BELOW:
            # Spend half the insertion trials before a missing window's deadline,
            # rather than proposing a time after that visit has already closed.
            if kind < _INSERT_BELOW / 2:
                insertion = self._window_insertion(current, rng)
                if insertion is not None:
                    return insertion
            # Insert a full-length snapshot of a request with exposure left.
            open_requests = self._open_requests(current)
            if not open_requests:
                return None
            obsid = rng.choice(open_requests)
            at = rng.randint(0, size)
            added = self._released(obsid)
            return [*sequence[:at], added, *sequence[at:]], at, at, 1
        if size == 0:
            return None

        if kind < _REPLACE_BELOW:
            # Replace a snapshot with a full-length one of another request
            # with exposure left. Removing a snapshot can free time that only
            # a different target can use, as when the spacecraft waits on a
            # hidden target to observe it the moment it rises. Inserting
            # first then makes that snapshot late, pushing everything after
            # it later, and removing first loses science, so neither change
            # is kept on its own. Snapshots that idle time comes before are
            # the ones worth replacing, so they are picked more often.
            weights = [idle + self.ctx.step_size for idle in self._idle_before(current)]
            at = rng.choices(range(size), weights=weights)[0]
            others = [
                obsid
                for obsid in self._open_requests(current)
                if obsid != sequence[at].obsid
            ]
            if not others:
                return None
            changed = list(sequence)
            changed[at] = self._released(rng.choice(others))
            return changed, at, at, 0

        if kind < _RELEASE_BELOW:
            # Release a snapshot from its earlier time and length.
            at = rng.randrange(size)
            if sequence[at] == self._released(sequence[at].obsid):
                return None
            changed = list(sequence)
            changed[at] = self._released(sequence[at].obsid)
            return changed, at, at, 0

        if kind < _REMOVE_BELOW:
            # Remove a snapshot.
            at = rng.randrange(size)
            return [*sequence[:at], *sequence[at + 1 :]], at, at - 1, -1

        # Swap two nearby snapshots, or move one a few positions.
        i = rng.randrange(size)
        offset = rng.randint(-self.neighborhood, self.neighborhood)
        j = min(size - 1, max(0, i + offset))
        if i == j:
            return None
        lo, hi = min(i, j), max(i, j)
        changed = list(sequence)
        if kind < _SWAP_BELOW:
            changed[i], changed[j] = changed[j], changed[i]
        else:
            changed.insert(j, changed.pop(i))
        # Reordered snapshots no longer keep their earlier times.
        for k in range(lo, hi + 1):
            changed[k] = self._released(changed[k].obsid)
        return changed, lo, hi, 0

    def _open_requests(self, current: _Decoded) -> list[int]:
        """Exposure left whose collection deadline can still be met.

        A request may move before the current plan's end, but never before
        this horizon starts. Expired requests must not spend insertion or
        replacement trials that could explore feasible science instead.
        """
        return [
            obsid
            for obsid, request in self._by_obsid.items()
            if (
                request.target.deadline is None
                or request.target.deadline >= self.ctx.ustart
            )
            and _wants_more(
                request, current.final.remaining[obsid], self._initial_remaining[obsid]
            )
        ]

    def _pending_windows(self, decoded: _Decoded) -> list[_PendingWindow]:
        """Missing windows with exposure left, in deterministic deadline order."""
        windows = []
        for obsid in self._open_requests(decoded):
            request = self._by_obsid[obsid]
            target = request.target
            if request.timed:
                for visit in request.visit_candidates:
                    window = target.visit_windows[visit]
                    if (
                        window.start < self.ctx.uend
                        and window.deadline >= self.ctx.ustart
                    ):
                        windows.append(
                            _PendingWindow(
                                obsid=obsid,
                                visit=visit,
                                opens=window.start,
                                deadline=window.deadline,
                            )
                        )
            elif target.deadline is not None and target.deadline >= self.ctx.ustart:
                opens = target.earliest_start
                windows.append(
                    _PendingWindow(
                        obsid=obsid,
                        visit=None,
                        opens=self.ctx.ustart if opens is None else opens,
                        deadline=target.deadline,
                    )
                )
        return sorted(
            windows,
            key=lambda w: (w.deadline, w.obsid, -1 if w.visit is None else w.visit),
        )

    def _normalized_placements(self, decoded: _Decoded) -> _Decoded:
        """Retain only actual placements, released where exact decoding put them."""
        snapshots = []
        # Leading snapshots that were placed and are already as normalized;
        # the count stops at the first one that was dropped or changes.
        unchanged = 0
        leading = True
        for snapshot, before, after in zip(
            decoded.sequence, decoded.states[:-1], decoded.states[1:], strict=True
        ):
            if after.cursor <= before.cursor:
                leading = False
                continue
            block = after.timeline[after.cursor - 1]
            normalized = _Snapshot(
                obsid=int(block.entry.obsid),
                seconds=_collection_seconds(block),
                release=float(block.entry.begin),
                visit=block.entry.visit,
                interrupted_window=snapshot.interrupted_window,
                remainder=snapshot.remainder,
            )
            leading = leading and normalized == snapshot
            if leading:
                unchanged += 1
            snapshots.append(normalized)
        # The states up to the first snapshot that changes are those already
        # decoded; decoding goes on from there.
        states = decoded.states[: unchanged + 1]
        for snapshot in snapshots[unchanged:]:
            states.append(self._step(states[-1], snapshot))
        return _Decoded.model_construct(sequence=snapshots, states=states)

    def _repair_window(self, decoded: _Decoded) -> _Decoded:
        """Recover one timed visit, retrying it if a rebuild loses it.

        A long snapshot may fill a plan while a short visit must precede it
        to meet its window. Try that insertion, or one position earlier, using
        the full exact decoder and its resource/commitment checks. Keep only
        a strict objective gain. Search budgets and original native scores
        remain separate. Later momentum passes may restore the same visit
        after rebuilding around support, without expanding recovery to other
        windows after its first success.
        """
        windows = self._pending_windows(decoded)
        recovered = self._recovered_window
        if recovered is not None:
            if any(
                int(block.entry.obsid) == recovered.obsid
                and block.entry.visit == recovered.visit
                for block in decoded.final.timeline
            ):
                return decoded
            windows = [
                window
                for window in windows
                if (window.obsid, window.visit) == (recovered.obsid, recovered.visit)
            ]
        old_score = self._objective(decoded.final)
        for window in windows:
            if window.visit is not None and any(
                int(block.entry.obsid) == window.obsid
                and block.entry.visit == window.visit
                for block in decoded.final.timeline
            ):
                continue
            crossing = len(decoded.sequence)
            for index, (before, after) in enumerate(
                zip(decoded.states[:-1], decoded.states[1:], strict=True)
            ):
                if (
                    after.cursor > before.cursor
                    and after.timeline[after.cursor - 1].end > window.deadline
                ):
                    crossing = index
                    break
            for position in sorted({crossing, max(0, crossing - 1)}):
                # The window bounds collection, not the ingress slew. Pin the
                # intended visit while the exact decoder times its slew/setup.
                added = self._released(window.obsid).model_copy(
                    update={"visit": window.visit}
                )
                sequence = [
                    *decoded.sequence[:position],
                    added,
                    *decoded.sequence[position:],
                ]
                candidate = self._redecode(decoded, sequence, position, position, 1)
                before, after = candidate.states[position : position + 2]
                if after.cursor <= before.cursor:
                    continue
                placed = after.timeline[after.cursor - 1]
                if placed.entry.visit != window.visit:
                    continue
                candidate = self._normalized_placements(candidate)
                if window.visit is not None and not any(
                    int(block.entry.obsid) == window.obsid
                    and block.entry.visit == window.visit
                    for block in candidate.final.timeline
                ):
                    continue
                score = self._objective(candidate.final)
                if score > old_score:
                    self._window_repaired = True
                    self._recovered_window = window
                    self._log(
                        float(placed.entry.begin),
                        f"Recovered request {window.obsid} before its deadline; "
                        f"exact planned value increases by {score - old_score:.6f}",
                        window.obsid,
                    )
                    return candidate
        return decoded

    def _idle_before(self, current: _Decoded) -> list[float]:
        """Return, for each snapshot in the sequence, the idle seconds before it.

        That is the time from the end of the block before it to the start of
        its slew; zero for a snapshot that did not fit.
        """
        idle = []
        for before, after in zip(current.states, current.states[1:]):
            if after.cursor == before.cursor:
                # Not placed: _step returned the state unchanged.
                idle.append(0.0)
                continue
            block = after.timeline[after.cursor - 1]
            pred = (
                after.timeline[after.cursor - 2] if after.cursor > 1 else self._origin
            )
            start = pred.end if pred is not None else self.ctx.ustart
            idle.append(max(0.0, float(block.entry.begin) - start))
        return idle

    def _released(self, obsid: int) -> _Snapshot:
        """Return a full-length snapshot of ``obsid`` with no release time."""
        return _Snapshot(
            obsid=obsid, seconds=float(self._by_obsid[obsid].target.ss_max)
        )
