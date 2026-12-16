"""Priority-first construction scheduler.

:class:`PriorityScheduler` reserves ground contacts first, then takes requests
in priority order and places each snapshot in the earliest slot that still fits,
without moving anything already placed. It is fast and deterministic, and its
plans are traceable to the priority order. It is myopic: an early placement can
block a better packing.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from enum import Enum, auto
from math import ceil
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from ..common import ACSMode, ObsType, unixtime2date
from ..common.numerics import ROLL_TOLERANCE_DEG, TIME_TOLERANCE_S
from ..common.vector import quaternion_attitude_delta
from ..config import MissionConfig
from ..config.acs import scheduled_slew_time
from ..config.observation_categories import ObservationCategory
from ..config.observation_groups import ObservationGroup, group_start_wait
from ..config.observation_timing import ObservationTiming
from ..config.solar_panel import SolarArrayDriveState
from ..ditl.ditl_log import DITLLog
from ..ditl.plan_validator import entry_obstype
from ..simulation.coverage import StationCoverage
from ..simulation.passes import Pass
from ..simulation.slew import Slew
from ..targets import (
    DESATURATION_OBSID,
    Plan,
    PlanEntry,
    Pointing,
    ScheduledActivity,
    assign_obsids,
)
from ..targets.activity import CHARGE_OBSID, DUMP_WAIT_OBSID, uses_instrument
from ..targets.merit import MeritBreakdown, MeritModel
from ..targets.plan_entry import snapshot_min_seconds
from .allocator import AllocatedTime
from .battery import MIN_CHARGE_SECONDS, Addition, Additions, Angles, BatteryLedger
from .context import Attitude, SchedulingContext, science_rest
from .momentum import MomentumForecast, SpanCache
from .recorder import RecorderAmount, RecorderLedgers, combine_amounts

TrackingProfile = list[tuple[float, float, float]]


_CHARGE_ENERGY_TOLERANCE_WH = 1e-9


_MAX_DUMPS = 50
"""How many thruster dumps a plan reserves at most."""


class ActivitySchedulingError(ValueError):
    """A mandatory activity has no safe, reachable reservation in this plan."""

    def __init__(self, activity: ScheduledActivity, reason: str) -> None:
        self.activity = activity
        self.reason = reason
        super().__init__(
            f"Mandatory activity {activity.name} ({activity.obsid}) cannot be reserved "
            f"from {unixtime2date(activity.begin)} to its latest start "
            f"{unixtime2date(activity.latest_start)}: {reason}"
        )


class _Verdict(Enum):
    """Outcome of checking one slew into a timeline block."""

    OK = auto()
    SLEW_NOT_ALLOWED = auto()
    """The slew itself cannot start then; another start time may work."""
    WAIT_NOT_ALLOWED = auto()
    """The wait at the block's attitude fails; earlier starts only lengthen it."""


class _Block(BaseModel):
    """One commanded activity on the timeline, with the slew that reaches it."""

    entry: PlanEntry
    attitude_in: Attitude
    attitude_out: Attitude
    ready: float
    """When the activity needs its attitude: collection setup, or contact start."""
    end: float
    slew: Slew | None = None
    gspass: Pass | None = None
    steps: list[PlanEntry] = Field(default_factory=list)
    """For a sequence visit, the entries of its steps in order, the first
    reached by the block's slew; empty for anything else."""
    step_slews: list[Slew | None] = Field(default_factory=list)
    """The slew into each step: the block's own for the first, the slew
    between pointings for a later step, None where it stays put."""
    follows: bool = False
    """Whether the block holds the attitude of whatever precedes it, as a
    scheduled activity does: it is reached by no slew, its attitude is set
    again whenever the block before it changes, and the block after it is
    then re-slewed from it."""
    activity: ScheduledActivity | None = None
    """The activity a block that may begin late holds: one with a slide
    window, or one due while another activity is under way. Reserved at
    ``latest_ready``, it settles to follow whatever is placed before it, at
    the activity's start at the earliest (see :meth:`PriorityScheduler._settle_block`)."""
    latest_ready: float | None = None
    """Where such a block was reserved: the latest it may begin."""

    @property
    def is_visit(self) -> bool:
        return bool(self.steps)

    @property
    def is_pass(self) -> bool:
        return self.gspass is not None

    @property
    def is_charge(self) -> bool:
        return entry_obstype(self.entry) == ObsType.CHARGE

    @property
    def is_activity(self) -> bool:
        return entry_obstype(self.entry) == ObsType.ACTIVITY

    @property
    def is_fixed(self) -> bool:
        """A pass, a charge or an activity: not science, never moved."""
        return self.is_pass or self.is_charge or self.is_activity

    @property
    def slew_start(self) -> float:
        assert self.slew is not None
        return float(self.slew.slewstart)

    @property
    def arrival(self) -> float:
        assert self.slew is not None
        return float(self.slew.slewend)


class StartState(BaseModel):
    """Where the spacecraft is when a plan takes over part-way through a run.

    Attributes:
        time: First time (Unix seconds) a new activity may start; the scheduler
            rounds it up to a simulation step.
        attitude: Body attitude the spacecraft holds from ``time`` until the
            first planned slew.
    """

    model_config = ConfigDict(frozen=True)

    time: float
    attitude: Attitude
    instrument_last_used: dict[str, float] = Field(default_factory=dict)
    """When each instrument last observed before ``time``, in Unix seconds,
    by name; an instrument that has not observed in the run is absent."""


class _Request(BaseModel):
    """A target being planned, with its remaining exposure."""

    target: Pointing
    merit: MeritBreakdown
    """Merit at the start of the horizon."""
    remaining: float
    windows: list[tuple[float, float]] = Field(default_factory=list)
    category: ObservationCategory
    steady_value: float = 0.0
    """Value of a snapshot apart from the completion deficit, which depends
    on what the plan has collected before it. For allocated time it includes
    the allocation's factor."""
    value_factor: float = 1.0
    """Factor on the completion deficit's value: the allocation's, for
    allocated time, as on the rest of its value."""
    span: tuple[float, float] | None = None
    """The span of allocated time the request is for, if it is for one."""
    whole: bool = False
    """Whether the exposure is placed as one snapshot or not at all: allocated
    time that took the rest of the target's exposure, so that none of it is
    left too short to plan."""
    cadence: float | None = None
    """Seconds a visit waits after the target's last one, when cadence counts."""
    visit_candidates: list[int] = Field(default_factory=list)
    """For a target with visit windows, the windows a visit may still be
    placed in, in order: not visited, not committed, and not yet closed."""
    skipped: set[int] = Field(default_factory=set)
    """Visit windows no placement could meet."""
    visit: int | None = None
    """The visit window the snapshot being placed is for."""
    placed_before: bool = False
    """Whether the plan has placed a snapshot of the target already: its
    remainder may then be shorter than ``ss_min``, as a target that has
    collected anything finishes with one in dispatch."""
    step: float = 0.0
    """The step the plan is built at: a remainder shorter than it is
    rounding, not a snapshot."""
    budget_left: float | None = None
    """Science the target's category and group may still collect within
    their time budgets, as the plan stands; None without a budget."""
    group: ObservationGroup | None = None
    """The observation group the target belongs to, if any: its window
    narrows the request's, its budget caps it, and it may prefer its
    targets one after another."""

    @property
    def budget_takes(self) -> float:
        """The least a placement must be able to collect within the
        category's budget: a visit of a sequence whole, else the minimum
        snapshot."""
        sequence = self.target.sequence
        if sequence is not None:
            return float(sequence.science_seconds)
        return self.minimum_snapshot

    @property
    def minimum_snapshot(self) -> float:
        """The least a snapshot of the request may collect now: ``ss_min``,
        or what remains where that is less and a snapshot has been placed,
        or the target has collected, before (see :func:`snapshot_min_seconds`)."""
        least = float(snapshot_min_seconds(self.target, self.step))
        if self.placed_before and self.remaining >= self.step:
            least = min(least, self.remaining)
        return least

    @property
    def short_remainder(self) -> bool:
        """Whether what remains is shorter than ``ss_min`` and may still be
        placed, because a snapshot of the target has been placed or it has
        collected before. Such a remainder is placed after every request
        that can still take a full snapshot (see
        :meth:`PriorityScheduler._place_requests`). A request for a span of
        allocated time is not one: what it cannot place joins another span."""
        return (
            self.span is None
            and 0 < self.remaining < float(snapshot_min_seconds(self.target, self.step))
            and self.remaining >= self.minimum_snapshot
        )

    @property
    def pointing(self) -> Pointing:
        """The pointing the snapshot being placed observes: the target's,
        or the visit's own where its window gives it one."""
        return self.target.visit_pointing(self.visit)

    def select_visit(self, visit: int | None, ctx: SchedulingContext) -> None:
        """Place the next snapshot in visit window ``visit``: a visit with a
        pointing of its own is visible when that pointing is."""
        if visit == self.visit:
            return
        self.visit = visit
        self.windows = ctx.visibility_windows(self.pointing)

    @property
    def wants_more(self) -> bool:
        """Whether enough exposure is left for another snapshot: a remainder
        of any length once one has been placed."""
        if self.remaining <= 0 or self.remaining < self.minimum_snapshot:
            return False
        return self.budget_left is None or self.budget_left >= self.budget_takes

    @property
    def timed(self) -> bool:
        """Whether the target's visits have windows of their own."""
        return bool(self.target.visit_windows)

    @property
    def earliest_start(self) -> float | None:
        """When the snapshot being placed may begin collecting: its own
        earliest start or its visit window's, narrowed by its group's."""
        own = (
            self.target.visit_windows[self.visit].start
            if self.timed and self.visit is not None
            else self.target.earliest_start
        )
        group_start = self.group.window_start if self.group is not None else None
        if group_start is None:
            return own
        return group_start if own is None else max(own, group_start)

    @property
    def deadline(self) -> float | None:
        """By when the snapshot being placed must begin collecting: its own
        deadline or its visit window's, narrowed by its group's."""
        own = (
            self.target.visit_windows[self.visit].deadline
            if self.timed and self.visit is not None
            else self.target.deadline
        )
        group_deadline = self.group.window_deadline if self.group is not None else None
        if group_deadline is None:
            return own
        return group_deadline if own is None else min(own, group_deadline)

    def open_visits(
        self,
        last_end: float | None,
        not_before: float,
        *,
        after_visit: int | None = None,
    ) -> list[int]:
        """The windows a visit may still go in, in order: the candidates not
        skipped, after the window of the visit that ended at ``last_end``,
        and still open at ``not_before``."""
        target = self.target
        # A sequence's recorded visit wins: it may run past the next opening.
        last = after_visit
        if last is None and last_end is not None:
            last = target.visit_index_at(last_end - target.per_visit_seconds)
        return [
            k
            for k in self.visit_candidates
            if k not in self.skipped
            and (last is None or k > last)
            and target.visit_windows[k].deadline >= not_before
        ]

    def next_visit(
        self,
        last_end: float | None,
        not_before: float,
        *,
        after_visit: int | None = None,
    ) -> int | None:
        """The window the next visit goes in, or None when none is left."""
        return next(
            iter(self.open_visits(last_end, not_before, after_visit=after_visit)), None
        )


def program_shares(seconds: Mapping[str, float]) -> dict[str, float]:
    """Return each program's fraction of the science seconds given."""
    total = sum(seconds.values())
    if total <= 0.0:
        return {}
    return {program: value / total for program, value in seconds.items()}


_MAX_DELAYED = 4
"""Most snapshots moved later to fit one before them."""

_BATTERY_RETRIES = 5
"""Later starts tried in a gap for a snapshot the battery refuses."""


class _Visit(NamedTuple):
    """A sequence visit built for one start: its block entry, its steps and
    their slews, where it leaves the spacecraft and when it ends."""

    entry: PlanEntry
    steps: list[PlanEntry]
    slews: list[Slew | None]
    attitude_out: Attitude
    end: float


class _Move(NamedTuple):
    """A snapshot placed again later, to make room before it."""

    old_block: _Block
    request: _Request
    new_block: _Block
    slew: Slew
    lost: float
    """Collection seconds the move cut short."""


def _collection_seconds(block: _Block) -> float:
    """Return the science a block collects: a visit's science steps' collection."""
    if block.steps:
        return sum(
            step.collection_seconds_between(step.begin, step.end)
            for step in block.steps
            if not step.calibration
        )
    return block.entry.collection_seconds_between(block.entry.begin, block.entry.end)


def _usable(request: _Request, seconds: float) -> bool:
    """Whether ``seconds`` of the request's exposure are none or a snapshot's worth."""
    return seconds <= 0.0 or seconds >= float(snapshot_min_seconds(request.target))


def _long_enough(collection_seconds: float, ss_min: float) -> bool:
    """Whether a snapshot collects something, and at least ``ss_min``."""
    return collection_seconds > 0 and collection_seconds >= ss_min


class PriorityScheduler:
    """Build a plan by placing requests in priority order at their earliest fit.

    Steps:

    1. Locked entries keep their collection windows and are placed first.
    2. Ground passes the spacecraft can reach are reserved.
    3. Requests are sorted by merit value at the start of the
       horizon (see :class:`~conops.targets.merit.MeritModel`). Each request is
       split into snapshots of up to ``ss_max`` seconds, never shorter than
       ``ss_min``, until its ``exptime`` is used or it no longer fits.

       Merit follows the plan as it would follow execution. With a
       completion-deficit weight, programs with a time share are re-ranked
       after every snapshot by the shares the plan delivers so far, counting
       science already collected. With a cadence weight, a target in a
       category with a cadence is visited no sooner than its cadence after
       its last collected visit, and kept a cadence clear of its other
       planned visits, before or after; each visit then has the full
       cadence value.
    4. Each snapshot goes in the earliest slot where every check
       :class:`~conops.ditl.DITL` will apply passes: the slew starts on a step,
       its path and the held attitude clear their mode's constraints, the
       target is visible when the slew starts (or, if ACS may slew before a
       target is visible, when it arrives), collection starts no earlier than
       the target's earliest start and by its deadline, and the following
       activity can still be reached.

    5. The plan keeps the battery above its planning level: every snapshot
       is checked against the energy the plan draws and generates, with a
       charge in every idle sunlit stretch one fits (see
       :class:`~conops.schedulers.BatteryLedger`), and the finished plan
       carries those charges as ``CHARGE`` entries.

    The plan is built for execution by :class:`~conops.ditl.DITL` with the same
    configuration, ephemeris, horizon and step size.

    Args:
        config: Mission configuration, with an ephemeris on its constraint.
        targets: Requests to plan. They are not modified.
        begin: Start of the planning horizon.
        end: End of the planning horizon.
        step_size: Simulation step in seconds; defaults to the ephemeris step.
        include_passes: Whether to reserve spacecraft tracking activities for passes.
        locked: Science entries to keep exactly where their collection windows
            are; the slews into them are recomputed.
        log: Event log for placements and rejections.
        simulation_start: Start of the simulation that will execute the plan,
            when the plan covers only part of it. Defaults to ``begin``.
        simulation_end: End of that simulation. Defaults to ``end``.
        passes: The run's predicted ground passes, where the caller has them;
            the plan then reserves those in its horizon instead of predicting
            the whole simulation's, which takes several seconds a day.
        start_state: Time and attitude the plan starts from, when it takes
            over from activities already committed. Without it the plan
            starts at ``begin`` from a freshly started spacecraft.
        reserved_seconds: Exposure, by obsid, already scheduled outside this
            plan and not yet collected; it is subtracted from each target's
            remaining exposure and counts towards its program's share.
        reserved_visits: When observations scheduled outside this plan and not
            yet collected will finish collecting, by obsid; a cadence target's
            next visit waits for its cadence after them.
        reserved_visit_windows: Last committed window index, by obsid, for
            windowed visits still to collect outside this plan. Merged with
            completed history so the same window cannot be placed again.
            An empty mapping reserves no whole window, allowing a pending
            cut attempt to be retried whole.
        held: Obsids of targets this plan does not place, though their
            science, collected and reserved, counts towards their programs'
            shares as every target's does.
        successor_retries: When a snapshot fits a gap but the activity after
            it cannot then be reached, how many later starts to try in that gap
            before giving up on it (default 3). This plans much faster when many
            requests cannot be placed, but can miss a fit late in a gap. None
            tries every start, which finds every fit.
        start_volume_gb: What is on the recorder when the horizon starts; the
            configured recorder's volume if None.
        start_deficit_wh: How far below full the battery is, in Wh, when the
            horizon starts; the configured battery's charge if None.
        start_drive_state: Where the solar-array drive is when the horizon
            starts; its configured initial state if None.
        allocated: Time allocated to requests, by obsid, such as from
            :meth:`~conops.schedulers.Allocation.allocated`. A request's
            allocated seconds in each span are planned in that span, worth
            ``allocation_bonus`` more; collection starting in the span counts.
            The rest of its exposure, and any allocated seconds that do not fit
            their span, are planned like an unallocated request, which may work
            ahead. None (the default) treats all requests alike.
        allocation_bonus: Fraction of a request's value its allocated time
            gains, so plans trade keeping to the allocation against merit.
            Zero ignores ``allocated`` altogether.
        start_momentum_eci_n_m_s: The stored momentum in inertial coordinates
            when the horizon starts, for the momentum forecast; the configured
            initial momentum if None.
    """

    scheduler_name = "priority"
    """Recorded in the plan's metadata."""

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        step_size: int | None = None,
        include_passes: bool = True,
        locked: Sequence[PlanEntry] = (),
        log: DITLLog | None = None,
        simulation_start: datetime | None = None,
        simulation_end: datetime | None = None,
        start_state: StartState | None = None,
        reserved_seconds: Mapping[int, float] | None = None,
        reserved_visits: Mapping[int, float] | None = None,
        reserved_visit_windows: Mapping[int, int] | None = None,
        held: Iterable[int] = (),
        successor_retries: int | None = 3,
        start_volume_gb: float | Mapping[str, float] | None = None,
        start_deficit_wh: float | None = None,
        start_drive_state: SolarArrayDriveState | None = None,
        passes: Sequence[Pass] | None = None,
        allocated: Mapping[int, Sequence[AllocatedTime]] | None = None,
        allocation_bonus: float = 0.5,
        coverage: StationCoverage | None = None,
        activities: Sequence[ScheduledActivity] = (),
        start_momentum_eci_n_m_s: Sequence[float] | None = None,
    ) -> None:
        # Revalidate reused configurations before building an ephemeris.
        config.recorder_views(refresh=True)
        self.config = config
        self.targets = list(targets)
        self._targets_by_obsid: dict[int, Pointing] = {
            int(target.obsid): target for target in self.targets
        }
        """The targets by obsid (see :meth:`_target_of`)."""
        self.activities = assign_obsids(activities)
        """Fixed-time activities to reserve, in time order."""
        self.dumps: list[ScheduledActivity] = []
        self.skipped_activities: list[ScheduledActivity] = []
        """Activities the plan does not reserve, the instrument each serves
        observing nothing around it (see :meth:`_skip_unused_activities`)."""
        self._skipped_activity_ids: set[int] = set()
        """The thruster dumps this scheduler has reserved where its momentum
        forecast reached the level, in time order."""
        self._dump_waits: dict[int, ScheduledActivity] = {}
        """For a reserved dump whose fixed firing attitude cannot be reached
        from what precedes it, by the dump's obsid, the hold reserved before
        it (see :meth:`_park_before_dump`)."""
        self._dump_floors: dict[int, float] = {}
        """The earliest each dump the planner called for may be reserved, by
        obsid, once an earlier reservation of it could not be placed (see
        :meth:`_postpone_dump`)."""
        self._momentum_rejected: set[int] = set()
        """Targets whose visit stores more than the wheels' capacity from
        empty, or whose slew asks more of them at the slowest configured
        rate: not planned."""
        self._placing_groups = False
        """Whether the requests being placed are those of consecutive
        observation groups, which are placed before the others."""
        self._slew_caps: dict[int, float] = {}
        """The fraction of the configured slew rates the slew into each
        target is flown at, by obsid, where its momentum did not fit the
        wheels at full rate; shared with the context's slews."""
        self._reserving = False
        """Whether the fixed blocks are being placed (see :meth:`_reserve_fixed`)."""
        self._forecast_resets: list[float] = []
        """The ends of the dumps reserved in the current pass, not yet on the
        timeline: the forecast unloads the wheels at each."""
        self._visibility_windows: dict[int, list[tuple[float, float]]] = {}
        """Each target's visibility windows over the horizon, by obsid: the
        same for every pass of a plan, so computed once."""
        self._entry_windows: dict[
            tuple[int, tuple[float, float] | None, float | None], list[list[float]]
        ] = {}
        """Candidate entries' visibility windows (see :meth:`_entry_visibility`)."""
        self.start_momentum_eci_n_m_s = (
            tuple(float(v) for v in start_momentum_eci_n_m_s)
            if start_momentum_eci_n_m_s is not None
            else None
        )
        """The stored momentum in inertial coordinates when the horizon
        starts; the configured initial momentum if None."""
        self.held = frozenset(int(obsid) for obsid in held)
        self.start_drive_state = start_drive_state
        """Where the solar-array drive is when the horizon starts; its
        configured initial state if None."""
        self.begin = begin
        self.end = end
        self.step_size = step_size
        self.include_passes = include_passes
        self.locked = list(locked)
        self.log = log if log is not None else DITLLog()
        self.simulation_start = simulation_start
        self.simulation_end = simulation_end
        self.passes = passes
        """The run's predicted ground passes, where the caller has them."""
        self.coverage = coverage
        """Link coverage for passes without spacecraft tracking, where the
        caller has it; built from the configuration otherwise."""
        self.start_state = start_state
        self.reserved_seconds = dict(reserved_seconds or {})
        self.reserved_visits = dict(reserved_visits or {})
        self.reserved_visit_windows = dict(reserved_visit_windows or {})
        if successor_retries is not None and successor_retries < 0:
            raise ValueError("successor_retries must not be negative")
        self.successor_retries = successor_retries
        self.start_volume_gb = start_volume_gb
        """What is on the recorder when the horizon starts; the configured
        recorder's volume if None."""
        self.start_deficit_wh = start_deficit_wh
        """How far below full the battery is when the horizon starts; the
        configured battery's charge if None."""
        if allocation_bonus < 0.0:
            raise ValueError("allocation_bonus must not be negative")
        # A bonus of zero ignores when a request was allocated: its seconds
        # are then not held to their spans either.
        self.allocated = (
            None
            if allocated is None or allocation_bonus == 0.0
            else {int(obsid): list(spans) for obsid, spans in allocated.items()}
        )
        self.allocation_bonus = allocation_bonus
        self.unplaced: list[Pointing] = []
        """Targets left with at least ``ss_min`` of exposure unplanned."""
        self.plan = Plan()
        self._rest_of: dict[int, _Request] = {}
        """For each request for allocated time, by id, the request for the
        rest of its target's exposure."""
        self._planned_visits: dict[int, list[_Block]] = defaultdict(list)
        """Cadence visits placed so far, by obsid. Allocated time can place
        a later visit first, so a visit is spaced from these on both sides."""
        self._cadences: dict[int, float] = {}
        """The cadence of each request that has one, by obsid."""
        self._refitting: _Block | None = None
        """A visit being placed again later, not spaced from itself."""
        self._momentum_seed: Plan | None = None
        """The preceding pass's plan, repaired around newly reserved dumps."""
        self._kept: list[_Block] = []
        """Science from the pass before that a pass planning on from a dump
        keeps where it stands (see :meth:`_keep_before`)."""
        self._kept_visits: dict[int, float] = {}
        """When each target's last kept visit finishes collecting."""
        self._kept_visit_windows: dict[int, int] = {}
        """Each target's last kept visit window."""
        self._resume_from: float | None = None
        """Where a pass planning on from a dump places from: the first slew
        start the pass before does not keep; None for a pass that plans the
        whole horizon."""

    # ── Public API ────────────────────────────────────────────────────────

    def schedule(self) -> Plan:
        """Build and return the plan, within the wheels' momentum where the
        configuration tracks it (see :meth:`_plan_within_momentum`)."""
        return self._plan_within_momentum(self._plan_once)

    def _plan_once(self) -> Plan:
        """Build the plan with the activities and dumps reserved so far."""
        self._reserve_fixed()
        self._place_requests(self._with_allocated_time(self._requests()))
        return self._finish(self.timeline)

    def _plan_within_momentum(self, build: Callable[[], Plan]) -> Plan:
        """Build the plan, and where the forecast of the stored momentum
        along it reaches the level a thruster dump is called for at, reserve
        a dump there and build again, until no dump is called for.

        Each pass keeps the science of the pass before that ends by the dump
        it reserves and plans on from there with the dumps so far as fixed
        activities (see :meth:`_keep_before`), so the plan before a dump is
        the plan that fills the wheels to it; a dump found earlier than one
        already reserved replaces that one and those after it, which the
        next pass finds again if they are still needed. Optimizing planners
        also repair the preceding pass's plan as another incumbent under the
        new dumps; a changed priority order need not discard feasible science.
        Without thrusters
        the forecast is logged where it passes the capacity, and the plan
        stands.

        A dump goes between observations (see :meth:`_dump_placement`): after
        the one the forecast reaches the level inside, where the capacity is
        not reached inside it too; before it, where it is but the observation
        fits from empty wheels; a visit that does not fit from empty is not
        planned, and a plain observation that does not is cut at the level.

        Where the momentum of slews counts, a slew in which the wheels would
        reach the capacity is first flown slower (see :meth:`_cap_slew`), at
        the next configured rate fraction, and the plan built again; at the
        slowest, a dump goes before the observation where its slew fits from
        empty wheels, and the observation is not planned where it does not.
        """
        # Share integrations across this plan's momentum passes.
        self._momentum_cache: SpanCache = {}
        self._momentum_seed = None
        self._dump_floors = {}
        build = self._postponing_dumps(build)
        plan = build()
        forecast = self._momentum
        if forecast is None:
            return plan
        level = forecast.level_n_m_s
        capacity = forecast.capacity_n_m_s
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump

        def reserve(begin: float) -> ScheduledActivity | None:
            # Keep the dumps ending by begin and reserve another there.
            kept = [d for d in self.dumps if d.end <= begin]
            reserved = self._dump_activity(begin, DESATURATION_OBSID + len(kept))
            if reserved is None or reserved.end > self.ctx.uend:
                return None
            self.dumps = [*kept, reserved]
            return reserved

        for _ in range(_MAX_DUMPS):
            if capacity is not None:
                capped = self._cap_slew(capacity)
                if capped is True:
                    # A changed speed can alter every later handoff.
                    self._kept = []
                    self._resume_from = None
                    self._momentum_seed = plan
                    plan = build()
                    continue
                if isinstance(capped, tuple):
                    overload, obsid = capped
                    why = (
                        f"The wheels reach the {capacity} N m s capacity in the "
                        f"slew to {obsid} at {unixtime2date(overload)}"
                    )
                    if dump is None:
                        self._log(overload, f"{why}; no thrusters to empty them first")
                    else:
                        block = self._block_of(obsid)
                        assert block is not None
                        begin = self.ctx.floor_step(float(block.entry.begin))
                        if begin + dump.duration_seconds > self.ctx.uend:
                            return plan
                        if any(
                            abs(d.begin - begin) < TIME_TOLERANCE_S for d in self.dumps
                        ):
                            self._log(
                                overload,
                                f"{why} with a dump already reserved; the plan stands",
                            )
                            return plan
                        reserved = reserve(begin)
                        if reserved is None:
                            return plan
                        self._log(
                            begin,
                            f"{why}: thruster dump reserved before observation {obsid}, "
                            "whose slew would reach the capacity",
                            reserved.obsid,
                        )
                        self._keep_before(begin)
                        self._momentum_seed = plan
                        plan = build()
                        continue
            if level is None:
                self._log_forecast_past_capacity()
                return plan
            assert dump is not None
            # Reserve a dump at every crossing, then rebuild once from the first.
            resume: float | None = None
            while len(self.dumps) < _MAX_DUMPS:
                crossing = self._next_momentum_crossing(level, waiting=True)
                if crossing is None:
                    break
                placement = self._dump_placement(crossing, capacity)
                if placement is None:
                    # Leave out the visit the crossing falls in and replan after it.
                    resume = crossing if resume is None else min(resume, crossing)
                    break
                begin, where = placement
                if begin + dump.duration_seconds > self.ctx.uend:
                    break
                if any(abs(d.begin - begin) < TIME_TOLERANCE_S for d in self.dumps):
                    # The same dump again: another pass would not change it.
                    self._log(
                        crossing,
                        f"Stored momentum reaches the planning level {level:.3f} "
                        f"N m s at {unixtime2date(crossing)} with a dump already "
                        f"reserved {where}; the plan stands",
                    )
                    break
                reserved = reserve(begin)
                if reserved is None:
                    break
                self._log(
                    begin,
                    f"Stored momentum reaches the planning level {level:.3f} N m s "
                    f"at {unixtime2date(crossing)}: thruster dump reserved {where} "
                    f"at {unixtime2date(begin)}",
                    reserved.obsid,
                )
                if resume is None:
                    resume = begin
                self._forecast_resets.append(reserved.end)
            self._forecast_resets = []
            if resume is None:
                self._log_forecast_past_capacity()
                return plan
            self._keep_before(resume)
            self._momentum_seed = plan
            plan = build()
        self._log(
            self.ctx.uend,
            f"{_MAX_DUMPS} thruster dumps reserved; the plan may still fill the wheels",
        )
        return plan

    def _dump_activity(self, begin: float, obsid: int) -> ScheduledActivity | None:
        """Reserve a dump's firing after any configured ingress from ``begin``;
        None where its fixed firing attitude stays blocked to the end of the
        horizon, and the dump is left to the next plan."""
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        begin = max(begin, self._dump_floors.get(obsid, begin))
        if begin + dump.duration_seconds > self.ctx.uend:
            return None
        fixed = dump.attitude.fixed_pointing
        if fixed is not None:
            before = [b for b in self.timeline if b.end <= begin]
            pred = before[-1] if before else self._origin
            slew = self.ctx.slew(
                self._start_attitude(pred, begin),
                fixed,
                begin,
                obstype=ObsType.IDLE,
                obsid=obsid,
            )
            firing = self._firing_start(
                fixed,
                begin,
                self.ctx.ceil_step(float(slew.slewend)),
                dump.duration_seconds,
                obsid,
            )
            if firing is None:
                return None
            begin = firing
        return ScheduledActivity(
            name="Desaturation",
            begin=begin,
            duration_seconds=dump.duration_seconds,
            desaturation=True,
            obsid=obsid,
            attitude=dump.attitude,
        )

    def _postponing_dumps(self, build: Callable[[], Plan]) -> Callable[[], Plan]:
        """``build``, with a dump the planner called for tried later where
        it cannot be reserved. Such a dump is the planner's own to move; a
        mission activity that cannot be reserved still raises."""

        def postponing() -> Plan:
            while True:
                try:
                    return build()
                except ActivitySchedulingError as error:
                    if not self._postpone_dump(error.activity):
                        raise

        return postponing

    def _postpone_dump(self, activity: ScheduledActivity) -> bool:
        """Move a dump the planner called for later, where it or the hold
        before it could not be reserved: by one longest slew, and again each
        time that fails. The dumps after it are found again from the plan
        built with it. One with no start left inside the horizon is left to
        the next plan. False where ``activity`` is not such a dump."""
        index = next(
            (
                k
                for k, dump in enumerate(self.dumps)
                if activity.obsid == dump.obsid
                or self._dump_waits.get(dump.obsid or -1) is activity
            ),
            None,
        )
        if index is None:
            return False
        dump = self.dumps[index]
        assert dump.obsid is not None
        self.dumps = self.dumps[:index]
        self._dump_waits.pop(dump.obsid, None)
        self._dump_floors[dump.obsid] = dump.begin + self._longest_slew_steps()
        later = self._dump_activity(dump.begin, dump.obsid)
        if later is None:
            self._dump_floors[dump.obsid] = self.ctx.uend
            self._log(
                dump.begin,
                "The dump cannot be reserved before the horizon ends; it is "
                "left to the next plan",
                dump.obsid,
            )
        else:
            self._log(
                dump.begin,
                f"The dump cannot be reserved at {unixtime2date(dump.begin)}; "
                f"it is tried at {unixtime2date(later.begin)}",
                dump.obsid,
            )
            self.dumps.append(later)
        return True

    def _activities_to_reserve(self) -> list[ScheduledActivity]:
        """The activities the plan reserves: the mission's, the dumps the
        planner called for, and the hold before each dump that waits for
        its firing attitude."""
        reserved = {dump.obsid for dump in self.dumps}
        waits = [wait for obsid, wait in self._dump_waits.items() if obsid in reserved]
        held = [a for a in self.activities if a.obsid not in self._skipped_activity_ids]
        return [*held, *self.dumps, *waits]

    def _skip_unused_activities(self) -> bool:
        """Skip each activity that falls inside a consecutive group which
        does not use the activity's instrument, where the group leaves the
        instrument unused for long enough (``skip_if_unused_seconds``).
        Returns whether an activity was newly skipped.

        The groups are on the timeline before any other science, and no
        other science is placed between a group's first block and its last,
        so the instrument is known to observe nothing there. A group that
        began before the plan extends the stretch back to the instrument's
        last observation (``StartState.instrument_last_used``), or to the
        plan's start where it has made none.
        """
        pending = [
            activity
            for activity in self.activities
            if activity.skippable
            and activity.obsid not in self._skipped_activity_ids
            and activity.begin < self.ctx.uend
            and activity.latest_start + activity.duration_seconds > self.ctx.ustart
        ]
        if not pending:
            return False
        last_used = (
            self.start_state.instrument_last_used
            if self.start_state is not None
            else {}
        )
        found = False
        for group in self.config.observation_groups.consecutive:
            members = set(group.members)
            blocks = [
                block
                for block in self.timeline
                if not block.is_fixed and int(block.entry.obsid) in members
            ]
            if not blocks:
                continue
            targets = [
                self._targets_by_obsid[obsid]
                for obsid in group.members
                if obsid in self._targets_by_obsid
            ]
            begin = min(float(block.entry.begin) for block in blocks)
            end = max(float(block.end) for block in blocks)
            begun = any(
                target.collected_seconds > 0.0
                or self.reserved_seconds.get(int(target.obsid), 0.0) > 0.0
                for target in targets
            )
            for activity in pending:
                instrument = activity.for_instrument
                if instrument is None or activity.obsid is None:
                    continue
                if activity.obsid in self._skipped_activity_ids:
                    continue
                if any(uses_instrument(target, instrument) for target in targets):
                    continue
                since = begin
                if begun:
                    since = min(begin, last_used.get(instrument, self.ctx.ustart))
                if not activity.skipped_in(since, end):
                    continue
                self._skipped_activity_ids.add(activity.obsid)
                self.skipped_activities.append(activity)
                found = True
                self._log(
                    self.ctx.ustart,
                    f"Scheduled activity {activity.name} skipped: {instrument} "
                    f"observes nothing from {unixtime2date(since)} to "
                    f"{unixtime2date(end)}, through group {group.name!r}",
                )
        return found

    def _firing_start(
        self,
        fixed: Attitude,
        called: float,
        arrival: float,
        duration: float,
        obsid: int,
    ) -> float | None:
        """When a dump at the fixed attitude ``fixed`` begins firing: at
        ``arrival``, when the slew from where the dump is called for
        reaches it, or later where the attitude cannot be held from then.

        A fixed firing attitude can be blocked when the dump is called for,
        by the Earth's limb once an orbit for one. The firing then waits
        for the first time the attitude can be held through it, before the
        wheels would reach their capacity, as dispatch waits. The spacecraft
        cannot stay where it is or wait at the firing attitude until then,
        so a hold is reserved from ``called`` until the attitude is allowed,
        at a safe attitude the planner finds as for any activity that holds
        the attitude it has. The firing begins one longest slew after the
        hold ends, so the slew to the firing attitude is flown wholly while
        that attitude is allowed.

        None where the attitude stays blocked to the end of the horizon with
        the wheels under their capacity: the dump is left to the next plan.
        """
        self._dump_waits.pop(obsid, None)
        step = self.ctx.step_size

        def across(begin: float, end: float) -> ScheduledActivity | None:
            # The mission's activity reserved across the approach, the firing
            # or the turn away from it. One that may slide is reserved at its
            # latest start and settles earlier where there is room, so only
            # the time from its latest start is taken.
            return next(
                (
                    a
                    for a in self.activities
                    if a.latest_start < end
                    and a.latest_start + a.duration_seconds > begin
                ),
                None,
            )

        bound = self._longest_slew_steps()
        # Reached directly, only the firing itself has to be allowed where
        # the plan has something after it to turn to. With nothing after it
        # the spacecraft stays at the firing attitude, so that has to be
        # allowed for one longest slew more, the time to leave it.
        followed = any(block.ready >= called for block in self.timeline)
        stay = duration if followed else duration + bound
        if (
            self.ctx.first_hold_violation(fixed, arrival, arrival + stay, ACSMode.DESAT)
            is None
            and across(called, arrival + duration + bound) is None
        ):
            return arrival
        latest = self._dump_latest_start(called, duration)
        search = arrival
        gave_way = False
        while True:
            legal = self.ctx.first_legal_hold(
                fixed, search, duration + bound, ACSMode.DESAT, latest
            )
            if legal is None:
                break
            # The hold before the firing, the slew, the firing and the turn
            # away from it keep clear of the mission's activities: a later
            # start is tried past one.
            other = across(legal - step, legal + bound + duration + bound)
            if other is None:
                break
            gave_way = True
            search = self.ctx.ceil_step(
                other.latest_start + other.duration_seconds + step
            )
        if legal is None and latest >= self.ctx.uend - duration:
            self._log(
                called,
                (
                    "The dump's firing finds no start clear of the scheduled "
                    "activities at which its attitude can be held before the "
                    "horizon ends"
                    if gave_way
                    else "The dump's firing attitude cannot be held before the "
                    "horizon ends"
                )
                + "; the dump is left to the next plan",
                obsid,
            )
            return None
        if legal is None:
            return arrival
        self._log(
            called,
            "The dump's firing attitude cannot be held from "
            f"{unixtime2date(arrival)}; it can from {unixtime2date(legal)}, and "
            f"the firing is reserved at {unixtime2date(legal + bound)}",
            obsid,
        )
        return legal + bound

    def _longest_slew_steps(self) -> float:
        """The longest slew's time, as a whole number of steps."""
        return (
            ceil(
                float(
                    Slew.duration_upper_bound(
                        self.config.spacecraft_bus.attitude_control
                    )
                )
                / self.ctx.step_size
            )
            * self.ctx.step_size
        )

    def _park_before_dump(self, activity: ScheduledActivity) -> bool:
        """Reserve a hold at a safe attitude just before a dump the planner
        called for, where the dump's fixed firing attitude cannot be reached
        from what precedes it; False where the activity is not such a dump
        or the hold is reserved already.

        The spacecraft can neither stay where it is until the slew to the
        firing attitude nor arrive there early and wait, where both become
        unsafe in between. The hold is an activity that holds the attitude
        it finds, so the planner gives it a safe attitude with a validated
        slew, as for any such activity, and the spacecraft waits there. It
        ends one longest slew before the firing, which is then reached from
        it. Science may still be placed before the hold.
        """
        obsid = activity.obsid
        if (
            obsid is None
            or obsid in self._dump_waits
            or activity.attitude.fixed_pointing is None
            or not any(dump.obsid == obsid for dump in self.dumps)
        ):
            return False
        step = self.ctx.step_size
        begin = activity.begin - self._longest_slew_steps() - step
        if begin < self.ctx.ceil_step(self.ctx.ustart):
            return False
        wait = ScheduledActivity(
            name="Hold before thruster dump",
            begin=begin,
            duration_seconds=step,
            obsid=DUMP_WAIT_OBSID + (obsid - DESATURATION_OBSID),
        )
        self._dump_waits[obsid] = wait
        self._log(
            begin,
            "The dump's firing attitude cannot be reached from what precedes "
            "it; a hold at a safe attitude is reserved before it",
            obsid,
        )
        self._place_activity(wait)
        return True

    def _dump_latest_start(self, begin: float, duration: float) -> float:
        """The latest a dump called for at ``begin`` may start firing: where
        the plan as it stands would reach the wheels' capacity, or the last
        start that ends inside the horizon."""
        latest = self.ctx.uend - duration
        forecast = self._momentum
        capacity = forecast.capacity_n_m_s if forecast is not None else None
        if forecast is not None and capacity is not None:
            crossing = forecast.first_crossing(self.timeline, capacity, after=begin)
            if crossing is not None:
                latest = min(latest, crossing)
        return max(begin, latest)

    def _block_of(self, obsid: int) -> _Block | None:
        """The science block of ``obsid`` on the timeline, if placed."""
        return next(
            (
                b
                for b in self.timeline
                if int(b.entry.obsid) == obsid
                and entry_obstype(b.entry) not in (ObsType.ACTIVITY, ObsType.GSP)
            ),
            None,
        )

    def _cap_slew(self, capacity: float) -> bool | tuple[float, int]:
        """Where the momentum of slews counts and the forecast finds a slew
        in which the wheels reach ``capacity``, slow that observation's slew
        to the next configured rate fraction: True, and the plan is built
        again. At the slowest fraction, where the slew asks more of the
        wheels than the capacity even from empty, the observation is not
        planned: True again. Where it fits from empty, the wheels must be
        emptied before it: when the wheels reach the capacity and the
        observation's obsid, for the caller to reserve the dump. False
        where no slew overloads the wheels."""
        assert self._momentum is not None
        overload = self._momentum.first_slew_overload(self.timeline, capacity)
        if overload is None:
            return False
        utime, slew = overload
        block = next(
            (b for b in self.timeline if b.slew is slew or slew in b.step_slews),
            None,
        )
        if block is None:
            return False
        obsid = int(block.entry.obsid)
        fractions = self.config.spacecraft_bus.attitude_control.stored_momentum.slew_rate_fractions
        current = self._slew_caps.get(obsid, 1.0)
        index = fractions.index(current) if current in fractions else 0
        if index + 1 < len(fractions):
            self._slew_caps[obsid] = fractions[index + 1]
            self._log(
                utime,
                f"The wheels reach the {capacity} N m s capacity in the slew to "
                f"{obsid} at {unixtime2date(utime)}: flown at "
                f"{fractions[index + 1]:g} of the slew rate",
                obsid,
            )
            return True
        loading = self._momentum.loading(block)
        if loading >= capacity:
            self._momentum_rejected.add(obsid)
            self._log(
                float(block.entry.begin),
                f"Observation {obsid} not planned: its slew asks {loading:.3f} N m s "
                f"of the wheels at {fractions[-1]:g} of the slew rate, more than "
                f"the {capacity} N m s capacity from empty",
                obsid,
            )
            return True
        return utime, obsid

    def _keep_before(self, time: float) -> None:
        """Keep the science placed before ``time`` for the next pass."""
        kept: list[_Block] = []
        let_go: list[_Block] = []
        for block in self.timeline:
            if block.is_fixed:
                continue
            (kept if block.end <= time else let_go).append(block)
        self._kept = kept
        self._resume_from = min(
            (float(block.entry.begin) for block in let_go), default=time
        )

    def _log_forecast_past_capacity(self) -> None:
        """Say where the plan's forecast reaches the capacity, if it does:
        the dumps reserved could not keep it within."""
        forecast = self._momentum
        if forecast is None or forecast.capacity_n_m_s is None:
            return
        capacity = forecast.capacity_n_m_s
        crossing = forecast.first_crossing(self.timeline, capacity, demand=True)
        if crossing is not None:
            dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
            disposition = (
                "with the dumps reserved"
                if dump is not None
                else "with no thrusters to dump it"
            )
            self._log(
                crossing,
                f"The plan's forecast reaches the {capacity} N m s capacity at "
                f"{unixtime2date(crossing)} {disposition}",
            )

    def _dump_placement(
        self, crossing: float, capacity: float | None
    ) -> tuple[float, str] | None:
        """Where the dump called for by the forecast reaching the level at
        ``crossing`` goes: when it begins and, for the log, where. Between
        observations: at the crossing where no observation is under way
        there; after the observation under way where the capacity is not
        reached inside it; before it where the capacity is but the
        observation fits from empty wheels; at the crossing where a plain
        observation does not fit from empty, which cuts it there. None where
        a visit does not fit from empty: it is left out of the plan and
        nothing is reserved this pass."""
        assert self._momentum is not None
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        block = next(
            (
                b
                for b in self.timeline
                if float(b.entry.begin) <= crossing < float(b.end) and not b.is_fixed
            ),
            None,
        )
        if block is None:
            return self._dump_around_fixed(crossing, capacity, dump.duration_seconds)
        obsid = int(block.entry.obsid)
        at_capacity = (
            self._next_momentum_crossing(capacity, demand=True)
            if capacity is not None
            else None
        )
        # The wheels go on filling through the dump: it must end within the capacity.
        after = self.ctx.ceil_step(float(block.end))
        if at_capacity is None or at_capacity > after + dump.duration_seconds:
            return after, f"after observation {obsid}"
        assert capacity is not None
        loading = self._momentum.loading(block)
        if loading <= capacity:
            return (
                self.ctx.floor_step(float(block.entry.begin)),
                f"before observation {obsid}, which would reach the capacity",
            )
        if block.steps:
            self._momentum_rejected.add(obsid)
            self._log(
                float(block.entry.begin),
                f"Visit of {obsid} not planned: its loading of {loading:.3f} N m s "
                f"from empty wheels exceeds the {capacity} N m s capacity",
                obsid,
            )
            return None
        return (
            self.ctx.ceil_step(crossing),
            f"inside observation {obsid}, which stores more than the capacity",
        )

    def _dump_around_fixed(
        self, crossing: float, capacity: float | None, duration: float
    ) -> tuple[float, str]:
        """Where a dump goes for a crossing that falls in no observation: at
        the crossing, unless the crossing falls inside a scheduled activity
        or a contact, which a dump cannot interrupt. Then after that block
        where the capacity is not reached through the dump's own length,
        else before it, so the crossing is addressed rather than a dump held
        after the block for a crossing it leaves standing."""
        inside = next(
            (
                b
                for b in self.timeline
                if float(b.entry.begin) <= crossing < float(b.end)
                and entry_obstype(b.entry) in (ObsType.ACTIVITY, ObsType.GSP)
                and not b.entry.desaturation
            ),
            None,
        )
        if inside is None:
            return self.ctx.ceil_step(crossing), "between observations"
        name = inside.entry.name or str(inside.entry.obsid)
        what = "contact" if inside.is_pass else "activity"
        after = self.ctx.ceil_step(float(inside.end))
        at_capacity = (
            self._next_momentum_crossing(capacity, demand=True)
            if capacity is not None
            else None
        )
        if at_capacity is None or at_capacity > after + duration:
            return after, f"after {what} {name}"
        before = self.ctx.floor_step(float(inside.ready) - duration)
        if before < self.ctx.ustart:
            return after, f"after {what} {name}, which leaves no room before it"
        return before, f"before {what} {name}, which would reach the capacity inside"

    def _next_momentum_crossing(
        self, level: float, *, waiting: bool = False, demand: bool = False
    ) -> float | None:
        """When the forecast first reaches ``level`` that the dumps already
        reserved, or scheduled as activities, do not answer. A crossing
        inside a dump is answered: the wheels are empty when it ends. With
        ``waiting``, so is a crossing a dump follows, as long as the capacity
        is not reached before that dump begins: the dump was reserved to
        follow the observation the crossing falls in."""
        assert self._momentum is not None
        capacity = self._momentum.capacity_n_m_s
        # The dumps reserved and those the configuration schedules alike.
        dumps = sorted(
            [*self.dumps, *(a for a in self.activities if a.desaturation)],
            key=lambda d: d.begin,
        )
        resets = self._forecast_resets
        after: float | None = None
        while True:
            crossing = self._momentum.first_crossing(
                self.timeline, level, after=after, demand=demand, reset_at=resets
            )
            if crossing is None:
                return None
            answered = next(
                (d for d in dumps if d.begin - self.ctx.step_size <= crossing <= d.end),
                None,
            )
            if answered is None and waiting:
                following = next((d for d in dumps if d.begin > crossing), None)
                if following is not None:
                    at_capacity = (
                        self._momentum.first_crossing(
                            self.timeline,
                            capacity,
                            after=crossing,
                            demand=True,
                            reset_at=resets,
                        )
                        if capacity is not None
                        else None
                    )
                    if at_capacity is None or at_capacity >= following.begin:
                        answered = following
            if answered is None:
                return crossing
            after = answered.end

    def _reserve_fixed(self) -> None:
        """Start a timeline holding the locked entries and reachable passes."""
        self._reserving = True
        self.ctx = SchedulingContext(
            self.config,
            self.begin,
            self.end,
            step_size=self.step_size,
            simulation_start=self.simulation_start,
            simulation_end=self.simulation_end,
            passes=self.passes,
            coverage=self.coverage,
        )
        for target in self.targets:
            own = getattr(target, "own_timing", None)
            if isinstance(own, ObservationTiming):
                self.ctx.register_timing(int(target.obsid), own)
        self.ctx.slew_rate_fractions = self._slew_caps
        self._battery = self._battery_ledger()
        self._momentum: MomentumForecast | None = None
        if self.config.spacecraft_bus.attitude_control.stored_momentum.enabled:
            self._momentum = MomentumForecast(
                self.config,
                self.ctx,
                start_momentum_eci_n_m_s=self.start_momentum_eci_n_m_s,
                start_attitude=(
                    self.start_state.attitude if self.start_state is not None else None
                ),
                cache=getattr(self, "_momentum_cache", None),
            )
        self._gap_charges_cache: dict[
            tuple[object, ...], tuple[list[_Block], Slew | None]
        ] = {}
        """Charges by gap (see :meth:`_gap_charges`)."""
        self._next_charge_obsid = CHARGE_OBSID
        self._energy: tuple[Additions, ...] = tuple(
            () for _ in range(self._battery.segments)
        )
        """What the plan draws from the battery, by segment and in time order."""
        self.timeline: list[_Block] = []
        self._movable: dict[int, _Request] = {}
        """Science blocks placed by this scheduler that may move later, by id,
        with their requests; locked entries and passes never move."""
        self._successor_blocked = False
        """Whether the last gap searched held a fit that only the activity
        after it prevented."""
        self.unplaced = []
        self._origin: _Block | None = None
        if self.start_state is not None:
            time = self.ctx.ceil_step(self.start_state.time)
            attitude = self.start_state.attitude
            self._origin = _Block(
                entry=PlanEntry(),
                attitude_in=attitude,
                attitude_out=attitude,
                ready=time,
                end=time,
            )

        kept = {id(block.entry) for block in self._kept}
        for entry in self.locked:
            if id(entry) not in kept:
                self._place_locked(entry)
        # Mandatory holds reserve their windows before optional contacts.
        for activity in sorted(self._activities_to_reserve(), key=lambda a: a.begin):
            if (
                activity.begin < self.ctx.uend
                and activity.latest_start + activity.duration_seconds > self.ctx.ustart
            ):
                self._place_activity(activity)
        if self.include_passes:
            for gspass in self.ctx.predict_passes():
                if gspass.requires_tracking:
                    self._place_pass(gspass)
        # Kept blocks keep their slews and re-slew what follows.
        retained = []
        for block in self._kept:
            if self._insert_kept(block):
                retained.append(block)
            else:
                # A rejected block may be placed again, before the resume point too.
                self._resume_from = min(
                    block.slew_start,
                    self._resume_from
                    if self._resume_from is not None
                    else block.slew_start,
                )
        self._kept = retained
        kept = {id(block.entry) for block in self._kept}
        self._kept_visits = {}
        self._kept_visit_windows = {}
        for block in self._kept:
            end = block.entry.collection_end
            if end is not None:
                obsid = int(block.entry.obsid)
                self._kept_visits[obsid] = max(
                    self._kept_visits.get(obsid, float(end)), float(end)
                )
                if block.entry.visit is not None:
                    self._kept_visit_windows[obsid] = max(
                        self._kept_visit_windows.get(obsid, -1), block.entry.visit
                    )
        self._locked_visits: dict[int, list[tuple[float, float]]] = defaultdict(list)
        """Locked and kept science visits by obsid: when each slew starts
        and its collection ends. Cadence visits are kept clear of them."""
        for block in self.timeline:
            entry = block.entry
            if not block.is_fixed and entry.collection_end is not None:
                self._locked_visits[int(entry.obsid)].append(
                    (float(entry.begin), float(entry.collection_end))
                )
        self._ledger = self._recorder_ledger()
        self._volumes = self._ledger.initial_volumes(
            [block.entry for block in self.timeline if id(block.entry) not in kept]
        )
        """Science volume planned in each of the ledger's segments."""
        for block in self._kept:
            self._volumes = self._ledger.add_all(
                self._volumes, self._block_additions(block)
            )
        self._reserving = False
        for name, ledger, offset in self._ledger.members:
            limit = ledger.limit
            over = max(ledger.peaks(self._volumes[offset : offset + ledger.segments]))
            if limit is not None and over + 1e-9 >= limit:
                self._log(
                    self.ctx.ustart,
                    f"Recorder {name} reaches {over:.2f} Gb, its planning limit being "
                    f"{limit:.2f} Gb from locked entries and housekeeping alone",
                )
        self._energy = self._charged_energy(self.timeline)
        self._place_consecutive_groups()
        if self._skip_unused_activities():
            # The group was laid out around an activity that is now skipped:
            # lay the timeline out again without it.
            self._reserve_fixed()

    def _place_consecutive_groups(self) -> None:
        """Place the requests of consecutive observation groups, before any
        other science is planned.

        A group needs time that holds no other science from its first
        observation to its last, so its blocks are placed first and then
        stay where they are: every planner plans the remaining science
        around them (see :meth:`_open_gaps`).
        """
        if not self.config.observation_groups.consecutive:
            return
        self._placing_groups = True
        try:
            self._place_requests(self._with_allocated_time(self._requests()))
        finally:
            self._placing_groups = False

    def _recorder_ledger(self) -> RecorderLedgers:
        return RecorderLedgers(
            self.config,
            self.ctx.ustart,
            self.ctx.uend,
            [block.entry for block in self.timeline if block.is_pass],
            start_volume_gb=self.start_volume_gb,
            step_size=self.ctx.step_size,
            origin=self.ctx.origin,
            coverage=self.ctx.coverage,
        )

    def _fixed_data_changes(
        self, before: Sequence[_Block], after: Sequence[_Block]
    ) -> list[tuple[int, RecorderAmount]]:
        """Data moved with activities and pass ingress, excluding new science."""

        def events(
            blocks: Sequence[_Block],
        ) -> dict[int, list[tuple[int, RecorderAmount]]]:
            result: dict[int, list[tuple[int, RecorderAmount]]] = {}
            for block in blocks:
                if block.is_activity:
                    amounts = self._ledger.activity_additions(block.entry)
                elif block.is_pass:
                    amounts = list(self._ledger.ingress_additions(block.entry))
                else:
                    continue
                result[int(block.entry.obsid)] = [(s, v) for s, v in amounts if v]
            return result

        old, new = events(before), events(after)
        changes: list[tuple[int, RecorderAmount]] = []
        for obsid in sorted(old.keys() | new.keys()):
            prior, current = old.get(obsid, []), new.get(obsid, [])
            if prior != current:
                changes.extend((s, combine_amounts(0.0, v, -1.0)) for s, v in prior)
                changes.extend(current)
        return changes

    def _following_data_changes(
        self, pred: _Block, after: Sequence[_Block], slew: Slew | None
    ) -> list[tuple[int, RecorderAmount]]:
        """Preview resource changes along the following reconnection chain."""
        affected = self._chain_led(after)
        # Fast path: no data-bearing hold or pass follows.
        if not self._fixed_data_changes([], affected):
            return []
        connected = self._reconnected(pred, after, slew)
        return self._fixed_data_changes(after, connected)

    def _battery_ledger(self) -> BatteryLedger:
        """The battery over the horizon, charging in its idle sunlit time."""
        battery = self.config.battery
        start_deficit = (
            self.start_deficit_wh
            if self.start_deficit_wh is not None
            else max(0.0, float(battery.watthour) - float(battery.charge_level))
        )
        return BatteryLedger(
            self.config,
            self.ctx.ustart,
            self.ctx.uend,
            start_deficit_wh=start_deficit,
            step_size=self.ctx.step_size,
            origin=self.ctx.origin,
            drive_state=self.start_drive_state,
        )

    def _timeline_energy(self, timeline: Sequence[_Block]) -> tuple[Additions, ...]:
        """What a timeline draws from the battery, by segment, every span at the
        attitude the spacecraft holds through it: each block over its slew and
        hold, and the idle time between blocks at the attitude the block before
        leaves it in (the start state's, or a freshly started spacecraft's,
        before the first)."""
        ledger = self._battery
        planned: list[list[Addition]] = [[] for _ in range(ledger.segments)]
        cursor = self.ctx.ustart
        held = (
            self._origin.attitude_out
            if self._origin is not None
            else self.ctx.initial_attitude(self.ctx.ustart)
        )

        def add(addition: Addition | None) -> None:
            if addition is not None:
                planned[ledger.segment(addition.begin)].append(addition)

        for block in sorted(timeline, key=lambda b: float(b.entry.begin)):
            begin = float(block.entry.begin)
            if begin > cursor:
                add(ledger.hold_addition(held, ACSMode.IDLE, cursor, begin))
            addition = self._block_addition(block)
            add(addition)
            cursor = max(cursor, addition.end)
            held = block.attitude_out
        if self.ctx.uend > cursor:
            add(ledger.hold_addition(held, ACSMode.IDLE, cursor, self.ctx.uend))
        return tuple(tuple(sorted(group)) for group in planned)

    def _block_addition(self, block: _Block) -> Addition:
        """What a block draws from the battery over its slew and hold, with the
        panels' generation along the slew, at the attitude held, or along a
        contact's tracking profile. A contact goes on drawing until the
        spacecraft is at rest after it."""
        slew = block.slew
        if block.steps:
            addition = self._battery.visit_addition(
                block.steps,
                block.step_slews,
                (
                    (float(slew.startra), float(slew.startdec), float(slew.startroll))
                    if slew is not None
                    else None
                ),
            )
            assert addition is not None
            return addition
        addition = self._battery.addition(
            block.entry,
            rest=block.end if block.is_pass or block.entry.moves else None,
            path=slew.attitude if slew is not None else None,
            path_start=(
                (float(slew.startra), float(slew.startdec), float(slew.startroll))
                if slew is not None
                else None
            ),
            track=block.gspass.attitude_at if block.gspass is not None else None,
            path_at=slew.attitudes if slew is not None else None,
        )
        assert addition is not None
        return addition

    def _charged_energy(self, timeline: Sequence[_Block]) -> tuple[Additions, ...]:
        """A timeline's energy with the charges its idle sunlit time holds."""
        return self._timeline_energy(self._charged_timeline(list(timeline)))

    def _block_additions(self, block: _Block) -> list[tuple[int, RecorderAmount]]:
        """Each science step's data in its store and contact segment."""
        if block.steps:
            return [
                addition
                for step in block.steps
                for addition in self._ledger.science_additions(
                    step,
                    step.collection_seconds_between(step.begin, step.end),
                    float(step.collection_begin or step.begin),
                )
            ]
        return self._ledger.science_additions(
            block.entry,
            _collection_seconds(block),
            float(block.entry.collection_begin or block.ready),
        )

    def _finish(self, timeline: Sequence[_Block]) -> Plan:
        """Record and return the plan for a finished timeline, with its
        charging; the timeline, charged, is then the scheduler's, which the
        momentum forecast reads and the next pass keeps from."""
        timeline = self._plan_charging(list(timeline))
        self._settle_sliding_activities(timeline)
        for block in timeline:
            for step in block.steps:
                step.visit_begin = float(block.entry.begin)
        self.timeline = timeline
        self.plan = Plan(
            entries=[
                step for block in timeline for step in (block.steps or [block.entry])
            ],
            ground_contacts=(
                [
                    (span.begin, span.end, span.station)
                    for span in self.ctx.coverage.scheduled_passes
                ]
                if self.ctx.coverage is not None
                else None
            ),
            metadata={
                "scheduler": self.scheduler_name,
                "step_size": self.ctx.step_size,
            },
        )
        self._log_requirements(self.plan)
        return self.plan

    def _log_requirements(self, plan: Plan) -> None:
        """Log each violation of the mission's requirements that the plan
        alone shows, such as a slew over its class's time. The plan is not
        changed."""
        from ..requirements import check_requirements

        for violation in check_requirements(self.config, list(plan)).violations:
            self._log(
                violation.utime,
                f"Requirement {violation.requirement}: {violation}",
                violation.obsid,
            )

    def _place_requests(self, requests: Sequence[_Request]) -> None:
        """Place snapshots of the highest-ranked request at their earliest fit.

        Re-evaluate values after each snapshot: program shares can change,
        and merging leftover allocated seconds can dilute a request's bonus.
        Requests with only a remainder shorter than ``ss_min`` left are
        placed last (see :attr:`_Request.short_remainder`), except one that
        fits directly after the snapshot of it just placed (see
        :meth:`_continues`).
        """
        # The request for the rest of a target's exposure can start with none,
        # all of it allocated, and take allocated seconds that do not fit.
        active = [request for request in requests if request.wants_more]
        self._group_needed: dict[str, float] = defaultdict(float)
        """Time the requests of each consecutive group still take (see
        :meth:`_member_seconds`)."""
        for request in active:
            if request.group is not None and request.group.consecutive:
                self._group_needed[request.group.name] += self._member_seconds(request)
        order = {id(request): k for k, request in enumerate(requests)}
        placed = dict.fromkeys(order, 0)
        self._program_seconds = dict(self._delivered)
        """Science by program: collected, committed and planned so far."""
        self._cut_short: list[_Request] = []
        """Requests a move has cut short since the last placement."""
        following: ObservationGroup | None = self._group_under_way(active)
        """A group that prefers contiguity whose target was just placed: its
        other targets go next, as the queue follows a group in dispatch. A
        consecutive group is followed until it has finished, and from the
        start where it is already under way."""
        continuing: _Request | None = None
        """A request whose remainder, shorter than ``ss_min``, fits directly
        after the snapshot of it just placed. The spacecraft is already at
        the target, so it is placed next and not with the other short
        remainders."""
        continue_from: float | None = None
        """When that snapshot ends."""
        while active:
            shares = program_shares(self._program_seconds)
            pool = active
            if following is not None:
                members = [r for r in active if r.group is following and r.wants_more]
                if members:
                    pool = members
                else:
                    following = None
            # A member of a consecutive group waits for the members before it.
            pool = [r for r in pool if self._members_turn(r, active)]
            if not pool:
                # Every remaining request follows a group member that this
                # plan is not placing, so none of them can be placed.
                self._drop_members_waiting(active)
                following = None
                continue
            # The original order breaks ties only; a merge can change value
            # even when completion-deficit balancing is disabled. A remainder
            # shorter than ``ss_min`` is placed after every request that can
            # still take a full snapshot, whatever its value: it costs a slew
            # for little science, so it takes only time no full snapshot used.
            request = max(
                pool,
                key=lambda r: (
                    not r.short_remainder or r is continuing,
                    self._value(r, shares),
                    -order[id(r)],
                ),
            )
            if request.timed:
                # The next window to visit; none left ends the request.
                request.select_visit(
                    request.next_visit(
                        self._last_visit.get(int(request.target.obsid)),
                        self.ctx.ustart,
                        after_visit=self._last_visit_window.get(
                            int(request.target.obsid)
                        ),
                    ),
                    self.ctx,
                )
                if request.visit is None:
                    request.remaining = 0.0
            request.budget_left = self._budget_left_in(
                request, self._category_seconds, self._group_seconds
            )
            not_before = self._cadence_release(request)
            if request is continuing and continue_from is not None:
                not_before = max(not_before or continue_from, continue_from)
            block = (
                self._place_snapshot(request, not_before)
                if request.wants_more
                else None
            )
            self._reactivate_cut_short(active, order)
            continuing = continue_from = None
            if block is None and request.timed and request.visit is not None:
                # This window cannot be met; the later ones may be.
                request.skipped.add(request.visit)
                request.remaining -= request.target.per_visit_seconds
                if request.wants_more:
                    continue
            if block is not None:
                # Freeze the value the snapshot was selected at onto its entry,
                # as dispatch does: a Target of Opportunity must beat it to
                # interrupt the observation.
                block.entry.merit = self._value(request, shares)
                collected = _collection_seconds(block)
                request.remaining -= collected
                request.placed_before = True
                placed[id(request)] += 1
                self._record_visit(request, block)
                if request.short_remainder and self._continues(request, block):
                    continuing, continue_from = request, block.end
                following = (
                    request.group
                    if request.group is not None
                    and (request.group.prefer_contiguous or request.group.consecutive)
                    else None
                )
                if request.wants_more:
                    continue
            # By identity: a request for allocated time can equal the request
            # for the rest of its target's exposure field for field.
            active[:] = [r for r in active if r is not request]
            unfinished = request.remaining >= max(
                request.minimum_snapshot, self.ctx.step_size
            )
            self._return_allocated_time(request, active, order)
            if unfinished:
                self._end_consecutive_group(request, active)

        # Checked once all are placed: moving a snapshot later to make room
        # can cut short a request that was already finished.
        for request in requests:
            self._return_allocated_time(request, None, order)
        # Subclasses place again from their own state, in time order.
        self._planned_visits = defaultdict(list)
        for request in requests:
            if id(request) in self._rest_of:
                continue
            request.budget_left = self._budget_left_in(
                request, self._category_seconds, self._group_seconds
            )
            if (
                request.remaining > 0
                and not request.wants_more
                and (
                    request.budget_left is not None
                    and request.budget_left < request.budget_takes
                )
            ):
                self._log(
                    self.ctx.ustart,
                    f"Target {request.target.obsid} left {request.remaining:.0f}s "
                    f"unplanned: its category's time budget leaves "
                    f"{request.budget_left:.0f}s",
                    request.target.obsid,
                )
            if request.wants_more:
                self.unplaced.append(request.target)
                self._log(
                    self.ctx.ustart,
                    f"Target {request.target.obsid} left {request.remaining:.0f}s "
                    f"unplanned after {placed[id(request)]} snapshot(s)",
                    request.target.obsid,
                )

    def _consecutive_group(self, obsid: int) -> ObservationGroup | None:
        """The consecutive observation group ``obsid`` is a member of, if any."""
        group = self.config.observation_groups.group_of(obsid)
        return group if group is not None and group.consecutive else None

    def _members_turn(self, request: _Request, active: Sequence[_Request]) -> bool:
        """Whether a request may be placed now as far as its group's order
        goes: always, unless it is in a consecutive group and a member
        before it still has exposure to collect."""
        return self._waits_for(request, active) is None

    def _waits_for(self, request: _Request, active: Sequence[_Request]) -> int | None:
        """The first member of a consecutive group that ``request`` has to
        follow and that is not finished, or None where it may be placed.

        A member is finished when it has no exposure left once the science
        on the timeline and the science committed outside it are counted.
        An earlier member that still needs exposure blocks ``request`` even
        when this plan is not placing that member (for example because it
        cannot be observed in the horizon). Placing ``request`` would then
        observe it out of order, so it is left for a later plan. A member
        that is not among the scheduler's targets is ignored.
        """
        group = request.group
        if group is None or not group.consecutive:
            return None
        position = group.members.index(int(request.target.obsid))
        placing = {int(r.target.obsid) for r in active}
        placed: dict[int, float] | None = None
        for obsid in group.members[:position]:
            if obsid in placing:
                return obsid
            target = self._targets_by_obsid.get(obsid)
            if target is None or target.done:
                continue
            if placed is None:
                placed = self._reserved_collection()
            exptime = target.exptime if target.exptime is not None else target.ss_max
            left = (
                float(exptime)
                - placed.get(obsid, 0.0)
                - self.reserved_seconds.get(obsid, 0.0)
            )
            if left >= snapshot_min_seconds(target, self.ctx.step_size):
                return obsid
        return None

    def _drop_members_waiting(self, active: list[_Request]) -> None:
        """Remove each request whose consecutive group has an earlier member
        that still needs exposure and is not being placed in this plan. Such
        a request cannot be placed without breaking the group's order."""
        placing = {int(r.target.obsid) for r in active}
        waiting: dict[str, tuple[int, list[_Request]]] = {}
        for request in active:
            obsid = self._waits_for(request, active)
            if obsid is None or obsid in placing or request.group is None:
                continue
            waiting.setdefault(request.group.name, (obsid, []))[1].append(request)
        dropped = {id(r) for _, requests in waiting.values() for r in requests}
        active[:] = [r for r in active if id(r) not in dropped]
        for name, (obsid, requests) in waiting.items():
            self._log(
                self.ctx.ustart,
                f"Consecutive group {name!r} waits for member {obsid}, which "
                f"this plan does not place: members "
                f"{sorted({int(r.target.obsid) for r in requests})} are not placed",
                obsid,
            )

    def _group_under_way(self, active: Sequence[_Request]) -> ObservationGroup | None:
        """A consecutive group that has begun and has members still to
        place: one of its members has collected science, or has science
        committed or kept on the timeline. Its remaining members are placed
        before anything else."""
        on_timeline = {
            int(block.entry.obsid) for block in self.timeline if not block.is_fixed
        }
        begun = {
            int(target.obsid)
            for target in self.targets
            if target.done
            or target.collected_seconds > 0.0
            or self.reserved_seconds.get(int(target.obsid), 0.0) > 0.0
        }
        for request in active:
            group = request.group
            if group is None or not group.consecutive:
                continue
            if any(obsid in on_timeline or obsid in begun for obsid in group.members):
                return group
        return None

    def _end_consecutive_group(self, request: _Request, active: list[_Request]) -> None:
        """End a consecutive group at a member that cannot be finished: the
        members after it are not placed, since they follow it in order."""
        group = request.group
        if group is None or not group.consecutive:
            return
        obsid = int(request.target.obsid)
        if any(int(r.target.obsid) == obsid for r in active):
            return
        dropped = [r for r in active if r.group is group]
        if not dropped:
            return
        active[:] = [r for r in active if r.group is not group]
        self._log(
            self.ctx.ustart,
            f"Consecutive group {group.name!r} ends at member {obsid}, which "
            f"cannot be finished in this plan: members "
            f"{sorted({int(r.target.obsid) for r in dropped})} are not placed",
            obsid,
        )

    def _closed_gaps(self, timeline: Sequence[_Block]) -> frozenset[int]:
        """The positions of ``timeline`` between the first and the last
        block of a consecutive group, where no other science is placed."""
        if not self.config.observation_groups.consecutive:
            return frozenset()
        spans: dict[str, tuple[int, int]] = {}
        for index, block in enumerate(timeline):
            if block.is_fixed:
                continue
            group = self._consecutive_group(int(block.entry.obsid))
            if group is not None:
                first, _ = spans.get(group.name, (index, index))
                spans[group.name] = (first, index)
        return frozenset(
            index
            for first, last in spans.values()
            for index in range(first + 1, last + 1)
        )

    def _open_gaps(self, request: _Request) -> tuple[int, int, frozenset[int]]:
        """The timeline positions a snapshot of ``request`` may be placed
        at, as far as consecutive groups go: the first and last position,
        and the positions between them that are closed.

        No science of another target goes between the first and the last
        block of a consecutive group. A member of such a group goes after
        the group's last block and before the next science of another
        target. The group's first block goes where the time before the next
        science of another target is at least the exposure the group's
        requests still have to place, or runs to the end of the horizon.
        """
        timeline = self.timeline
        own = request.group if request.group is not None else None
        if own is not None and not own.consecutive:
            own = None
        spans: dict[str, tuple[int, int]] = {}
        own_members = set(own.members) if own is not None else set()
        for index, block in enumerate(timeline):
            if block.is_fixed:
                continue
            group = self._consecutive_group(int(block.entry.obsid))
            if group is None:
                continue
            first, _ = spans.get(group.name, (index, index))
            spans[group.name] = (first, index)
        closed: set[int] = set()
        for name, (first, last) in spans.items():
            if own is None or name != own.name:
                closed.update(range(first + 1, last + 1))
        lowest, highest = 0, len(timeline)
        if own is None:
            return lowest, highest, frozenset(closed)
        foreign = [
            index
            for index, block in enumerate(timeline)
            if not block.is_fixed and int(block.entry.obsid) not in own_members
        ]
        if own.name in spans:
            lowest = spans[own.name][1] + 1
            highest = next((index for index in foreign if index >= lowest), highest)
            return lowest, highest, frozenset(closed)
        if self._begun_before_horizon(own):
            return lowest, highest, frozenset(closed)
        needed = self._group_needed.get(own.name, 0.0)
        for index in range(len(timeline) + 1):
            following = next((k for k in foreign if k >= index), None)
            if following is None:
                continue
            pred = self._pred_at(index)
            free_from = max(
                self.ctx.ustart, pred.end if pred is not None else self.ctx.ustart
            )
            if float(timeline[following].entry.begin) - free_from < needed:
                closed.add(index)
        return lowest, highest, frozenset(closed)

    def _member_seconds(self, request: _Request) -> float:
        """Seconds a request still takes as a member of a consecutive group:
        the science it has left, the calibration steps and step slews of a
        sequence visit, and its setup and cleanup, as dispatch counts them.
        The slews between members are not counted. A group whose visits are
        mostly calibration runs far longer than its science, and it is the
        whole run that closes another request's window."""
        target = request.target
        timing = self.ctx.timing_for(int(target.obsid))
        overhead = 0.0
        if isinstance(target, Pointing) and target.sequence is not None:
            overhead = target.sequence_overhead_seconds(
                self.config.spacecraft_bus.attitude_control, timing
            )
        return (
            float(request.remaining)
            + float(overhead)
            + float(timing.setup_seconds)
            + float(timing.cleanup_seconds)
        )

    def _group_start_wait(self, request: _Request, block: _Block) -> float | None:
        """Until when the first observation of a consecutive group with no
        window of its own waits, where ``block`` would begin the group and
        close a time-bound request's window; None where the block may be
        placed (see :func:`~conops.config.observation_groups.group_start_wait`).

        The time-bound requests are the targets outside the group that
        have visit windows still to visit, or a deadline. One can go before
        the group where the group begins late enough to leave it a visit,
        or its shortest snapshot, after its window opens, and then the
        longest slew, from the request to the group.
        """
        group = request.group
        if group is None or not group.consecutive or group.has_window:
            return None
        members = set(group.members)
        if self._begun_before_horizon(group) or any(
            not placed.is_fixed and int(placed.entry.obsid) in members
            for placed in self.timeline
        ):
            return None
        needed = self._group_needed.get(group.name, 0.0)
        start = float(block.entry.collection_begin or block.ready)
        slew = self._longest_slew_steps()
        windows: list[tuple[float, float]] = []
        for target in self.targets:
            if int(target.obsid) in members or target.done:
                continue
            if target.visit_windows:
                windows.extend(
                    (
                        window.start + target.per_visit_seconds + slew,
                        window.deadline,
                    )
                    for index, window in enumerate(target.visit_windows)
                    if window.deadline >= self.ctx.ustart
                    and not target.visit_complete(index)
                )
            elif target.deadline is not None and target.deadline >= self.ctx.ustart:
                windows.append(
                    (
                        self.ctx.ustart
                        + snapshot_min_seconds(target, self.ctx.step_size)
                        + slew,
                        float(target.deadline),
                    )
                )
        return group_start_wait(start, needed, windows)

    def _begun_before_horizon(self, group: ObservationGroup) -> bool:
        """Whether a member of ``group`` collected science before this plan."""
        members = set(group.members)
        return any(
            int(target.obsid) in members
            and (
                target.done
                or target.collected_seconds > 0.0
                or self.reserved_seconds.get(int(target.obsid), 0.0) > 0.0
            )
            for target in self.targets
        )

    def _reactivate_cut_short(
        self, active: list[_Request], order: Mapping[int, int]
    ) -> None:
        """Put requests a move cut short back among those still to place.

        A finished request cut short by at least ``ss_min`` can be placed
        again. ``active`` keeps the original tie order; selection uses each
        request's current value. This always ends: a cut is
        only made when it raises the plan's value-weighted science.
        """
        waiting = {id(request) for request in active}
        for request in self._cut_short:
            if id(request) not in waiting and request.wants_more:
                active.append(request)
                waiting.add(id(request))
        self._cut_short = []
        active.sort(key=lambda request: order[id(request)])

    def _return_allocated_time(
        self,
        request: _Request,
        active: list[_Request] | None,
        order: Mapping[int, int],
    ) -> None:
        """Give allocated seconds that did not fit their span to the rest of
        the target's exposure, and put that back among ``active`` if it can
        now take another snapshot."""
        rest = self._rest_of.get(id(request))
        if rest is None or request.remaining <= 0.0:
            return
        sibling = None
        if active is not None and not _usable(rest, rest.remaining + request.remaining):
            # Too few for the rest to plan: a snapshot of the target's
            # allocated time still to place takes them instead.
            sibling = next(
                (
                    r
                    for r in active
                    if r is not request and self._rest_of.get(id(r)) is rest
                ),
                None,
            )
        if sibling is not None:
            self._merge_allocated_time(sibling, request)
            return
        rest.remaining += request.remaining
        request.remaining = 0.0
        if (
            active is not None
            and all(r is not rest for r in active)
            and rest.wants_more
        ):
            active.append(rest)
            active.sort(key=lambda r: order[id(r)])

    def _merge_allocated_time(self, into: _Request, request: _Request) -> None:
        """Move ``request``'s remaining seconds to ``into``, a request for
        allocated time of the same target, with the bonus each part of them
        has in ``into``'s span: the factor becomes their seconds-weighted
        mean. Seconds from another span have none of their bonus there.
        ``into`` is placed whole while one snapshot holds it."""
        seconds = into.remaining + request.remaining
        moved = request.value_factor if request.span == into.span else 1.0
        factor = (into.value_factor * into.remaining + moved * request.remaining) / (
            seconds
        )
        into.steady_value = into.steady_value / into.value_factor * factor
        unallocated = into.merit.value - into.merit.allocation
        into.merit = into.merit.model_copy(
            update={"allocation": (factor - 1.0) * unallocated}
        )
        into.value_factor = factor
        into.remaining = seconds
        into.whole = seconds <= float(into.target.ss_max)
        request.remaining = 0.0

    def _value(self, request: _Request, shares: Mapping[str, float]) -> float:
        """Value of a snapshot of ``request`` when the plan delivers ``shares``."""
        if not self._deficit_weight:
            return request.steady_value
        return request.steady_value + request.value_factor * self._deficit_weight * (
            MeritModel.completion_deficit(request.category, shares)
        )

    def _cadence_release(self, request: _Request) -> float | None:
        """Earliest slew start of the request's next visit, if cadence spaces them."""
        if request.cadence is None:
            return None
        # Planned visits are spaced in _next_locked_visit, before or after.
        last = self._visited_before.get(int(request.target.obsid))
        return None if last is None else last + request.cadence

    def _next_locked_visit(
        self, request: _Request, start: float
    ) -> tuple[float, float] | None:
        """Return the first locked or planned visit a cadence visit starting
        at ``start`` must end before.

        Visits are spaced by the cadence: a visit must start at least a
        cadence after another visit's collection ends, or end at least a
        cadence before its slew starts. Returns that visit's slew start and
        collection end, or None if the request has no cadence or ``start`` is
        clear of every other visit.
        """
        if request.cadence is None:
            return None
        obsid = int(request.target.obsid)
        visits = sorted(
            [
                *self._locked_visits.get(obsid, ()),
                *(
                    (float(block.entry.begin), float(block.entry.collection_end))
                    for block in self._planned_visits.get(obsid, ())
                    if block is not self._refitting
                    and block.entry.collection_end is not None
                ),
            ]
        )
        return next(
            (
                (locked_start, locked_end)
                for locked_start, locked_end in visits
                if start < locked_end + request.cadence
            ),
            None,
        )

    @staticmethod
    def _budget_left_in(
        request: _Request,
        categories: Mapping[str, float],
        groups: Mapping[str, float],
    ) -> float | None:
        """Science the request's category and group may still collect within
        their time budgets, with ``categories`` and ``groups`` collected and
        planned; None without a budget."""
        lefts = []
        cap = request.category.time_budget_seconds
        if cap is not None:
            lefts.append(max(0.0, cap - categories.get(request.category.name, 0.0)))
        group = request.group
        if group is not None and group.time_budget_seconds is not None:
            lefts.append(
                max(0.0, group.time_budget_seconds - groups.get(group.name, 0.0))
            )
        return min(lefts) if lefts else None

    def _record_visit(self, request: _Request, block: _Block) -> None:
        """Count a placed snapshot towards its program and the target's last visit."""
        entry = block.entry
        # Count only a sequence's science steps.
        seconds = _collection_seconds(block)
        program = request.category.program_name
        self._program_seconds[program] = (
            self._program_seconds.get(program, 0.0) + seconds
        )
        name = request.category.name
        self._category_seconds[name] = self._category_seconds.get(name, 0.0) + seconds
        if request.group is not None:
            self._group_seconds[request.group.name] = (
                self._group_seconds.get(request.group.name, 0.0) + seconds
            )
        if (
            request.cadence is not None or request.timed
        ) and entry.collection_end is not None:
            obsid = int(request.target.obsid)
            # Allocated time can place a target's later visit first.
            self._last_visit[obsid] = max(
                self._last_visit.get(obsid, float("-inf")), float(entry.collection_end)
            )
            self._planned_visits[obsid].append(block)
            if entry.visit is not None:
                self._last_visit_window[obsid] = max(
                    self._last_visit_window.get(obsid, -1), entry.visit
                )

    # ── Requests ──────────────────────────────────────────────────────────

    def _requests(self) -> list[_Request]:
        """Return the requests in planning order: value, then a stable tie-break."""
        merit_model = MeritModel(self.config)
        # Science committed outside this plan or locked into it will be
        # collected before what this plan places.
        reserved = self._reserved_collection()
        for obsid, seconds in self.reserved_seconds.items():
            reserved[obsid] += seconds
        seed = self.config.random_seed if self.config.random_seed is not None else 0
        self._delivered: dict[str, float] = {}
        """Science already collected, by program."""
        self._category_seconds: dict[str, float] = {}
        """Science collected, committed and planned so far, by category, for
        the categories' time budgets."""
        self._group_seconds: dict[str, float] = {}
        """The same by observation group, for the groups' time budgets."""
        self._last_visit: dict[int, float] = {}
        """When each cadence target was last observed, collected or planned."""
        self._last_visit_window = dict(self._kept_visit_windows)
        for target in self.targets:
            obsid = int(target.obsid)
            if target.visit_windows:
                # An explicit empty history stays empty.
                self._last_visit_window.setdefault(obsid, -1)
            reserved_window = self.reserved_visit_windows.get(obsid)
            if reserved_window is not None:
                self._last_visit_window[obsid] = max(
                    self._last_visit_window.get(obsid, -1), reserved_window
                )
            if target.visits_done:
                self._last_visit_window[obsid] = max(
                    self._last_visit_window.get(obsid, -1), *target.visits_done
                )
            seconds = target.collected_seconds + reserved.get(obsid, 0.0)
            if seconds > 0.0:
                category = merit_model.category(target)
                program = category.program_name
                self._delivered[program] = self._delivered.get(program, 0.0) + seconds
                self._category_seconds[category.name] = (
                    self._category_seconds.get(category.name, 0.0) + seconds
                )
                group = merit_model.group(target)
                if group is not None:
                    self._group_seconds[group.name] = (
                        self._group_seconds.get(group.name, 0.0) + seconds
                    )
            last_collection = target.last_collection_time
            if last_collection is not None and target.visit_windows:
                # A visit cut short is taken again in its window: it is
                # the last visit only once a whole visit has been collected.
                index = target.visit_index_at(last_collection)
                if index is not None and not target.visit_complete(index):
                    last_collection = None
            visits = [
                t
                for t in (
                    last_collection,
                    self.reserved_visits.get(obsid),
                    self._kept_visits.get(obsid),
                )
                if t is not None
            ]
            if visits:
                self._last_visit[obsid] = max(visits)
        self._visited_before = dict(self._last_visit)
        """When each cadence target was last observed before this plan."""
        self._planned_visits = defaultdict(list)
        self._refitting = None
        shares = program_shares(self._delivered)
        cadence_weight = merit_model.cadence_weight
        requests = []
        for target in self.targets:
            check = getattr(target, "check_instrument_modes", None)
            if callable(check) and not target.done:
                # A request naming no modes uses every instrument with modes.
                check()
            exptime = target.exptime if target.exptime is not None else target.ss_max
            remaining = float(exptime) - reserved.get(int(target.obsid), 0.0)
            candidates: list[int] = []
            if target.visit_windows:
                # One visit per window still to come: not visited, not after
                # a committed visit's window, and not closed before the plan.
                visited = set(target.visits_done)
                index = self._last_visit_window.get(int(target.obsid))
                if index is not None:
                    visited.update(range(index + 1))
                candidates = [
                    k
                    for k, window in enumerate(target.visit_windows)
                    if k not in visited and window.deadline >= self.ctx.ustart
                ]
                remaining = target.per_visit_seconds * len(candidates)
            grouped = merit_model.groups.position(int(target.obsid)) is not None
            if grouped != self._placing_groups:
                # Consecutive groups are placed in a pass of their own.
                continue
            if (
                target.done
                or int(target.obsid) in self.held
                or int(target.obsid) in self._momentum_rejected
                or remaining < snapshot_min_seconds(target, self.ctx.step_size)
            ):
                continue
            category = merit_model.category(target)
            merit = merit_model.value_terms(
                target, self.ctx.ustart, delivered_shares=shares
            )
            cadence = category.cadence_seconds if cadence_weight > 0.0 else None
            requests.append(
                _Request(
                    target=target,
                    merit=merit,
                    remaining=remaining,
                    windows=self._windows_of(target),
                    category=category,
                    # Visits wait for their cadence, so each has full pressure.
                    steady_value=merit.base
                    + merit.urgency
                    + (cadence_weight if cadence is not None else 0.0),
                    cadence=cadence,
                    visit_candidates=candidates,
                    group=merit_model.group(target),
                    step=self.ctx.step_size,
                )
            )
        self._deficit_weight = merit_model.completion_deficit_weight
        self._seed = seed
        self._shares = shares
        # Allocated time is worth its request's value plus the bonus.
        self._allocated_factor = 1.0 + self.allocation_bonus
        requests.sort(key=self._rank, reverse=True)
        self._cadences = {
            int(request.target.obsid): request.cadence
            for request in requests
            if request.cadence is not None
        }
        return requests

    def _entry_visibility(self, entry: PlanEntry) -> None:
        """Give a candidate entry its windows, reusing a matching candidate's."""
        constraint = entry.constraint
        roll_free = entry.uses_mounted_attitude() or (
            constraint is not None and constraint.ignore_roll
        )
        key = (
            int(entry.obsid),
            None if entry.track else (float(entry.ra), float(entry.dec)),
            None if roll_free else round(float(entry.roll), 6),
        )
        windows = self._entry_windows.get(key)
        if windows is None:
            target = self._target_of(entry) if roll_free else None
            if target is not None:
                # The target's own windows, computed once and kept.
                if not target.windows:
                    target.visibility()
                windows = [list(w) for w in target.windows]
            else:
                entry.visibility()
                windows = [list(w) for w in entry.windows]
            self._entry_windows[key] = windows
        entry.windows = [list(w) for w in windows]

    def _target_of(self, entry: PlanEntry) -> Pointing | None:
        """The target whose windows a candidate entry shares; None where none does."""
        target = self._targets_by_obsid.get(int(entry.obsid))
        if (
            target is None
            or bool(target.track) != bool(entry.track)
            or target.instrument_name != entry.instrument_name
        ):
            return None
        if target.track:
            return target
        if (float(target.ra), float(target.dec)) == (float(entry.ra), float(entry.dec)):
            return target
        return None

    def _windows_of(self, target: Pointing) -> list[tuple[float, float]]:
        """The target's visibility windows over the horizon, computed once
        for every pass of the plan: the horizon and the constraints are the
        same in each."""
        obsid = int(target.obsid)
        windows = self._visibility_windows.get(obsid)
        if windows is None:
            windows = self._visibility_windows[obsid] = self.ctx.visibility_windows(
                target
            )
        return list(windows)

    def _rank(self, request: _Request) -> tuple[float, int]:
        """Planning order: value, then a stable tie-break.

        Ranked by the value of a visit when it is placed, as selection uses:
        a cadence target's visits wait until they are due, so each has the
        full cadence value, not the part it has at the start of the horizon.
        """
        payload = f"{self._seed}:{request.target.obsid}".encode()
        tie_break = int.from_bytes(
            hashlib.blake2b(payload, digest_size=8).digest(), "big"
        )
        return self._value(request, self._shares), tie_break

    def _with_allocated_time(self, requests: Sequence[_Request]) -> list[_Request]:
        """Requests to place: allocated time first, in its span, then the rest.

        Each span of a request's allocated time becomes a request for those
        seconds, limited to the span, its value raised by
        ``_allocated_factor``. Seconds too few for a snapshot stay with the
        rest of the target's exposure. Where the rest would otherwise be too
        few for a snapshot, a span takes them too, in one more snapshot if
        need be; that snapshot is placed whole or not at all, with the bonus
        for its allocated seconds spread over it. Allocated
        seconds that do not fit their span go back to the rest (see
        :meth:`_place_requests`).
        """
        self._rest_of = {}
        if self.allocated is None:
            return list(requests)
        placing = []
        for request in requests:
            rest = request.model_copy()
            left = request.remaining
            ss_min = float(snapshot_min_seconds(request.target))
            ss_max = float(request.target.ss_max)
            for span in self.allocated.get(int(request.target.obsid), []):
                allocated = min(span.seconds, left)
                if allocated <= 0.0 or allocated < ss_min:
                    continue
                # Pieces of the span's time: seconds, the allocated ones among
                # them, and whether they are placed whole.
                pieces = [(allocated, allocated, False)]
                if 0.0 < left - allocated < ss_min:
                    # What is left would be too short for a snapshot of its
                    # own. Take it all, as one snapshot so that cutting it
                    # short strands none, or, if that is longer than a
                    # snapshot, split off a snapshot's worth to take it with.
                    if left - ss_min >= ss_min:
                        first = left - ss_min
                        pieces = [
                            (first, first, False),
                            (ss_min, allocated - first, ss_min <= ss_max),
                        ]
                    else:
                        pieces = [(left, allocated, left <= ss_max)]
                for seconds, bonused, whole in pieces:
                    # The bonus is for the allocated seconds, spread over all.
                    factor = 1.0 + self.allocation_bonus * bonused / seconds
                    part = request.model_copy(
                        update={
                            "remaining": seconds,
                            "windows": [
                                (max(w0, span.begin), min(w1, span.end))
                                for w0, w1 in request.windows
                                if w0 < span.end and span.begin < w1
                            ],
                            "merit": request.merit.model_copy(
                                update={
                                    "allocation": (factor - 1.0) * request.merit.value,
                                }
                            ),
                            "steady_value": request.steady_value * factor,
                            "value_factor": factor,
                            "span": (span.begin, span.end),
                            "whole": whole,
                        }
                    )
                    self._rest_of[id(part)] = rest
                    placing.append(part)
                    left -= seconds
            rest.remaining = left
            placing.append(rest)
        # Stable, so a request's spans keep their time order.
        placing.sort(key=self._rank, reverse=True)
        return placing

    def _reserved_collection(self) -> dict[int, float]:
        """Return the collection seconds the locked and kept science already
        holds per request."""
        reserved: dict[int, float] = defaultdict(float)
        for block in self.timeline:
            if block.is_fixed:
                continue
            reserved[int(block.entry.obsid)] += _collection_seconds(block)
        return reserved

    # ── Timeline neighbours and connections ──────────────────────────────

    def _pred_at(self, index: int) -> _Block | None:
        """Return the block before timeline position ``index``.

        The first position follows the start state, if the plan has one.
        """
        return self.timeline[index - 1] if index > 0 else self._origin

    def _start_attitude(self, pred: _Block | None, utime: float) -> Attitude:
        """Return the attitude a slew starting at ``utime`` leaves from."""
        if pred is None:
            return self.ctx.initial_attitude(utime)
        return pred.attitude_out

    def _earliest_start(self, pred: _Block | None) -> float:
        """Return the first step a slew after ``pred`` can start."""
        if pred is None:
            return self.ctx.ustart
        return self.ctx.ceil_step(pred.end)

    def _idle_limit(self, pred: _Block | None, earliest: float, until: float) -> float:
        """Return the latest step a slew can start while ``pred``'s held attitude stays safe."""
        # The first command also needs a known, safe origin.
        violation = self.ctx.first_hold_violation(
            self._start_attitude(pred, earliest), earliest, until, ACSMode.IDLE
        )
        return until if violation is None else violation

    def _connect(
        self,
        pred: _Block | None,
        block: _Block,
        earliest: float,
        attitude_in: Attitude | None = None,
    ) -> Slew | None:
        """Find the slew into ``block`` after ``pred``, starting as late as allowed.

        Starting late keeps any wait at ``pred``'s attitude rather than at the
        block's. Returns None if no start from ``earliest`` reaches the block by
        its ready time with every check passing. A block that follows is
        reached by a slew of no length to the attitude it is at, which it
        must then hold through its length; where that attitude cannot be
        held, through the block or on through the idle time to the block
        after it, the block searches safe hold attitudes with a validated
        ingress instead.

        A cadence visit already on the timeline keeps its slew start as the
        earliest it may start (see :meth:`_cadence_floor`).
        """
        floor = self._cadence_floor(block)
        if floor is not None:
            earliest = max(earliest, floor)
        slew = self._connect_to(pred, block, earliest, attitude_in)
        if slew is None and block.follows and attitude_in is None:
            mode = block.entry.activity_mode
            for target in self.ctx.idle_hold_candidates(
                self._start_attitude(pred, earliest), block.ready
            ):
                if (
                    self.ctx.first_hold_violation(
                        target,
                        block.ready,
                        self.ctx.ceil_step(self._required_hold_end(block)),
                        mode,
                    )
                    is not None
                ):
                    continue
                slew = self._connect_to(pred, block, earliest, target)
                if slew is not None:
                    break
        return slew

    def _cadence_floor(self, block: _Block) -> float | None:
        """The earliest the slew into a cadence visit already on the
        timeline may start when the slew is found again: where it starts
        now. None for any other block.

        The visit was placed with its slew starting at least a cadence after
        the request's previous visit ended. A snapshot placed before it can
        make the slew into it longer, and a slew that still arrives when the
        visit begins then starts earlier. Starting no earlier than it did
        keeps the visit's spacing, as a visit moved later keeps it (see
        :meth:`_fit_delaying_run`).
        """
        if block.is_fixed or block.slew is None:
            return None
        if int(block.entry.obsid) not in self._cadences:
            return None
        return float(block.slew.slewstart)

    def _connect_to(
        self,
        pred: _Block | None,
        block: _Block,
        earliest: float,
        attitude_in: Attitude | None,
    ) -> Slew | None:
        """Find the slew into ``block`` after ``pred`` to ``attitude_in``, or to
        the block's own attitude, or, for a block that follows, the attitude
        it is at."""
        if block.is_pass:
            obstype = ObsType.GSP
        elif block.is_charge:
            obstype = ObsType.CHARGE
        elif block.is_activity:
            obstype = ObsType.IDLE
        else:
            obstype = ObsType.PPT
        idle_limit = self._idle_limit(pred, earliest, block.ready)

        start = self.ctx.floor_step(block.ready)
        while start >= earliest:
            if start > idle_limit:
                start -= self.ctx.step_size
                continue
            if attitude_in is not None:
                target = attitude_in
            elif block.follows:
                # The block takes the attitude it is at: no slew.
                target = self._start_attitude(pred, start)
            else:
                target = block.attitude_in
            slew = self.ctx.slew(
                self._start_attitude(pred, start),
                target,
                start,
                obstype=obstype,
                obsid=block.entry.obsid,
            )
            if slew.slewend > block.ready:
                start = min(
                    start - self.ctx.step_size,
                    self.ctx.floor_step(block.ready - slew.slewtime),
                )
                continue
            verdict = self._connection_verdict(block, slew, target)
            if verdict is _Verdict.OK:
                return slew
            if verdict is _Verdict.WAIT_NOT_ALLOWED:
                # Starting earlier only lengthens the wait that failed.
                return None
            start -= self.ctx.step_size
        return None

    def _connection_verdict(
        self, block: _Block, slew: Slew, target: Attitude
    ) -> "_Verdict":
        """Check a slew into ``block`` and the wait at its attitude before it starts."""
        mode = ACSMode.PASS if block.is_pass else ACSMode.SLEWING
        if self.ctx.first_slew_violation(slew, mode) is not None:
            return _Verdict.SLEW_NOT_ALLOWED
        if block.is_pass:
            # After the ingress slew, ACS idles on the track until contact.
            wait_violation = self.ctx.first_hold_violation(
                target,
                slew.slewend,
                self.ctx.ceil_step(block.ready),
                ACSMode.IDLE,
            )
        elif block.is_activity:
            wait_violation = self.ctx.first_hold_violation(
                target, slew.slewend, self.ctx.ceil_step(block.ready), ACSMode.IDLE
            )
            if wait_violation is None:
                mode = block.entry.activity_mode
                wait_violation = self.ctx.first_hold_violation(
                    target,
                    block.ready,
                    self.ctx.ceil_step(self._required_hold_end(block)),
                    mode,
                )
        elif block.is_charge:
            # A following block holds the attitude it is given through its
            # length too; a reserved one was checked when it was placed.
            until = block.end if block.follows else block.ready
            wait_violation = self.ctx.first_hold_violation(
                target, slew.slewend, self.ctx.ceil_step(until), ACSMode.IDLE
            )
        else:
            # ACS only flies a science slew the target is visible for.
            needed = self._visibility_needed_at(slew)
            if not block.entry.visible(needed, needed):
                return _Verdict.SLEW_NOT_ALLOWED
            wait_violation = self.ctx.first_science_violation(
                block.entry, target, slew.slewend, block.ready
            )
        return _Verdict.OK if wait_violation is None else _Verdict.WAIT_NOT_ALLOWED

    def _insertion_index(self, ready: float) -> int:
        """Return where a block ready at ``ready`` goes in the timeline."""
        for index, block in enumerate(self.timeline):
            if block.ready > ready:
                return index
        return len(self.timeline)

    def _insert_fixed(self, block: _Block) -> bool:
        """Insert a block whose timing is fixed, reconnecting its successor."""
        index = self._insertion_index(block.ready)
        pred = self._pred_at(index)
        succ = self.timeline[index] if index < len(self.timeline) else None
        if pred is not None and self.ctx.ceil_step(pred.end) > block.ready:
            return False
        slew = self._connect(pred, block, self._earliest_start(pred))
        if slew is None:
            return False
        succ_slew = None
        if succ is not None:
            reached = self._followed(block, slew) if block.follows else block
            chain = self._connect_chain(reached, self.timeline[index:])
            if chain is None:
                return False
            succ_slew = chain[0][1]
        self._commit(index, block, slew, succ, succ_slew)
        return True

    def _insert_kept(self, block: _Block) -> bool:
        """Put a kept science block back; False where what follows is unreachable."""
        assert block.slew is not None
        # A settled sliding hold may start before this slew arrives.
        index = self._insertion_index(block.slew_start)
        if index > 0:
            previous = self.timeline[index - 1]
            if previous.is_activity and previous.ready == block.slew_start:
                # Put the slew before a hold settled to this start.
                index -= 1
        pred = self._pred_at(index)
        if pred is not None and self.ctx.ceil_step(pred.end) > block.slew_start:
            return False
        succ = self.timeline[index] if index < len(self.timeline) else None
        succ_slew = None
        if succ is not None:
            succ_slew = self._successor_slew(block, succ, self.timeline[index + 1 :])
            if succ_slew is None:
                self._log(
                    float(block.entry.begin),
                    f"Kept entry {block.entry.obsid} cannot be followed from its "
                    "attitude; placing it again",
                    block.entry.obsid,
                )
                return False
        self._commit(index, block, block.slew, succ, succ_slew)
        return True

    def _commit(
        self,
        index: int,
        block: _Block,
        slew: Slew,
        succ: _Block | None,
        succ_slew: Slew | None,
    ) -> None:
        """Insert ``block`` and record its slew and its successor's new slew.

        A successor that is a contact adds what its slew generates to the
        recorder; once the ledger exists, that is kept current here.
        """
        track_data = not self._reserving and getattr(self, "_ledger", None) is not None
        previous = (
            [
                b.model_copy(update={"entry": b.entry.model_copy()})
                for b in self.timeline
                if b.is_activity or b.is_pass
            ]
            if track_data
            else []
        )
        self._apply_slew(block, slew)
        if succ is not None and succ_slew is not None:
            self._apply_slew(succ, succ_slew)
        self.timeline.insert(index, block)
        if succ is not None and succ.activity is not None:
            # An activity that may begin late follows what is now before it.
            self._settle_block(succ, block.end)
        if block.follows:
            self._reconnect_following(index)
        elif succ is not None and succ.follows:
            self._reconnect_following(index + 1)
        if track_data:
            self._volumes = self._ledger.add_all(
                self._volumes, self._fixed_data_changes(previous, self.timeline)
            )
        if not self._reserving:
            # The energy is taken once at the end (see _reserve_fixed).
            self._energy = self._charged_energy(self.timeline)

    @staticmethod
    def _apply_slew(block: _Block, slew: Slew) -> None:
        """Record a block's incoming slew on the block and its plan entry; a
        following block takes the attitude the slew ends at."""
        block.slew = slew
        entries = [block.entry, *block.steps[:1]]
        for entry in entries:
            entry.begin = float(slew.slewstart)
            entry.slewtime = int(slew.slewtime)
            entry.slew_rate_fraction = float(slew.rate_fraction)
            entry.slewdist = float(slew.slewdist)
            entry.great_circle_deg = float(slew.great_circle_deg)
        if block.activity is not None:
            # A zero-length connection follows the settled hold's start.
            if slew.slewtime == 0:
                block.entry.begin = block.ready
                block.slew = slew.model_copy(
                    update={"slewstart": block.ready, "slewend": block.ready}
                )
            block.entry.end = block.end
        if block.step_slews:
            block.step_slews[0] = slew
        if block.follows:
            attitude = (float(slew.endra), float(slew.enddec), float(slew.endroll))
            block.attitude_in = block.attitude_out = attitude
            block.entry.ra, block.entry.dec, block.entry.roll = attitude

    @staticmethod
    def _followed(block: _Block, slew: Slew) -> _Block:
        """A stand-in for a following ``block`` reached by ``slew``, at the
        attitude the slew ends at, for connecting the block after it."""
        attitude = (float(slew.endra), float(slew.enddec), float(slew.endroll))
        return block.model_copy(
            update={"attitude_in": attitude, "attitude_out": attitude, "slew": slew}
        )

    def _connect_chain(
        self, pred: _Block | None, after: Sequence[_Block]
    ) -> list[tuple[_Block, Slew]] | None:
        """The slews into the first of ``after`` from ``pred`` and, while the
        block reached follows, into the block after it, which the following
        block's new attitude must reach; None if any cannot be found."""
        chain: list[tuple[_Block, Slew]] = []
        for block in after:
            slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is None:
                return None
            chain.append((block, slew))
            if not block.follows:
                break
            pred = self._followed(block, slew)
        return chain

    @staticmethod
    def _chain_led(beyond: Sequence[_Block]) -> list[_Block]:
        """The blocks a following block's attitude reaches: those after it
        up to and including the first that does not follow."""
        led: list[_Block] = []
        for block in beyond:
            led.append(block)
            if not block.follows:
                break
        return led

    def _reconnected(
        self, pred: _Block | None, after: Sequence[_Block], first: Slew | None
    ) -> list[_Block]:
        """The blocks ``after`` ``pred`` with the slews a following chain
        needs, on copies: the first takes ``first``, each following block
        the attitude it is given, and the block after a following one a
        slew from it; the rest are as they are."""
        if not after:
            return []
        result: list[_Block] = []
        index = 0
        for index, block in enumerate(after):
            if index == 0:
                slew = first
                if slew is None and block.follows:
                    slew = self._connect(pred, block, self._earliest_start(pred))
            else:
                slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is None and index > 0:
                raise RuntimeError(
                    f"The block after {pred.entry.obsid if pred else 'the start'} "
                    "cannot be reached from the attitude it follows"
                )
            copy = self._copy_for_reconnection(block)
            if slew is not None:
                self._apply_slew(copy, slew)
            if index == 0 and copy.activity is not None:
                # An activity that may begin late follows what is now before it.
                self._settle_block(copy, pred.end if pred is not None else None)
            result.append(copy)
            if not copy.follows:
                break
            pred = copy
        result.extend(after[index + 1 :])
        return result

    def _reconnect_following(self, index: int) -> None:
        """Re-derive, in place, the slews into the blocks after timeline
        position ``index`` while the block before each follows."""
        while index + 1 < len(self.timeline) and self.timeline[index].follows:
            pred, block = self.timeline[index], self.timeline[index + 1]
            if block.activity is not None:
                self._settle_block(block, pred.end)
            slew = self._connect(pred, block, self._earliest_start(pred))
            if slew is None:
                raise RuntimeError(
                    f"Block {block.entry.obsid} cannot be reached from the "
                    f"attitude activity {pred.entry.obsid} follows"
                )
            self._apply_slew(block, slew)
            index += 1

    # ── Locked entries and passes ────────────────────────────────────────

    def _place_locked(self, entry: PlanEntry) -> None:
        """Keep a locked science entry's collection window, recomputing its slew."""
        if entry.collection_begin is None or entry.collection_end is None:
            raise ValueError(
                f"Locked entry {entry.obsid} needs a collection window to keep"
            )
        if (
            float(entry.collection_begin) < self.ctx.ustart
            or float(entry.end) > self.ctx.uend
        ):
            self._log(
                float(entry.begin),
                f"Locked entry {entry.obsid} is outside the planning horizon; "
                "leaving it out",
                entry.obsid,
            )
            return
        if float(entry.collection_end) + self.ctx.post_collection_for(
            int(entry.obsid)
        ) > float(entry.end):
            self._log(
                float(entry.begin),
                f"Locked entry {entry.obsid} does not reserve its post-collection "
                "time; leaving it out",
                entry.obsid,
            )
            return
        Plan(entries=[entry]).bind_runtime(self.config, self.ctx.ephem)
        attitude = entry.target_body_attitude()
        rest, final_attitude = science_rest(
            entry, self.config.spacecraft_bus.attitude_control
        )
        block = _Block(
            entry=entry,
            attitude_in=attitude,
            attitude_out=final_attitude,
            ready=float(entry.collection_begin) - self.ctx.setup_for(int(entry.obsid)),
            end=rest,
        )
        entry.visibility()
        # The slew in only reaches the attitude; the lock must also hold it for
        # its whole setup, collection and cleanup budget.
        violation = self.ctx.first_science_violation(
            entry, attitude, block.ready, self.ctx.ceil_step(block.end)
        )
        if violation is not None:
            self._log(
                violation,
                f"Locked entry {entry.obsid} cannot hold its attitude at "
                f"{unixtime2date(violation)}; leaving it out",
                entry.obsid,
            )
            return
        if not self._insert_fixed(block):
            self._log(
                float(entry.begin),
                f"Locked entry {entry.obsid} cannot be reached; leaving it out",
                entry.obsid,
            )

    def _settle_sliding_activities(self, timeline: Sequence[_Block]) -> None:
        """Hold each activity that may begin late, within a slide window or
        after another activity, from when what precedes it on the timeline
        has ended: at its start at the earliest and where it was reserved at
        the latest, for its length."""
        for index, block in enumerate(timeline):
            if not block.is_activity:
                continue
            previous = timeline[index - 1] if index > 0 else None
            self._settle_block(block, previous.end if previous is not None else None)
            mode = block.entry.activity_mode
            violation = self.ctx.first_hold_violation(
                block.attitude_out,
                block.ready,
                self.ctx.ceil_step(self._required_hold_end(block)),
                mode,
            )
            if block.arrival > block.ready or violation is not None:
                activity = block.activity or next(
                    a
                    for a in self._activities_to_reserve()
                    if a.obsid == block.entry.obsid
                )
                raise ActivitySchedulingError(
                    activity, "the settled hold is unsafe or its ingress arrives late"
                )

    def _settle_block(self, block: _Block, previous_end: float | None) -> None:
        """Hold a late-starting block between its activity's start and reservation."""
        activity = block.activity
        if activity is None:
            return
        begin = max(activity.begin, self.ctx.ceil_step(self.ctx.ustart))
        if previous_end is not None:
            begin = max(begin, self.ctx.ceil_step(previous_end))
        if (
            block.slew is not None
            and block.slew.slewtime > 0
            and (previous_end is None or float(block.slew.slewstart) >= previous_end)
        ):
            begin = max(begin, self.ctx.ceil_step(float(block.slew.slewend)))
        begin = min(begin, self._reserved_ready(block))
        block.ready = begin
        block.end = self._activity_end(activity, begin)
        if block.slew is not None and block.slew.slewtime == 0:
            block.slew = block.slew.model_copy(
                update={"slewstart": begin, "slewend": begin}
            )
        block.entry.begin = (
            float(block.slew.slewstart)
            if block.slew is not None and float(block.slew.slewend) <= begin
            else begin
        )
        block.entry.end = block.end
        block.entry.activity_hold_begin = begin
        block.entry.activity_hold_end = begin + activity.duration_seconds

    def _required_hold_end(self, block: _Block) -> float:
        """Validate the whole reservation, even when this horizon exports a fragment."""
        held_end = block.entry.activity_hold_end
        end = block.end if held_end is None else max(block.end, held_end)
        return min(end, self.ctx.simulation_end.timestamp(), self.ctx.ephem_end)

    def _activity_end(self, activity: ScheduledActivity, begin: float) -> float:
        """Reserve the activity's fragment inside this horizon."""
        return min(
            begin + activity.duration_seconds,
            self.ctx.uend,
            self.ctx.simulation_end.timestamp(),
            self.ctx.ephem_end,
        )

    def _activity_ready(self, activity: ScheduledActivity) -> float:
        """When an activity is reserved from: its latest start, or after
        each activity already on the timeline that is under way then, as
        one due while another is under way begins when that one ends."""
        physical_end = min(self.ctx.simulation_end.timestamp(), self.ctx.ephem_end)
        latest_in_run = max(activity.begin, physical_end - activity.duration_seconds)
        ready = min(activity.latest_start, latest_in_run)
        if activity.begin < self.ctx.ustart <= activity.latest_start:
            # Without execution state, start a whole hold at the run's beginning.
            ready = self.ctx.ceil_step(self.ctx.ustart)
        for block in self.timeline:
            if (
                block.is_activity
                and block.ready < ready + activity.duration_seconds
                and block.end > ready
            ):
                ready = max(ready, self.ctx.ceil_step(float(block.end)))
        return ready

    def _place_activity(self, activity: ScheduledActivity) -> None:
        """Reserve an activity as a fixed block in its hold mode.

        It holds the attitude of whatever precedes it: as reserved, the
        block before it or the start attitude, and later the science placed
        before it (see :attr:`_Block.follows`). Unsafe inherited attitudes
        trigger a safe whole-hold search with validated ingress. Infeasible
        mandatory reservations raise explicitly.
        """
        run_begin = self.ctx.simulation_start.timestamp()
        hold_begin = activity.hold_start_for_run(run_begin)
        resumed = hold_begin < run_begin
        if activity.latest_start < self.ctx.ustart and not resumed:
            raise ActivitySchedulingError(
                activity, "its start window closed before the committed plan ends"
            )
        ready = max(self._activity_ready(activity), self.ctx.ceil_step(self.ctx.ustart))
        if ready >= self.ctx.uend:
            # No length inside the horizon: the next plan reserves it.
            self._log(
                activity.begin,
                f"Activity {activity.name} is reserved from {unixtime2date(ready)}, "
                "at or past the end of the horizon; leaving it out",
                activity.obsid,
            )
            return
        # Keep the tail beyond the horizon for the next rolling plan.
        end = self._activity_end(activity, hold_begin if resumed else ready)
        if end <= ready:
            return
        if ready > activity.latest_start and not resumed:
            self._log(
                activity.begin,
                f"Activity {activity.name} is due during another activity and "
                f"begins when it ends, by {unixtime2date(ready)}",
                activity.obsid,
            )
        before = [b for b in self.timeline if b.end <= ready]
        attitude = (
            before[-1].attitude_out
            if before
            else (
                self._origin.attitude_out
                if self._origin is not None
                else self.ctx.initial_attitude(self.ctx.ustart)
            )
        )
        mode = activity.hold_mode
        fixed_attitude = activity.attitude.fixed_pointing
        explicit = activity.attitude.kind != "inherited"
        if fixed_attitude is not None:
            attitude = fixed_attitude
        entry = activity.plan_entry(self.config, attitude)
        entry.activity_requires_stationary = True
        if resumed:
            entry.begin = ready
            entry.fixed_data_gb = 0.0
        entry.activity_hold_begin = hold_begin if resumed else ready
        entry.activity_hold_end = entry.activity_hold_begin + activity.duration_seconds
        # An activity that may slide, or that waits for another, is reserved
        # from its latest start to its latest end, so science before it may
        # run into its window and nothing is placed where it may still be;
        # its entry begins after what precedes it, at its start at the
        # earliest, when the plan is finished.
        late = (activity.slides or ready > activity.latest_start) and not resumed
        entry.end = end
        block = _Block(
            entry=entry,
            attitude_in=attitude,
            attitude_out=attitude,
            ready=ready,
            end=end,
            follows=not explicit,
            activity=activity if late and not explicit else None,
            latest_ready=ready if late else None,
        )
        if explicit:
            earliest = self.ctx.ceil_step(max(activity.begin, self.ctx.ustart))
            trial = (
                self.ctx.floor_step(ready) if activity.slides and not resumed else ready
            )
            failure = None
            while not activity.slides or resumed or trial >= earliest:
                block.ready = trial
                block.end = self._activity_end(
                    activity, hold_begin if resumed else trial
                )
                block.latest_ready = trial
                block.entry.activity_hold_begin = hold_begin if resumed else trial
                block.entry.activity_hold_end = (
                    block.entry.activity_hold_begin + activity.duration_seconds
                )
                block.entry.end = block.end
                try:
                    for pose in self.ctx.activity_attitudes(
                        activity, trial, self._required_hold_end(block)
                    ):
                        block.attitude_in = block.attitude_out = pose
                        block.entry.ra, block.entry.dec, block.entry.roll = pose
                        if self._insert_fixed(block):
                            return
                except ValueError as exc:
                    failure = exc
                if not activity.slides or resumed:
                    break
                trial -= self.ctx.step_size
            if failure is not None:
                raise ActivitySchedulingError(activity, str(failure)) from failure
            placed = False
        else:
            placed = self._insert_fixed(block)
        if not placed and self._park_before_dump(activity):
            # The dump is reserved again, now reached from the safe hold.
            self._place_activity(activity)
            return
        if not placed:
            error = ActivitySchedulingError(
                activity,
                f"no path-validated {mode.name} attitude holds for its full duration "
                "and connects to the surrounding reservations",
            )
            self._log(activity.begin, str(error), activity.obsid)
            raise error

    def _place_pass(self, gspass: Pass) -> None:
        """Reserve a ground pass at its earliest reachable acquisition step.

        Each step inside the pass is tried in turn, on every tracking profile,
        so a pass whose first step is blocked can still be acquired later.
        """
        acquisitions = self._acquisition_steps(gspass)
        if not acquisitions:
            self._log(
                gspass.begin,
                f"Pass at {gspass.station} has no simulation step left to acquire "
                "it on; not reserved",
                gspass.obsid,
            )
            return
        profiles = gspass.available_tracking_profiles()
        for acquire in acquisitions:
            for profile in profiles:
                block = self._pass_block(gspass, profile, acquire)
                if block is not None and self._insert_fixed(block):
                    gspass.select_tracking_profile(profile)
                    return
        self._log(
            gspass.begin,
            f"Pass at {gspass.station} cannot be reached at any acquisition step "
            "on any safe tracking profile; not reserved",
            gspass.obsid,
        )

    def _acquisition_steps(self, gspass: Pass) -> list[float]:
        """Return the steps a contact could be acquired on, earliest first.

        Contact can only start on a step, where the spacecraft must already
        hold the tracking attitude of that moment. A pass beginning between
        steps is therefore acquired late, and the time before that is lost.
        """
        last_sample = float(gspass.utime[-1]) if gspass.utime else float(gspass.end)
        end = min(float(gspass.end), last_sample)
        return [float(step) for step in self.ctx.steps(gspass.begin, end)]

    def _pass_block(
        self, gspass: Pass, profile: TrackingProfile, acquire: float
    ) -> _Block | None:
        """Build the plan entry and timeline block for a ground contact.

        Returns None if the profile cannot be tracked within the motion limits.
        """
        rest = self.ctx.tracking_rest(gspass, profile, acquire)
        if rest is None:
            return None
        rest_time, rest_attitude = rest
        start = gspass.attitude_for_profile_at(profile, acquire)
        if start is None:
            return None
        finish = profile[-1]
        entry = PlanEntry(config=self.config)
        entry.name = f"{gspass.station}_PASS"
        entry.ra, entry.dec, entry.roll = start
        entry.begin = acquire
        entry.end = gspass.end
        entry.obsid = gspass.obsid
        entry.obstype = ObsType.GSP
        entry.ss_min = 0
        duration = max(0, int(round(gspass.end - acquire)))
        entry.ss_max = duration
        entry.exptime = duration
        entry.station = gspass.station
        try:
            station = self.config.ground_stations.get(gspass.station)
            entry.station_lat_deg = float(station.latitude_deg)
            entry.station_lon_deg = float(station.longitude_deg)
            entry.station_alt_m = float(station.elevation_m)
        except KeyError:
            pass
        # A contact only earns the time from acquisition, but it is still the
        # whole predicted pass: its end identifies which one.
        entry.contact_begin = acquire
        entry.contact_end = gspass.end
        entry.track_start_ra, entry.track_start_dec, entry.track_start_roll = start
        entry.track_end_ra, entry.track_end_dec, entry.track_end_roll = finish
        return _Block(
            entry=entry,
            attitude_in=start,
            # Tracking brakes past the last sample, so the contact leaves the
            # spacecraft at rest later, and elsewhere, than the profile ends.
            attitude_out=rest_attitude,
            ready=acquire,
            end=max(float(gspass.end), rest_time),
            gspass=gspass,
        )

    # ── Science snapshots ────────────────────────────────────────────────

    def _continues(self, request: _Request, block: _Block) -> bool:
        """Whether what remains of ``request`` fits in the gap directly
        after ``block``, the snapshot of it just placed. The spacecraft is
        already at the target there, so the remainder costs no turn to
        another target."""
        index = next(
            (k for k, placed in enumerate(self.timeline) if placed is block), None
        )
        if index is None:
            return False
        request.budget_left = self._budget_left_in(
            request, self._category_seconds, self._group_seconds
        )
        succ = self.timeline[index + 1] if index + 1 < len(self.timeline) else None
        fit = self._fit_in_gap(
            request, block, succ, block.end, beyond=self.timeline[index + 2 :]
        )
        return fit is not None

    def _place_snapshot(
        self, request: _Request, not_before: float | None = None
    ) -> _Block | None:
        """Place one snapshot of a request in the earliest slot that fits.

        Its slew starts no earlier than ``not_before``, if given. A snapshot
        goes only where the recorder has room for what it generates, before
        the next contact and after; it is never shortened to fit.
        """
        recorder_full = battery_low = False
        lowest, highest, closed = (
            self._open_gaps(request)
            if self.config.observation_groups.consecutive
            else (0, len(self.timeline), frozenset())
        )
        for index in range(lowest, min(highest, len(self.timeline)) + 1):
            if index in closed:
                continue
            pred = self._pred_at(index)
            succ = self.timeline[index] if index < len(self.timeline) else None

            # A flexible-antenna contact can fall inside this gap. Retry
            # placements within it as well as after it when the recorder fills.
            after = not_before
            beyond = self.timeline[index + 1 :]
            while True:
                candidate = self._fit_in_gap(request, pred, succ, after, beyond=beyond)
                if candidate is None:
                    full = False
                    break
                block, slew, succ_slew = candidate
                wait = self._group_start_wait(request, block)
                if wait is not None:
                    # A group with no window does not begin where it would
                    # close a time-bound request's window: try from later.
                    after = self.ctx.ceil_step(wait)
                    continue
                # Include any change to the next tracking pass's ingress.
                additions = [
                    *self._block_additions(block),
                    *self._following_data_changes(
                        block, self.timeline[index:], succ_slew
                    ),
                ]
                if self._ledger.fits_all(self._volumes, additions):
                    full = False
                    break
                recorder_full = full = True
                next_contact = self._ledger.next_contact(
                    float(block.entry.collection_begin or block.ready)
                )
                if next_contact is None:
                    break
                if self.ctx.coverage is not None:
                    minimum = (
                        request.remaining
                        if request.whole
                        else float(snapshot_min_seconds(request.target))
                    )
                    collection_begin = float(
                        block.entry.collection_begin or block.ready
                    )
                    snapshot = min(float(request.target.ss_max), request.remaining)
                    capacity_end = self._ledger.science_retry_end(
                        self._ledger.add_all(
                            self._volumes,
                            self._following_data_changes(
                                block, self.timeline[index:], succ_slew
                            ),
                        ),
                        block.entry,
                        minimum,
                        self.ctx.floor_step(collection_begin),
                        succ.ready if succ is not None else self.ctx.uend,
                        maximum_seconds=snapshot,
                    )
                    if capacity_end is None:
                        break
                    # Even the longest snapshot cannot end before capacity_end.
                    # Allow both partial telemetry steps around its collection.
                    # Jump only over starts this necessary bound rules out;
                    # feasibility can turn false again within a variable link.
                    collection_after = capacity_end - snapshot - 2 * self.ctx.step_size
                    after = self.ctx.ceil_step(
                        float(block.entry.begin)
                        + max(self.ctx.step_size, collection_after - collection_begin)
                    )
                    # Slew duration changes with roll. Retain earlier steps
                    # that could already reach the collection bound.
                    while (
                        after - self.ctx.step_size > float(block.entry.begin)
                        and self._collection_begin_at(
                            request.target, pred, after - self.ctx.step_size
                        )
                        >= collection_after
                    ):
                        after -= self.ctx.step_size
                    continue
                after = next_contact
                if succ is not None and after >= succ.ready:
                    break
            if full:
                # Nothing before the gap's last contact fits: try later gaps.
                continue
            if candidate is not None:
                charged = self._fit_within_battery(
                    request, pred, succ, after, candidate, self.timeline, index
                )
                if charged is None:
                    # A later gap is after more sunlit idle time, which charges.
                    battery_low = True
                    continue
                block, slew, succ_slew = charged
                additions = [
                    *self._block_additions(block),
                    *self._following_data_changes(
                        block, self.timeline[index:], succ_slew
                    ),
                ]
                if not self._ledger.fits_all(self._volumes, additions):
                    recorder_full = True
                    continue
                # _commit adds the contact's change itself.
                self._commit(index, block, slew, succ, succ_slew)
                self._volumes = self._ledger.add_all(
                    self._volumes, self._block_additions(block)
                )
            elif self._can_delay(index):
                # The snapshot fitted, but only the one after it was then
                # unreachable: try again with that one, and any packed behind
                # it, moved later.
                delayed = self._fit_delaying_successors(request, index, after)
                if delayed is None:
                    continue
                block = delayed
            else:
                continue

            self._movable[id(block)] = request
            self._log(
                block.entry.begin,
                f"Placed {request.target.obsid} at "
                f"{unixtime2date(float(block.entry.collection_begin or 0))} "
                f"for {block.entry.exposure}s: {request.merit.describe()}",
                request.target.obsid,
            )
            return block
        if recorder_full:
            snapshot = min(float(request.target.ss_max), request.remaining)
            self._log(
                self.ctx.ustart,
                f"No room on the recorder for {request.target.obsid}: a snapshot "
                f"generates {self._ledger.science_volume(request.target, snapshot):.2f} Gb",
                request.target.obsid,
            )
        if battery_low:
            self._log(
                self.ctx.ustart,
                f"Not enough charge for {request.target.obsid}: a snapshot would "
                f"take the battery below {self.config.battery.planning_level:.0%}",
                request.target.obsid,
            )
        return None

    def _fit_within_battery(
        self,
        request: _Request,
        pred: _Block | None,
        succ: _Block | None,
        not_before: float | None,
        candidate: tuple[_Block, Slew, Slew | None],
        timeline: Sequence[_Block],
        index: int,
    ) -> tuple[_Block, Slew, Slew | None] | None:
        """Keep a fitted snapshot where the battery stays above its level.

        The snapshot is checked in the timeline it would join at ``index``,
        with the activity after it re-slewed from it. If it would take the
        battery below the level there, it is tried again later in the same
        gap, after the charging time its idle sunlit start then leaves, as
        long as that could cover the shortfall. Returns the fit, or None.
        """
        if not self._battery.active:
            return candidate
        until = succ.ready if succ is not None else self.ctx.uend
        target = request.target
        snapshot = min(float(target.ss_max), request.remaining)
        if request.budget_left is not None:
            snapshot = min(snapshot, request.budget_left)
        # The latest a slew can start and still fit the whole snapshot before
        # ``until``, with the longest slew; a later gap holds it otherwise.
        latest = self.ctx.floor_step(
            until
            - snapshot
            - self.ctx.timing_for(int(target.obsid)).total_seconds
            - self._battery.slew_allowance
        )
        for _ in range(_BATTERY_RETRIES + 1):
            block, _, succ_slew = candidate
            trial = self._charged_energy(
                self._trial_timeline(timeline, index, block, succ, succ_slew)
            )
            if self._within_level(trial):
                return candidate
            addition = self._block_addition(block)
            segment = self._battery.segment(addition.begin)
            limit = self._battery.limit
            assert limit is not None
            excess = max(self._battery.peaks(trial)[segment:]) - limit
            later = self._battery.time_to_fit(
                self._charged_energy(timeline), addition, until, excess
            )
            if later is None:
                return None
            later = min(later, latest)
            if later <= addition.begin:
                return None
            retry = self._fit_in_gap(
                request, pred, succ, later, beyond=timeline[index + 1 :]
            )
            if retry is None:
                return None
            candidate = retry
        return None

    def _trial_timeline(
        self,
        timeline: Sequence[_Block],
        index: int,
        block: _Block,
        succ: _Block | None,
        succ_slew: Slew | None,
    ) -> list[_Block]:
        """The timeline with ``block`` at ``index`` and its successor re-slewed,
        with the chain a following successor leads, on copies, so nothing is
        committed."""
        trial = [*timeline[:index], block]
        if succ is not None:
            trial.extend(self._reconnected(block, timeline[index:], succ_slew))
        return trial

    def _within_level(self, energy: Sequence[Additions]) -> bool:
        """Whether a timeline's energy keeps the battery above its level throughout."""
        limit = self._battery.limit
        if limit is None:
            return True
        return all(peak <= limit + 1e-9 for peak in self._battery.peaks(energy))

    def _can_delay(self, index: int) -> bool:
        """Whether the last gap search failed only because of what follows
        timeline position ``index``, and the first science there may move:
        the block at ``index``, or, where that is an activity that holds the
        attitude of whatever precedes it, the block after the activities it
        leads, which a new attitude can leave unreachable."""
        if not self._successor_blocked:
            return False
        first = index + len(self._followers_at(index))
        return first < len(self.timeline) and self._may_move(self.timeline[first])

    def _followers_at(self, index: int) -> list[_Block]:
        """The blocks from timeline position ``index`` that follow: activities
        holding the attitude of whatever is placed before them."""
        led = self._chain_led(self.timeline[index:])
        return [block for block in led if block.follows]

    def _may_move(self, block: _Block) -> bool:
        """Whether a block may be placed again later to make room before it.

        Only science snapshots this scheduler placed may move. A cadence
        target's visit may move as far as its next visit's spacing allows
        (see :meth:`_fit_delaying_run`); a visit in a window of its own may
        move only if it is the target's latest. Locked entries and passes
        never move.
        """
        request = self._movable.get(id(block))
        if request is None:
            return False
        if request.group is not None and request.group.consecutive:
            # Its place among its group's blocks is fixed.
            return False
        if not request.timed:
            return True
        end = block.entry.collection_end
        return end is not None and self._last_visit.get(
            int(request.target.obsid)
        ) == float(end)

    def _fit_delaying_successors(
        self, request: _Request, index: int, not_before: float | None
    ) -> _Block | None:
        """Fit a snapshot before timeline block ``index`` by moving that block later.

        This handles a gap the snapshot fits, but only if the science snapshot
        after it could start later. Typically that snapshot starts the moment
        its target rises, and the spacecraft could only be there on time by
        staying on the target while it was hidden: anything else placed in
        that time would get there late. Without this, the whole time the
        target was hidden is lost.

        The later snapshot is moved by as little as it can be. When it is
        packed against the snapshots after it, those move too: first the one
        snapshot is tried, then it and the next, and so on, up to
        ``_MAX_DELAYED`` snapshots or the first that may not move. Where the
        block at ``index`` is an activity that holds the attitude of whatever
        precedes it, the new snapshot goes before the activity, which then
        holds the snapshot's attitude, and the run moved is the science
        after the activities it leads, which slews from that attitude.
        Returns the new snapshot's block, or None with the timeline unchanged.
        """
        lead = len(self._followers_at(index))
        for count in range(1, _MAX_DELAYED + 1):
            run = self.timeline[index + lead : index + lead + count]
            if len(run) < count or not self._may_move(run[-1]):
                return None
            block = self._fit_delaying_run(request, index, count, not_before)
            if block is not None:
                return block
        return None

    def _fit_delaying_run(
        self, request: _Request, index: int, count: int, not_before: float | None
    ) -> _Block | None:
        """Fit a snapshot at timeline position ``index``, moving the ``count``
        snapshots there later.

        Moving a snapshot may cut it short, where its target's visibility ends
        sooner after the move. That is accepted only if the trade is worth it:
        the new snapshot's value-weighted seconds exceed those lost. Returns the new
        snapshot's block, or None with the timeline unchanged.
        """
        pred = self._pred_at(index)
        followers = self._followers_at(index)
        start = index + len(followers)
        run = self.timeline[start : start + count]
        end = start + count
        after = self.timeline[end] if end < len(self.timeline) else None
        # Everything placed here must be done before the block after the run.
        until = after.ready if after is not None else None

        # 1. Fit the new snapshot as if the run were not there. The run follows
        #    it, so it need not reach the block after the run itself. Where
        #    activities follow it, it ends before the first, and they must
        #    hold its attitude; the run then slews from that attitude.
        new_fit = self._fit_in_gap(
            request,
            pred,
            None,
            not_before,
            self._reserved_ready(followers[0]) if followers else until,
        )
        if new_fit is None:
            return None
        new_block, new_slew, _ = new_fit
        gained = _collection_seconds(new_block)
        led: list[_Block] = []
        if followers:
            chain = self._connect_chain(new_block, followers)
            if chain is None:
                return None
            led = self._reconnected(new_block, followers, chain[0][1])

        # 2. Fit each snapshot of the run again, in order, after the new one,
        #    for up to the collection time it had. Only the last must reach the
        #    block after the run. Nothing changes until all fit.
        moves: list[_Move] = []
        after_slew = None
        previous = led[-1] if led else new_block
        for position, old_block in enumerate(run):
            old_request = self._movable[id(old_block)]
            seconds = _collection_seconds(old_block)
            same_length = old_request.model_copy(
                update={
                    "remaining": seconds,
                    "visit": old_block.entry.visit,
                    "budget_left": None,
                }
            )
            last = position == len(run) - 1
            moved_until = None if last else until
            if old_request.cadence is not None:
                # A cadence visit moves no further than its next visit's spacing allows.
                following = next(
                    (
                        b
                        for b in self.timeline[end:]
                        if b.entry.obsid == old_block.entry.obsid
                    ),
                    None,
                )
                if following is not None:
                    latest_end = float(following.entry.begin) - old_request.cadence
                    moved_until = (
                        latest_end
                        if moved_until is None
                        else min(moved_until, latest_end)
                    )
            self._refitting = old_block
            try:
                moved_fit = self._fit_in_gap(
                    same_length,
                    previous,
                    after if last else None,
                    # A cadence visit starts no earlier than it did, which
                    # kept it a cadence after the target's previous visit.
                    not_before=float(old_block.entry.begin)
                    if old_request.cadence is not None
                    else None,
                    until=moved_until,
                    beyond=self.timeline[end + 1 :] if last else (),
                )
            finally:
                self._refitting = None
            if moved_fit is None:
                return None
            moved_block, moved_slew, after_slew = moved_fit
            lost = max(0.0, seconds - _collection_seconds(moved_block))
            moves.append(_Move(old_block, old_request, moved_block, moved_slew, lost))
            previous = moved_block

        # 3. Check the trade, if moving cut anything short, and that the
        #    recorder has room for what the new snapshot adds, less what the
        #    moves cut. The run and the new snapshot are all before the same
        #    contact, so they share a segment.
        if not self._worth_cutting(request, gained, moves):
            return None
        additions = [
            *self._block_additions(new_block),
        ]
        for move in moves:
            additions.extend(
                (s, combine_amounts(0.0, v, -1.0))
                for s, v in self._block_additions(move.old_block)
            )
            additions.extend(self._block_additions(move.new_block))
        trial = [
            *self.timeline[:index],
            new_block,
            *led,
            *(m.new_block for m in moves),
        ]
        if after is not None:
            trial.extend(self._reconnected(previous, self.timeline[end:], after_slew))
        additions.extend(self._fixed_data_changes(self.timeline, trial))
        if not self._ledger.fits_all(self._volumes, additions):
            return None
        if not self._within_level(self._charged_energy(trial)):
            return None
        self._volumes = self._ledger.add_all(self._volumes, additions)

        # 4. Record the new slews and put the blocks in place.
        self._apply_slew(new_block, new_slew)
        for move in moves:
            self._apply_slew(move.new_block, move.slew)
        if after is not None and after_slew is not None:
            self._apply_slew(after, after_slew)
        if after is not None and after.activity is not None:
            # An activity that may begin late follows the run where the run
            # now ends. The trial above settled a copy of it; the block
            # itself is settled here, or it would begin before the moved
            # run has ended.
            self._settle_block(after, previous.end)

        self.timeline[index:end] = [new_block, *led, *(m.new_block for m in moves)]
        if after is not None and after.follows:
            self._reconnect_following(index + 1 + len(led) + len(moves))
        self._energy = self._charged_energy(self.timeline)

        for move in moves:
            # A moved snapshot is a new block, so it takes the old one's place
            # among the blocks that may move again.
            del self._movable[id(move.old_block)]
            self._movable[id(move.new_block)] = move.request
            # It keeps the value it was selected at.
            move.new_block.entry.merit = move.old_block.entry.merit
            moved_end = move.new_block.entry.collection_end
            old_end = move.old_block.entry.collection_end
            obsid = int(move.request.target.obsid)
            if (
                move.request.cadence is not None
                and moved_end is not None
                and old_end is not None
                and self._last_visit.get(obsid) == float(old_end)
            ):
                # The latest visit moved: space the next visit from its new end.
                self._last_visit[obsid] = float(moved_end)
            if move.request.cadence is not None:
                visits = self._planned_visits[obsid]
                visits[:] = [
                    move.new_block if block is move.old_block else block
                    for block in visits
                ]
            # Exposure cut short is left for the request to plan elsewhere,
            # and no longer counts towards its program's share.
            move.request.remaining += move.lost
            program = move.request.category.program_name
            self._program_seconds[program] -= move.lost
            self._category_seconds[move.request.category.name] -= move.lost
            if move.request.group is not None:
                self._group_seconds[move.request.group.name] -= move.lost
            if move.lost:
                self._cut_short.append(move.request)
            moved = move.new_block.entry
            self._log(
                float(moved.begin),
                f"Moved {move.request.target.obsid} to "
                f"{unixtime2date(float(moved.collection_begin or 0))}"
                + (f", {move.lost:.0f}s shorter," if move.lost else "")
                + f" to fit {request.target.obsid} before it",
                move.request.target.obsid,
            )
        return new_block

    @staticmethod
    def _worth_cutting(
        request: _Request, gained: float, moves: Sequence["_Move"]
    ) -> bool:
        """Whether a new snapshot is worth the science its moves cut short."""
        cut = [move for move in moves if move.lost > TIME_TOLERANCE_S]
        if not cut:
            return True
        lost_value = sum(move.lost * move.request.steady_value for move in cut)
        return gained * request.steady_value > lost_value

    def _successor_slew(
        self, fitted: _Block, succ: _Block, beyond: Sequence[_Block]
    ) -> Slew | None:
        """The slew from a fitted snapshot into its successor, found with
        the chain the successor leads if it follows; None if unreachable. A
        successor that may begin late is taken where it would settle after
        the snapshot, so the block after it must be reachable from there."""
        if succ.activity is not None:
            settled = succ.model_copy(update={"entry": succ.entry.model_copy()})
            self._settle_block(settled, fitted.end)
            succ = settled
        chain = self._connect_chain(fitted, [succ, *beyond])
        return chain[0][1] if chain is not None else None

    @staticmethod
    def _reserved_ready(block: _Block) -> float:
        """When a block was reserved to begin: the latest a block that may
        begin late does, else when it does."""
        return block.latest_ready if block.latest_ready is not None else block.ready

    def _fit_in_gap(
        self,
        request: _Request,
        pred: _Block | None,
        succ: _Block | None,
        not_before: float | None = None,
        until: float | None = None,
        beyond: Sequence[_Block] = (),
    ) -> tuple[_Block, Slew, Slew | None] | None:
        """Find the earliest snapshot of ``request`` between ``pred`` and ``succ``.

        The slew starts no earlier than ``not_before``, if given. Without a
        ``succ``, the snapshot ends by ``until``, if given, rather than the end
        of the horizon. ``beyond`` holds the blocks after ``succ``: a
        successor that follows takes the snapshot's attitude, so the block
        after it must be reachable from there too.
        """
        self._successor_blocked = False
        target = request.pointing
        timing = self.ctx.timing_for(int(target.obsid))
        ss_min = request.remaining if request.whole else request.minimum_snapshot
        budget_left = request.budget_left
        if budget_left is not None and budget_left < request.budget_takes:
            return None
        earliest = self._earliest_start(pred)
        horizon_end = self.ctx.uend if until is None else min(until, self.ctx.uend)
        gap_end = self._reserved_ready(succ) if succ is not None else horizon_end
        start = earliest
        if not_before is not None:
            start = max(start, self.ctx.ceil_step(not_before))
        if self._resume_from is not None:
            # Before the resume point the pass before is kept.
            start = max(start, self.ctx.ceil_step(self._resume_from))
        if gap_end - start < ss_min:
            return None
        idle_limit = self._idle_limit(pred, earliest, gap_end)
        snapshot = min(float(target.ss_max), request.remaining)
        if budget_left is not None:
            snapshot = min(snapshot, budget_left)
        # Starts at which the snapshot fitted but its successor was unreachable.
        unreachable = 0
        search_end = min(idle_limit, gap_end)

        # A visit arrives at its first step, which may point elsewhere than
        # the target and ask for its own roll.
        arrival_pointing = (
            target.step_pointing(0) if target.sequence is not None else target
        )
        while start <= search_end:
            instrument_roll, roll_allowed = self.ctx.select_instrument_roll(
                arrival_pointing, start
            )
            if not roll_allowed:
                # The roll the target asks for is beyond the ACS limit from
                # the power-optimal roll now; it may be within it later.
                start += self.ctx.step_size
                continue
            attitude = arrival_pointing.target_body_attitude(instrument_roll, at=start)
            slew = self.ctx.slew(
                self._start_attitude(pred, start),
                attitude,
                start,
                obsid=target.obsid,
            )
            if arrival_pointing.track:
                # A moving target is pointed at where it is when the slew
                # ends, as dispatch points it: the slew is timed to its
                # position at the start, then once more to the position
                # that gives, and the entry takes that position.
                for _ in range(2):
                    attitude = arrival_pointing.target_body_attitude(
                        instrument_roll, at=float(slew.slewend)
                    )
                    slew = self.ctx.slew(
                        self._start_attitude(pred, start),
                        attitude,
                        start,
                        obsid=target.obsid,
                    )

            # The target must be visible when ACS needs it to be. If it is
            # not, start again when it next becomes visible, less the slew
            # time if the slew may start before then.
            needed = self._visibility_needed_at(slew)
            window = next((w for w in request.windows if w[0] <= needed < w[1]), None)
            if window is None:
                upcoming = [w[0] for w in request.windows if w[0] > needed]
                if not upcoming:
                    return None
                lead = needed - float(slew.slewstart)
                start = max(
                    start + self.ctx.step_size,
                    self.ctx.ceil_step(min(upcoming) - lead),
                )
                continue

            collection_begin = float(slew.slewend) + timing.setup_seconds
            earliest_start = request.earliest_start
            if (
                earliest_start is not None
                and 0.0 < earliest_start - collection_begin <= self.ctx.step_size
            ):
                # Collection may wait out part of a step after the ingress.
                collection_begin = earliest_start
            if earliest_start is not None and collection_begin < earliest_start:
                # Jump near the opening, checking earlier steps as slew time varies.
                jump = max(
                    start + self.ctx.step_size,
                    self.ctx.ceil_step(start + earliest_start - collection_begin),
                )
                jump = min(jump, self.ctx.floor_step(search_end) + self.ctx.step_size)
                while (
                    jump - self.ctx.step_size > start
                    and self._collection_begin_at(
                        target, pred, jump - self.ctx.step_size
                    )
                    >= earliest_start - self.ctx.step_size
                ):
                    jump -= self.ctx.step_size
                start = jump
                continue
            deadline = request.deadline
            # A lower bound on any later departure's slew.
            minimum_slew = (
                self._shortest_slew_seconds(self._start_attitude(pred, start), attitude)
                if not arrival_pointing.moves and arrival_pointing.roll_deg is not None
                else 0.0
            )
            next_collection_bound = (
                start + self.ctx.step_size + minimum_slew + timing.setup_seconds
            )
            if deadline is not None and collection_begin > deadline:
                if next_collection_bound > deadline + TIME_TOLERANCE_S:
                    return None
                start += self.ctx.step_size
                continue
            placement_end = min(gap_end, horizon_end)
            if collection_begin > placement_end:
                # Nothing can collect or return after this reservation.
                if next_collection_bound > placement_end + TIME_TOLERANCE_S:
                    return None
                start += self.ctx.step_size
                continue

            visit: _Visit | None = None
            departure = attitude
            if target.sequence is not None:
                visit = self._visit(
                    request, slew, attitude, instrument_roll, collection_begin
                )
                if visit is None:
                    # A step cannot be observed from this start; try later.
                    start += self.ctx.step_size
                    continue
                departure = visit.attitude_out

            latest_end = min(window[1], horizon_end)
            succ_slewtime = 0.0
            if succ is not None:
                if not succ.follows:
                    # A following successor is reached by no slew.
                    succ_slewtime = self.ctx.slew(
                        departure, succ.attitude_in, collection_begin
                    ).slewtime
                # The successor's slew must start on a step after this ends.
                latest_end = min(
                    latest_end,
                    self.ctx.floor_step(self._reserved_ready(succ) - succ_slewtime),
                )
            if visit is not None:
                # A visit runs whole or not at all.
                if visit.end > latest_end:
                    assert target.sequence is not None
                    minimum_visit = sum(
                        step.duration_seconds for step in target.sequence.steps
                    ) + sum(
                        timing.setup_seconds
                        for step in target.sequence.steps[1:]
                        if step.setup
                    )
                    if (
                        next_collection_bound
                        + minimum_visit
                        + timing.post_collection_seconds
                        > min(gap_end, horizon_end) + TIME_TOLERANCE_S
                    ):
                        return None
                    start += self.ctx.step_size
                    continue
                block = _Block(
                    entry=visit.entry,
                    attitude_in=attitude,
                    attitude_out=visit.attitude_out,
                    ready=collection_begin - timing.setup_seconds,
                    end=visit.end,
                    steps=visit.steps,
                    step_slews=visit.slews,
                )
                if (
                    budget_left is not None
                    and _collection_seconds(block) > budget_left + 1e-6
                ):
                    # A visit is taken whole: not within the budget.
                    return None
                fitted = self._check_snapshot(block, slew, ss_min)
                if fitted is not None:
                    succ_slew = None
                    if succ is not None:
                        succ_slew = self._successor_slew(fitted, succ, beyond)
                    if succ is None or succ_slew is not None:
                        return fitted, slew, succ_slew
                    unreachable += 1
                    self._successor_blocked = True
                    if (
                        self.successor_retries is not None
                        and unreachable > self.successor_retries
                    ):
                        return None
                start += self.ctx.step_size
                continue
            collection_end = min(
                collection_begin + snapshot,
                latest_end - timing.post_collection_seconds,
            )

            # A cadence visit before a locked visit of its target must end a
            # cadence before that visit starts, so try a shorter snapshot that
            # does. If even the shortest is too long, try again a cadence after
            # the locked visit.
            locked = self._next_locked_visit(request, start)
            if locked is not None:
                assert request.cadence is not None
                locked_start, locked_end = locked
                cadence_end = locked_start - request.cadence
                if not _long_enough(cadence_end - collection_begin, ss_min):
                    start = max(
                        start + self.ctx.step_size,
                        self.ctx.ceil_step(locked_end + request.cadence),
                    )
                    continue
                collection_end = min(collection_end, cadence_end)

            if not _long_enough(collection_end - collection_begin, ss_min):
                # Use the successor's actual reservation.
                room = (
                    min(window[1], gap_end, horizon_end)
                    - timing.post_collection_seconds
                    - timing.setup_seconds
                    - (start + self.ctx.step_size)
                )
                if room < ss_min + minimum_slew - TIME_TOLERANCE_S:
                    if min(gap_end, horizon_end) <= window[1]:
                        return None
                    upcoming = [w[0] for w in request.windows if w[0] > window[1]]
                    if not upcoming:
                        return None
                    lead = needed - float(slew.slewstart)
                    start = max(
                        start + self.ctx.step_size,
                        self.ctx.ceil_step(min(upcoming) - lead),
                    )
                    continue
                start += self.ctx.step_size
                continue

            entry = self._science_entry(
                request,
                instrument_roll,
                attitude,
                slew,
                collection_begin,
                collection_end,
            )
            rest, final_attitude = science_rest(
                entry, self.config.spacecraft_bus.attitude_control
            )
            block = _Block(
                entry=entry,
                attitude_in=attitude,
                attitude_out=final_attitude,
                ready=collection_begin - timing.setup_seconds,
                end=rest,
            )
            fitted = self._check_snapshot(block, slew, ss_min)
            if fitted is not None:
                succ_slew = None
                if succ is not None:
                    succ_slew = self._successor_slew(fitted, succ, beyond)
                if succ is None or succ_slew is not None:
                    return fitted, slew, succ_slew
                unreachable += 1
                self._successor_blocked = True
                if (
                    self.successor_retries is not None
                    and unreachable > self.successor_retries
                ):
                    return None
            start += self.ctx.step_size
        return None

    def _collection_begin_at(
        self, target: Pointing, pred: _Block | None, start: float
    ) -> float:
        """Return when collection of ``target`` begins if the slew to it after
        ``pred`` starts at ``start``."""
        attitude = target.target_body_attitude(
            self.ctx.instrument_roll(target, start), at=start
        )
        slew = self.ctx.slew(
            self._start_attitude(pred, start), attitude, start, obsid=target.obsid
        )
        return float(slew.slewend) + self.ctx.setup_for(int(target.obsid))

    def _shortest_slew_seconds(self, start: Attitude, end: Attitude) -> float:
        """A conservative lower bound on the slew time between fixed poses."""
        acs = self.config.spacecraft_bus.attitude_control
        distance, _ = quaternion_attitude_delta(*start, *end)
        rate = (
            max(acs.max_slew_rate_body)
            if acs.max_slew_rate_body is not None
            else acs.max_slew_rate
        )
        if distance <= 0 or rate <= 0:
            return 0.0
        settle = float(acs.settle_time)
        return float(scheduled_slew_time(distance / rate + settle))

    def _visibility_needed_at(self, slew: Slew) -> float:
        """When a science target must be visible for ACS to fly ``slew`` to it.

        ACS starts the slew only once the target is visible, unless it may
        slew before then (``slew_before_visible``), when the target need only
        be visible on arrival.
        """
        if self.config.spacecraft_bus.attitude_control.slew_before_visible:
            return float(slew.slewend)
        return float(slew.slewstart)

    def _check_snapshot(
        self, block: _Block, slew: Slew, ss_min: float
    ) -> _Block | None:
        """Check a snapshot's slew and observation, shortening it to fit if needed."""
        entry = block.entry
        if self.ctx.first_slew_violation(slew, ACSMode.SLEWING) is not None:
            return None
        self._entry_visibility(entry)
        needed = self._visibility_needed_at(slew)
        if not entry.visible(needed, needed):
            return None
        if block.steps:
            # Each step's hold was checked when the visit was built.
            return block
        violation = self.ctx.first_science_violation(
            entry, block.attitude_in, slew.slewend, self.ctx.ceil_step(float(entry.end))
        )
        if violation is None:
            return self._science_departure(block, slew)
        # End the observation at the step the attitude stops being allowed.
        assert entry.collection_begin is not None
        collection_end = violation - self.ctx.post_collection_for(int(entry.obsid))
        if not _long_enough(collection_end - entry.collection_begin, ss_min):
            return None
        entry.collection_end = collection_end
        entry.end = violation
        block.end = violation
        return self._science_departure(block, slew)

    def _science_departure(self, block: _Block, slew: Slew) -> _Block | None:
        """Finish a science block at the tracked departure state, after braking."""
        rest = self.ctx.science_rest(block.entry, slew)
        if rest is None:
            return None
        block.end, block.attitude_out = rest
        return block

    def _visit(
        self,
        request: _Request,
        slew: Slew,
        attitude: Attitude,
        instrument_roll: float,
        collection_begin: float,
    ) -> "_Visit | None":
        """Build a visit of a sequence target whose first step's collection
        begins at ``collection_begin``, after ``slew``.

        Each later step follows the one before: a slew where it points
        elsewhere, the setup budget where the step asks, then its duration;
        cleanup and handoff after the last. Each step must be visible and
        allowed throughout, and each slew between steps allowed, else None.
        A visit that runs past the end of the horizon is None too, checked
        before anything is sampled past it: the horizon can end with the
        ephemeris, which has nothing beyond.
        """
        target = request.pointing
        assert target.sequence is not None
        sequence = target.sequence
        # The visit's own budgets, as dispatch reserves them: a step that
        # asks for setup pays the target's, and the last step its cleanup.
        timing = self.ctx.timing_for(int(target.obsid))
        steps: list[PlanEntry] = []
        slews: list[Slew | None] = []
        cursor = collection_begin
        previous = attitude
        previous_roll = instrument_roll
        limit = self.config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg
        first_pointing = target.step_pointing(0)
        previous_optimum = self.ctx.optimum_roll(first_pointing, float(slew.slewstart))
        step_slew: Slew | None = slew
        for index, step in enumerate(sequence.steps):
            pointing = target.step_pointing(index)
            if index > 0:
                # A step at the pointing of the one before keeps the
                # power-optimal roll found there, so its own roll offset is
                # a roll-only slew and no offset leaves it where it is,
                # though ACS still settles as for any commanded slew; one
                # elsewhere slews to its own attitude.
                same_pointing = sequence.pointing_of(
                    index, target.ra, target.dec
                ) == sequence.pointing_of(index - 1, target.ra, target.dec)
                if not same_pointing:
                    previous_optimum = self.ctx.optimum_roll(pointing, cursor)
                requested = pointing.requested_roll(previous_optimum, limit)
                if requested is None:
                    # The step's roll is beyond the ACS limit now.
                    return None
                step_roll = float(requested)
                step_attitude = (
                    previous
                    if same_pointing
                    and abs(step_roll - previous_roll) < ROLL_TOLERANCE_DEG
                    else pointing.target_body_attitude(step_roll, at=cursor)
                )
                # Commands execute on simulation steps: the slew starts on the
                # first step after the collection before it ends.
                slew_begin = self.ctx.ceil_step(cursor)
                step_slew = self.ctx.slew(
                    previous, step_attitude, slew_begin, obsid=target.obsid
                )
                if pointing.moves:
                    for _ in range(2):
                        step_attitude = pointing.target_body_attitude(
                            step_roll, at=float(step_slew.slewend)
                        )
                        step_slew = self.ctx.slew(
                            previous, step_attitude, slew_begin, obsid=target.obsid
                        )
                if float(step_slew.slewend) > self.ctx.uend:
                    return None
                if self.ctx.first_slew_violation(step_slew, ACSMode.SLEWING):
                    return None
                cursor = float(step_slew.slewend)
                if step.setup:
                    cursor += timing.setup_seconds
                begin, slewtime = slew_begin, float(step_slew.slewtime)
            else:
                step_attitude = attitude
                step_roll = instrument_roll
                begin, slewtime = float(slew.slewstart), float(slew.slewtime)
            step_begin = cursor
            step_end = cursor + step.duration_seconds
            last = index == len(sequence.steps) - 1
            end = step_end + (timing.post_collection_seconds if last else 0.0)
            if end > self.ctx.uend or not pointing.visible(step_begin, step_end):
                return None
            if (
                self.ctx.first_science_violation(
                    pointing, step_attitude, step_begin, self.ctx.ceil_step(end)
                )
                is not None
            ):
                return None
            assert step_slew is not None
            ra, dec = pointing.position_at(float(step_slew.slewend))
            entry = PlanEntry(
                config=self.config,
                name=pointing.name,
                instrument_name=pointing.instrument_name,
                instrument_modes=dict(pointing.instrument_modes),
                science_data=pointing.science_data,
                science_constraint=pointing.science_constraint,
                extra_constraint=pointing.extra_constraint,
                constraint_overrides=pointing.constraint_overrides,
                own_timing=target.own_timing,
                track=list(pointing.track),
                ra=ra,
                dec=dec,
                roll=step_roll,
                spacecraft_attitude=(
                    step_attitude if pointing.uses_mounted_attitude() else None
                ),
                begin=begin,
                slewtime=int(slewtime),
                slewdist=float(step_slew.slewdist) if step_slew is not None else 0.0,
                great_circle_deg=(
                    float(step_slew.great_circle_deg) if step_slew is not None else 0.0
                ),
                end=end,
                collection_begin=step_begin,
                collection_end=step_end,
                obsid=target.obsid,
                obstype=target.obstype,
                merit=request.merit.value,
                ss_min=0,
                ss_max=step.duration_seconds,
                step=step.name,
                calibration=not step.science,
                visit=request.visit if request.timed else None,
            )
            entry.exptime = step.duration_seconds
            steps.append(entry)
            slews.append(step_slew)
            rest = self.ctx.science_rest(entry, step_slew)
            if rest is None:
                return None
            rest_time, previous = rest
            previous_roll = step_roll
            cursor = max(step_end, rest_time)
        first = steps[0]
        visit_entry = PlanEntry(
            config=self.config,
            name=target.name,
            instrument_name=first.instrument_name,
            instrument_modes=dict(target.instrument_modes),
            science_data=target.science_data,
            science_constraint=first.science_constraint,
            extra_constraint=first.extra_constraint,
            constraint_overrides=first.constraint_overrides,
            own_timing=target.own_timing,
            track=list(first.track),
            ra=first.ra,
            dec=first.dec,
            roll=first.roll,
            spacecraft_attitude=first.spacecraft_attitude,
            begin=float(slew.slewstart),
            slewtime=int(slew.slewtime),
            slewdist=float(slew.slewdist),
            great_circle_deg=float(slew.great_circle_deg),
            end=steps[-1].end,
            collection_begin=collection_begin,
            collection_end=steps[-1].collection_end,
            obsid=target.obsid,
            obstype=target.obstype,
            merit=request.merit.value,
            ss_min=request.minimum_snapshot,
            ss_max=target.ss_max,
            visit=request.visit if request.timed else None,
        )
        visit_entry.exptime = sequence.science_seconds
        return _Visit(visit_entry, steps, slews, previous, cursor)

    def _science_entry(
        self,
        request: _Request,
        instrument_roll: float,
        attitude: Attitude,
        slew: Slew,
        collection_begin: float,
        collection_end: float,
    ) -> PlanEntry:
        """Build the plan entry for one science snapshot."""
        target = request.pointing
        mounted = target.uses_mounted_attitude()
        end = collection_end + self.ctx.post_collection_for(int(target.obsid))
        # A moving target's entry points where the target is when the slew
        # ends, where the executor takes up its track.
        ra, dec = target.position_at(float(slew.slewend))
        entry = PlanEntry(
            config=self.config,
            name=target.name,
            instrument_name=target.science_instrument_name(),
            instrument_modes=dict(target.instrument_modes),
            own_timing=target.own_timing,
            track=list(target.track),
            science_data=target.science_data,
            science_constraint=target.science_constraint,
            extra_constraint=target.extra_constraint,
            constraint_overrides=target.constraint_overrides,
            ra=ra,
            dec=dec,
            roll=instrument_roll,
            spacecraft_attitude=attitude if mounted else None,
            begin=float(slew.slewstart),
            slewtime=int(slew.slewtime),
            slewdist=float(slew.slewdist),
            great_circle_deg=float(slew.great_circle_deg),
            end=end,
            collection_begin=collection_begin,
            collection_end=collection_end,
            obsid=target.obsid,
            obstype=target.obstype,
            merit=request.merit.value,
            ss_min=request.minimum_snapshot,
            ss_max=target.ss_max,
            visit=request.visit if request.timed else None,
        )
        entry.exptime = collection_end - collection_begin
        return entry

    # ── Charging ─────────────────────────────────────────────────────────

    def _plan_charging(self, timeline: list[_Block]) -> list[_Block]:
        """Put the charges a finished plan relies on into it.

        Every placement was checked with forecast-driven charges
        (see :meth:`_charged_timeline`); this commits them: each charge
        goes into the plan, and the activity after it is re-slewed from the
        charging attitude.
        """
        if not self._battery.active:
            return timeline
        charged = self._charged_timeline(timeline)
        for block in charged:
            if block.is_charge:
                self._log(
                    float(block.entry.begin),
                    f"Charging at {unixtime2date(block.ready)} for "
                    f"{block.end - block.ready:.0f}s, putting back "
                    f"{self._battery.net_charge(block.attitude_in, block.ready, block.end):.0f} Wh",
                    block.entry.obsid,
                )
        violation = self._battery.first_over_limit(self._timeline_energy(charged))
        if violation is not None:
            self._log(
                violation,
                "The battery goes below its planning level at "
                f"{unixtime2date(violation)}",
            )
        return charged

    @staticmethod
    def _copy_for_reconnection(block: _Block) -> _Block:
        """Copy the mutable entries and slew list before speculative reconnection."""
        return block.model_copy(
            update={
                "entry": block.entry.model_copy(),
                "steps": [step.model_copy() for step in block.steps],
                "step_slews": list(block.step_slews),
            }
        )

    def _charge_excess(self, timeline: Sequence[_Block]) -> float:
        limit = self._battery.limit
        assert limit is not None
        return max(
            0.0, max(self._battery.peaks(self._timeline_energy(timeline))) - limit
        )

    def _replace_charge(
        self, timeline: Sequence[_Block], index: int, replacement: _Block | None
    ) -> list[_Block] | None:
        """Remove/shorten a charge and validate its actual departure connection."""
        pred = replacement or (timeline[index - 1] if index else self._origin)
        after = timeline[index + 1 :]
        if after:
            chain = self._connect_chain(pred, after)
            if chain is None:
                return None
            tail = self._reconnected(pred, after, chain[0][1])
            # A following sliding activity may settle earlier on reconnection.
            first = tail[0]
            if first.is_activity and (
                first.arrival > first.ready
                or self.ctx.first_hold_violation(
                    first.attitude_out,
                    first.ready,
                    self.ctx.ceil_step(first.end),
                    first.entry.activity_mode,
                )
                is not None
            ):
                return None
        else:
            tail = []
        return [*timeline[:index], *([replacement] if replacement else []), *tail]

    def _charged_timeline(self, timeline: Sequence[_Block]) -> list[_Block]:
        """Reserve charging only where the full forecast needs it.

        Price actual ingress, departure and idle generation, with battery
        saturation and finite drives. Removing a candidate must leave a safe
        connection; shortening retains a verified feasible endpoint even when
        drive behaviour makes charge duration non-monotonic.
        """
        if not self._battery.active or self._within_level(
            self._timeline_energy(timeline)
        ):
            return list(timeline)
        charged = self._all_charge_timeline(timeline)
        excess = self._charge_excess(charged)
        preserved = {b.entry.obsid for b in timeline if b.is_charge}
        # Drop reversible candidate charges, working backwards.
        for index in range(len(charged) - 1, -1, -1):
            block = charged[index]
            if not block.is_charge or block.entry.obsid in preserved:
                continue
            trial = self._replace_charge(charged, index, None)
            if trial is not None:
                trial_excess = self._charge_excess(trial)
                if trial_excess <= max(excess, _CHARGE_ENERGY_TOLERANCE_WH):
                    charged, excess = trial, trial_excess
                    continue
            if excess > _CHARGE_ENERGY_TOLERANCE_WH:
                continue
            # Find a shorter feasible hold on the simulation grid.
            lower = self.ctx.ceil_step(block.ready + MIN_CHARGE_SECONDS)
            upper = self.ctx.floor_step(block.end)
            best = charged
            while lower < upper:
                stop = self.ctx.floor_step((lower + upper) / 2)
                shorter = self._copy_for_reconnection(block)
                shorter.end = stop
                shorter.entry.end = stop
                shorter.entry.ss_max = stop - shorter.ready
                shorter.entry.exptime = stop - shorter.ready
                trial = self._replace_charge(charged, index, shorter)
                if trial is not None and self._within_level(
                    self._timeline_energy(trial)
                ):
                    best = trial
                    upper = stop
                else:
                    lower = stop + self.ctx.step_size
            charged = best
        return charged

    def _all_charge_timeline(self, timeline: Sequence[_Block]) -> list[_Block]:
        """Generate geometry-feasible charges in idle sunlit stretches, on copies."""
        if not self._battery.active:
            return list(timeline)
        charged: list[_Block] = []
        # Where the solar-array drive is as the timeline goes: a charge's
        # attitude depends on it. Idle time holds the drive, so only the
        # blocks move it.
        angles = self._battery.drive_start
        stale = False
        """Whether the block before the gap follows and was given a new
        attitude here, so the block after it must be re-slewed from it."""
        for index in range(len(timeline) + 1):
            pred = timeline[index - 1] if index > 0 else self._origin
            if stale:
                # The block as it is here, on its copy where nothing is committed.
                pred = charged[-1]
            succ = timeline[index] if index < len(timeline) else None
            charges, succ_slew = self._gap_charges(
                pred, succ, angles, timeline[index + 1 :]
            )
            charged.extend(charges)
            for charge in charges:
                angles = self._angles_after(charge, angles)
            if succ is None:
                continue
            if not charges and stale:
                assert pred is not None
                succ_slew = self._connect(pred, succ, self._earliest_start(pred))
                if succ_slew is None:
                    raise RuntimeError(
                        f"Block {succ.entry.obsid} cannot be reached from the "
                        f"attitude activity {pred.entry.obsid} follows"
                    )
            if (charges or stale) and succ_slew is not None:
                succ = self._copy_for_reconnection(succ)
                if succ.activity is not None:
                    # A block that may begin late follows the charges before it.
                    before = charged[-1] if charged else self._origin
                    self._settle_block(succ, before.end if before is not None else None)
                self._apply_slew(succ, succ_slew)
            stale = bool(charges or stale) and succ.follows
            charged.append(succ)
            angles = self._angles_after(succ, angles)
        return charged

    def _angles_after(self, block: _Block, angles: Angles) -> Angles:
        """Where the solar-array drive is after ``block``, reached at ``angles``."""
        if not self._battery.driven:
            return angles
        return self._battery.driven_deltas(self._block_addition(block), angles)[1]

    def _gap_charges(
        self,
        pred: _Block | None,
        succ: _Block | None,
        angles: Angles,
        beyond: Sequence[_Block] = (),
    ) -> tuple[list[_Block], Slew | None]:
        """The charges that fit between ``pred`` and ``succ``, and the slew that
        then takes ``succ`` from the last of them.

        Charges are chained through the gap's sunlit stretches, each slewing
        from the block before it, at the charging attitude for where the
        solar-array drive is then (``angles`` as the gap starts, and where
        each charge leaves it after). The last must leave ``succ`` reachable
        from its charging attitude; where it does not, it is shortened, and
        failing that dropped and the one before it tried, until the chain
        connects. A ``succ`` that follows takes the charging attitude, so the
        first block it leads to in ``beyond`` must be reachable from there as
        well. Keyed on what the gap depends on, since the same gap is seen
        again and again as placements are tried around it.
        """
        ledger = self._battery
        led: tuple[tuple[int, float, Attitude], ...] = ()
        if succ is not None and succ.follows:
            led = tuple(
                (id(block), block.ready, block.attitude_in)
                for block in self._chain_led(beyond)
            )
        key = (
            id(pred) if pred is not None else None,
            pred.end if pred is not None else None,
            pred.attitude_out if pred is not None else None,
            id(succ) if succ is not None else None,
            succ.ready if succ is not None else None,
            succ.attitude_in if succ is not None else None,
            led,
            tuple(None if a is None else round(a, 3) for a in angles)
            if ledger.driven
            else (),
        )
        cached = self._gap_charges_cache.get(key)
        if cached is not None:
            return cached
        idle_begin = self._earliest_start(pred)
        idle_end = succ.ready if succ is not None else self.ctx.uend
        chain: list[tuple[_Block, float, float]] = []
        last = pred
        for span_begin, span_end, stretch in ledger.charges_in(idle_begin, idle_end):
            if stretch.attitude is None or last is not None and span_end <= last.end:
                continue
            start = max(span_begin, self._earliest_start(last))
            attitude = (
                ledger.charging_attitude(start, angles)
                if ledger.driven
                else stretch.attitude
            )
            if attitude is None:
                continue
            placed = self._charge_block(last, None, attitude, start, span_end)
            if placed is None:
                continue
            chain.append((placed[0], span_begin, span_end))
            last = placed[0]
            angles = self._angles_after(last, angles)
        succ_slew: Slew | None = None
        while chain and succ is not None:
            block, span_begin, span_end = chain[-1]
            succ_slew = self._successor_slew(block, succ, beyond)
            if succ_slew is not None:
                break
            chain.pop()
            before = chain[-1][0] if chain else pred
            shorter = self._charge_block(
                before,
                succ,
                block.attitude_in,
                max(span_begin, self._earliest_start(before)),
                span_end,
                beyond,
            )
            if shorter is not None:
                chain.append((shorter[0], span_begin, span_end))
                succ_slew = shorter[1]
                break
        result = ([block for block, _, _ in chain], succ_slew)
        self._gap_charges_cache[key] = result
        return result

    def _charge_block(
        self,
        pred: _Block | None,
        succ: _Block | None,
        attitude: Attitude,
        span_begin: float,
        span_end: float,
        beyond: Sequence[_Block] = (),
    ) -> tuple[_Block, Slew | None] | None:
        """Build a charge in a sunlit idle span, or None if none fits.

        The charge slews from ``pred`` as soon as it can, holds the charging
        attitude while it is allowed until the span ends, and ends early
        enough for ``succ`` to be reached from the charging attitude.
        """
        ledger = self._battery
        start = self.ctx.ceil_step(span_begin)
        slew = self.ctx.slew(
            self._start_attitude(pred, start),
            attitude,
            start,
            obstype=ObsType.CHARGE,
            obsid=self._next_charge_obsid,
        )
        if self.ctx.first_slew_violation(slew, ACSMode.SLEWING) is not None:
            return None
        hold_begin = self.ctx.ceil_step(float(slew.slewend))
        latest = self.ctx.floor_step(span_end - ledger.slew_allowance)
        violation = self.ctx.first_hold_violation(
            attitude, hold_begin, latest, ACSMode.CHARGING
        )
        if violation is not None:
            latest = min(latest, violation)
        hold_end = latest
        while hold_end - hold_begin >= MIN_CHARGE_SECONDS:
            block = self._charge_entry(attitude, slew, hold_begin, hold_end)
            if succ is None:
                return block, None
            succ_slew = self._successor_slew(block, succ, beyond)
            if succ_slew is not None:
                return block, succ_slew
            hold_end -= self.ctx.step_size
        return None

    def _charge_entry(
        self, attitude: Attitude, slew: Slew, hold_begin: float, hold_end: float
    ) -> _Block:
        """The plan entry and block of a charge holding ``attitude``."""
        ra, dec, roll = attitude
        duration = max(0, int(round(hold_end - hold_begin)))
        entry = PlanEntry(
            config=self.config,
            name="CHARGE",
            ra=ra,
            dec=dec,
            roll=roll,
            begin=float(slew.slewstart),
            slewtime=int(slew.slewtime),
            slewdist=float(slew.slewdist),
            great_circle_deg=float(slew.great_circle_deg),
            end=hold_end,
            obsid=self._next_charge_obsid,
            obstype=ObsType.CHARGE,
            ss_min=0,
            ss_max=duration,
        )
        entry.exptime = duration
        self._next_charge_obsid += 1
        return _Block(
            entry=entry,
            attitude_in=attitude,
            attitude_out=attitude,
            ready=hold_begin,
            end=hold_end,
            slew=slew,
        )

    def _log(self, utime: float, description: str, obsid: int | None = None) -> None:
        self.log.log_event(
            utime=utime,
            event_type="SCHEDULER",
            description=description,
            obsid=obsid,
            acs_mode=None,
        )
