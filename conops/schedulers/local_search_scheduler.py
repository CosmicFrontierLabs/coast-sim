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
from collections.abc import Mapping, Sequence
from copy import copy
from datetime import datetime
from itertools import pairwise

from pydantic import BaseModel, ConfigDict

from ..common import ObsType
from ..config import MissionConfig
from ..ditl.ditl_log import DITLLog
from ..ditl.plan_validator import PLAN_SCIENCE_OBSTYPES, entry_obstype
from ..targets import Plan, Pointing
from ..targets.merit import MeritBreakdown
from ..targets.plan_entry import snapshot_min_seconds
from .battery import Additions
from .priority_scheduler import (
    PriorityScheduler,
    _Block,
    _collection_seconds,
    _Request,
    program_shares,
)
from .recorder import RecorderAmount

# Cumulative bounds a uniform draw picks a move kind from.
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
    """

    scheduler_name = "local_search"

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
        **options: object,
    ) -> None:
        super().__init__(config, targets, begin, end, **options)  # type: ignore[arg-type]
        self.start_plan = start_plan
        """A plan to start from where it scores higher than the priority-first
        plan: its science entries decoded in time order at their own times,
        such as the plan a dispatch run of the same requests executed. The
        search, or the solver, then improves on the better of the two, so the
        plan returned scores at least as well as either."""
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
        self._window_repaired = False
        """Whether :meth:`_repair_window` has recovered a timed visit in
        this schedule."""
        self._recovered_window: _PendingWindow | None = None
        """The one window recovered, which later passes may restore."""
        """Objective of the priority-first plan."""
        self.start_score = 0.0
        """Objective of the chosen decoded start, including any better seed."""
        self.score = 0.0
        """Objective of the returned plan."""

    def schedule(self) -> Plan:
        """Build the priority-first plan, then search for a better one, within
        the wheels' momentum where the configuration tracks it."""
        self.search_iterations.clear()
        self.search_limits.clear()
        self._window_repaired = False
        self._recovered_window = None
        plan = self._plan_within_momentum(self._plan_once)
        plan = self._refine_settled_plan(plan)
        return self._augment_selected_plan(plan)

    def _plan_once(self) -> Plan:
        start = self._start_from_priority_plan()
        best = self._best = self._search(start)
        return self._finish_best(best)

    def _start_from_priority_plan(self) -> _Decoded:
        """Build the priority-first plan and return it as a decoded sequence."""
        self._reserve_fixed()
        # Copies, because placing science reconnects the fixed blocks' slews.
        fixed = [self._copy_block(block) for block in self.timeline]
        fixed_entries = {id(block.entry) for block in self.timeline}
        requests = self._requests()
        self._by_obsid = {int(r.target.obsid): r for r in requests}
        self._initial_remaining = {
            obsid: r.remaining for obsid, r in self._by_obsid.items()
        }
        allocated = self.allocated or {}
        self._initial_allocated = {
            (obsid, n): span.seconds
            for obsid, spans in allocated.items()
            for n, span in enumerate(spans)
        }
        self._initial_last_visit = dict(self._last_visit)
        self._initial_last_visit_window = dict(self._last_visit_window)
        self._initial_categories = dict(self._category_seconds)
        self._initial_groups = dict(self._group_seconds)
        self._initial_volumes = tuple(self._volumes)
        self._initial_energy = tuple(self._energy)

        self._place_requests(self._with_allocated_time(requests))
        self._greedy_timeline = list(self.timeline)
        # Not locked entries, nor activities re-placed as attitude-holding copies.
        science = [
            b
            for b in self._greedy_timeline
            if not b.is_fixed and id(b.entry) not in fixed_entries
        ]
        self._fixed = fixed
        self.initial_score = self._timeline_score(science)

        # A window that failed in priority order may fit in another order.
        for request in self._by_obsid.values():
            request.skipped.clear()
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
            (self._momentum_seed, False),
        ):
            if candidate is None:
                continue
            # Repair the preceding optimized plan under the new dumps.
            self._fixed = [self._copy_block(block) for block in priority_fixed]
            self._initial_volumes, self._initial_energy = (
                priority_volumes,
                priority_energy,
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

    def _settle_from(self, plan: Plan) -> None:
        """Hold each late-starting fixed block where ``plan`` held its activity."""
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
            self._settle_block(settled, begin)
            following = self._fixed[index + 1] if index + 1 < len(self._fixed) else None
            if following is not None and settled.end > following.ready:
                continue
            self._settle_block(block, begin)
            block.latest_ready = block.ready
        changes = self._fixed_data_changes(original, self._fixed)
        self._initial_volumes = self._ledger.add_all(self._initial_volumes, changes)
        self._initial_energy = self._charged_energy(self._fixed)

    def _decode_plan(self, plan: Plan) -> _Decoded:
        """Decode a plan's science as a start sequence, one snapshot per observation."""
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
                snapshots.append(
                    _Snapshot(
                        obsid=obsid,
                        seconds=seconds,
                        release=float(entry.begin),
                        visit=entry.visit,
                        remainder=self._below_minimum(request, seconds),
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
        # Keep each snapshot where the plan had it, dropping any it cannot take.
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

    def _finish_best(self, best: _Decoded) -> Plan:
        """Return the best plan found, or the priority-first plan if better."""
        best_score = self._objective(best.final)
        if self._improves(
            best_score, best.final.timeline, self.initial_score, self._greedy_timeline
        ):
            self.score = best_score
            self._set_unplaced(best.final.remaining)
            timeline = best.final.timeline
        else:
            self.score = self.initial_score
            timeline = self._greedy_timeline

        return self._finish(timeline)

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
                # A following hold's inherited pose is left out.
                *(
                    (None,) * 4
                    if inherited
                    else (e.ra, e.dec, e.roll, e.spacecraft_attitude)
                ),
                e.instrument_name,
                tuple(sorted(e.instrument_modes.items())),
                e.fixed_data_gb,
                e.desaturation,
            )
            for block in timeline
            for inherited in [inherited_poses and block.is_activity and block.follows]
            for e in block.steps or [block.entry]
        )

    def _augment_selected_plan(self, plan: Plan) -> Plan:
        """Fill unused time while preserving every selected visit and hold."""
        if not plan.entries or not self._by_obsid:
            return plan
        original = list(self.timeline)
        trial, requests = self._placement_trial(original, keep_poses=True)
        if not requests:
            return plan
        trial._place_requests(trial._with_allocated_time(requests))
        return self._consider_placement(trial, plan, original)

    def _refine_settled_plan(self, plan: Plan) -> Plan:
        """Rebuild once where settling released time hidden from the search."""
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
        # Rebuild each ingress from the real predecessor.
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
                # Keep settled times; augmentation also keeps the selected poses.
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
            # Future reservations space visits on either side as locked visits.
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
        # Validate the plan as execution will receive it.
        trial._finish(trial.timeline)
        fixed = {self._science_key(b) for b in self._fixed}
        science = [
            b
            for b in trial.timeline
            if not b.is_fixed and self._science_key(b) not in fixed
        ]
        score = self._timeline_score(science)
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
        self.score = self._timeline_score(science, freeze_merits=True)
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
        # Historical blocks use their own window, not the last one tried.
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
        remaining = state.remaining[obsid]
        exposure = self._initial_remaining[obsid]
        if not _wants_more(request, remaining, exposure):
            return state

        # _fit_in_gap sizes the snapshot from the request's remaining exposure.
        request.remaining = min(remaining, snapshot.seconds)
        request.placed_before = remaining < exposure or snapshot.remainder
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
            # Keep cumulative values unchanged to avoid rounding differences.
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
        """Return the requests the current plan leaves exposure to place."""
        return [
            obsid
            for obsid, request in self._by_obsid.items()
            if _wants_more(
                request, current.final.remaining[obsid], self._initial_remaining[obsid]
            )
        ]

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

    def _improves(
        self,
        score: float,
        timeline: Sequence[_Block],
        incumbent_score: float,
        incumbent: Sequence[_Block],
        *,
        accept_equal_timing: bool = False,
    ) -> bool:
        """Prefer more value, then earlier science, retaining an exact tie."""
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
