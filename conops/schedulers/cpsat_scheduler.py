"""Plan with the OR-Tools CP-SAT constraint solver.

:class:`CpSatScheduler` splits the horizon into consecutive chunks and, for each,
lets CP-SAT choose which snapshots to observe and in what order. A candidate is
one snapshot of a request in one of its visibility windows (as many per window
as the exposure needs and the window holds), with an optional start and a
collection length between the request's ``ss_min`` and ``ss_max``. A circuit
through the chosen candidates sets their order. Each slew starts on the first
simulation step after the task before it ends, and once its target is visible,
as ACS requires. Ground passes are fixed tasks. The objective is the
merit-weighted, earliness-discounted science time that
:class:`~conops.schedulers.LocalSearchScheduler` maximizes. The onboard
recorder is in the model: each candidate's data goes on the recorder in the
segment, between contacts, where its collection starts, and every segment's
peak volume is kept within the planning limit, so the solver trades high-data
science against low-data science directly.

The model approximates slews (each target's roll is chosen before solving),
so each chunk's order is decoded with the scheduler's exact checks before the next
chunk is solved from where it leaves the spacecraft. Every plan therefore
executes as planned.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Generic, NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from ..common import ACSMode
from ..common.vector import attitude_to_quat, quaternion_deltas
from ..config import MissionConfig
from ..config.acs import scheduled_slew_time
from ..simulation.slew import Slew
from ..targets import Plan, Pointing
from ..targets.merit import MeritModel
from ..targets.plan_entry import (
    extra_data_gb,
    instrument_modes_of,
    snapshot_min_seconds,
)
from ._delivered_shares import (
    DeliveredShares,
    NodeScience,
    ProgramCounters,
    add_delivered_shares,
    hint_delivered_shares,
)
from .context import Attitude
from .local_search_scheduler import (
    LocalSearchScheduler,
    _Decoded,
    _Snapshot,
    _State,
)
from .priority_scheduler import _Block, _Request, program_shares
from .recorder import RecorderLedger, combine_amounts

if TYPE_CHECKING:
    from ortools.sat.python import cp_model

WindowKey = tuple[int, float]
"""A request's obsid and the Unix start time of one of its visibility windows."""

SpanKey = tuple[int, int]
"""A request's obsid and the index of one of its spans of allocated time."""

_SEED_RANGE = 2**31
"""Seeds CP-SAT accepts are 0 up to this, exclusive."""

_KB_PER_GB = 1_000_000
"""The model counts data in kilobits, so that volumes are whole numbers:
whatever adds data is rounded up to a whole kilobit and whatever removes it
down, so the model never counts less data than the ledger does."""

_KB_ROUNDING = 1e-6
"""Kilobits within which a value is taken as the whole number it is next to,
so a rate that is whole in gigabits per second does not round up."""


_EMPTY_CHAIN = 2
"""A chain of the start and end sentinels alone holds no task."""


_SOLVED_CHUNK_CACHE_SIZE = 16
"""Compiled model snapshots retained per solve-cache store at most."""

_HINT_COMPLETION_SECONDS = 1.0
"""Seconds at most to derive a chunk's whole starting solution from its hint;
it takes a few hundredths of a second."""

_URGENCY_SCALE = 1_000_000
"""Native urgency-factor resolution; exact decoding retains full float values."""


_ModelT = TypeVar("_ModelT")
_SolverT = TypeVar("_SolverT")


class _SolvedChunk(BaseModel, Generic[_ModelT, _SolverT]):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    shape: tuple[int, int, str]
    model: _ModelT
    solver: _SolverT
    status: str
    statistics: str | None = None
    text: str | None = None


class _SolveProbe(NamedTuple):
    shape: tuple[int, int, str]
    statistics: str | None
    text: str | None


class _ChunkSolveCache:
    """Reuse completed deterministic searches of exactly equal compiled models.

    Cheap shape/statistics filters avoid serializing every model. A hit still
    requires complete model-text equality, including hints and all resource
    coefficients. Owned snapshots prevent a later model edit changing what a
    cached response solved. Responses are read through the current chunk's
    variables and target mapping, then decoded against the current exact state.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[
            int, _SolvedChunk[cp_model.CpModel, cp_model.CpSolver]
        ] = OrderedDict()
        self._serial = 0
        self.hits = 0

    def find(
        self, model: cp_model.CpModel, parameters: str
    ) -> tuple[_SolvedChunk[cp_model.CpModel, cp_model.CpSolver] | None, _SolveProbe]:
        shape = (len(model.proto.variables), len(model.proto.constraints), parameters)
        statistics = text = None
        for number, cached in reversed(self._entries.items()):
            if cached.shape != shape:
                continue
            if statistics is None:
                statistics = model.model_stats()
            if cached.statistics is None:
                cached.statistics = cached.model.model_stats()
            if cached.statistics != statistics:
                continue
            if text is None:
                text = str(model.proto)
            if cached.text is None:
                cached.text = str(cached.model.proto)
            if cached.text == text:
                self._entries.move_to_end(number)
                self.hits += 1
                return cached, _SolveProbe(shape, statistics, text)
        return None, _SolveProbe(shape, statistics, text)

    def remember(
        self,
        probe: _SolveProbe,
        model: cp_model.CpModel,
        solver: cp_model.CpSolver,
        status: str,
    ) -> None:
        self._serial += 1
        self._entries[self._serial] = _SolvedChunk(
            shape=probe.shape,
            model=model.clone(),
            solver=solver,
            status=status,
            statistics=probe.statistics,
            text=probe.text,
        )
        if len(self._entries) > _SOLVED_CHUNK_CACHE_SIZE:
            self._entries.popitem(last=False)


def _kb_up(gb: float) -> int:
    return int(np.ceil(gb * _KB_PER_GB - _KB_ROUNDING))


def _kb_down(gb: float) -> int:
    return int(np.floor(gb * _KB_PER_GB + _KB_ROUNDING))


class _ChunkRecorder(NamedTuple):
    """The recorder over a chunk's segments, in kilobits and seconds from the origin.

    The segments are those from the one the chunk starts in to the end of the
    horizon: a candidate's data stays on the recorder, less what each contact
    removes, until the horizon ends, so every later peak counts.
    """

    edges: list[int]
    """Recorder segment boundaries relative to the chunk origin."""
    entering: int
    """The volume entering the first segment, after its contact."""
    accrual: list[int]
    """Housekeeping generated in each segment, outside its contact."""
    fixed: list[int]
    """Science already planned in each segment: before the chunk, locked, or
    the selected incumbent's snapshots after it."""
    removal: list[int]
    """What the contact at the start of each segment downlinks."""
    removal_accrual: list[int]
    """Housekeeping generated during that contact."""
    limit: int
    """The planning limit, rounded down and less a kilobit: the recorder is
    kept below the limit, not at it."""
    data: list[tuple[int, int]] | None = None
    """Per-task data for this store; legacy task.data when absent."""


class _ChunkBattery(NamedTuple):
    """The battery over a chunk's runs, in watt-seconds and seconds from the origin.

    The runs are the sunlit and eclipse runs from the one the chunk starts in
    to the end of the horizon. Energy in a run is linear in how long each
    candidate occupies it: the run's idle power for every second, replaced by
    the candidate's net power for the seconds it is there, and the slewing
    power for its slew in. The deficit at a run's end carries into the next,
    never below zero, and charging never takes it below the recharge floor
    or below where it entered the run already under the floor; it must stay
    within the limit at every run's end.
    """

    edges: list[int]
    """Where each run after the first starts."""
    sunlit: list[bool]
    """Whether each run is in sunlight."""
    entering: int
    """The deficit at the chunk's origin."""
    idle: list[int]
    """Watts drawn by idle time in each run: negative in a sunlit run with a
    charging attitude, where idle time charges."""
    slew: list[int]
    """Watts drawn by a slew in each run."""
    fixed: list[int]
    """Energy already planned in each run, relative to its idle power: the
    passes in the chunk and the selected incumbent's snapshots after it."""
    limit: int
    """The planning limit as a deficit."""
    floor: int
    """The deficit charging is not counted below."""
    horizon: int
    """Seconds from the origin to the end of the horizon."""


class _Span(NamedTuple):
    """Allocated time a candidate snapshot can use, if it arrives in time."""

    key: SpanKey
    arrival: tuple[int, int]
    """Arrivals, from the chunk's origin, whose collection starts in the span."""
    rate: float
    """Objective value per allocated second, beyond the candidate's rate."""


class _PlannedSnapshot(NamedTuple):
    """Where the priority-first plan put a snapshot."""

    arrival: float
    """When its slew ends."""
    seconds: float
    """Its collection length."""
    visit: int | None = None
    """Its visit window, for a target with visit windows."""


class _TaskHint(NamedTuple):
    """A task's place in the solver's starting solution."""

    slew_step: int
    """The step its slew starts on."""
    arrival: int
    """Its arrival, in seconds from the chunk's origin."""
    collection: int
    """Its collection length, in seconds."""


class _Urgency(BaseModel):
    """Shared-model urgency at each possible decision step of a candidate."""

    model_config = ConfigDict(frozen=True)

    values: tuple[int, ...] = Field(min_length=1)
    scale: int = Field(ge=1)
    weight: float = Field(ge=0, allow_inf_nan=False)
    earliness: float = 0.0
    offset: float = 0.0
    late: float = 0.0
    allocation_bonus: float = 0.0


class _Task:
    """One node of a chunk's circuit: the start, a pass, or a candidate snapshot.

    Times are whole seconds from the chunk's origin, when the spacecraft is free
    to start the chunk's first slew.
    """

    def __init__(
        self,
        key: WindowKey | None,
        attitude: tuple[Attitude, Attitude],
        arrival: tuple[int, int],
        *,
        copy: int = 0,
        spacing: int | None = None,
        duration: int = 0,
        overhead: int = 0,
        setup: int = 0,
        collection: tuple[int, int] = (0, 0),
        whole: int | None = None,
        window: tuple[int, int] = (0, 0),
        rate: float = 0.0,
        earliness: float = 0.0,
        offset: float = 0.0,
        late: float = 0.0,
        due: int = 0,
        cadence: int = 0,
        data: tuple[int, int] = (0, 0),
        power: tuple[int, int] = (0, 0),
        spans: Sequence[_Span] = (),
        visit: int | None = None,
        urgency: _Urgency | None = None,
        inherits_attitude: bool = False,
        science: NodeScience | None = None,
        next_visit: int | None = None,
    ) -> None:
        self.next_visit = next_visit
        """For a request whose visits wait for its cadence, when the slew of
        its next visit after the chunk starts in the plan kept after the
        chunk; None if that plan has no such visit."""
        self.science = science or NodeScience()
        self.key = key
        """Request and window of a candidate snapshot; None for the start and passes."""
        self.visit = visit
        """The visit window of a candidate of a target with visit windows:
        at most one of a window's candidates is taken."""
        self.copy = copy
        """Which of the window's snapshots of the request this is, from 0."""
        self.spacing = spacing
        """For a request whose visits wait for its cadence, seconds from this
        snapshot's arrival plus its collection to the next visit's slew."""
        self.attitude_in, self.attitude_out = attitude
        self.arrival = arrival
        """Earliest and latest arrival."""
        self.duration = duration
        """Seconds from arrival to the end of a fixed task."""
        self.overhead = overhead
        """Setup, cleanup and handoff seconds of a candidate snapshot."""
        self.setup = setup
        """Seconds from a candidate's arrival to its collection, which places
        its data in a recorder segment."""
        self.collection = collection
        """Shortest and longest collection of a candidate snapshot, in seconds."""
        self.whole = whole
        """The least the snapshot collects unless it takes the last of the
        request's exposure in the chunk, where that is more than the shortest
        collection; None where the shortest collection applies either way."""
        self.window = window
        """The candidate's visibility window, in which its slew starts."""
        self.rate = rate
        """Objective value per second of collection."""
        self.urgency = urgency
        self.inherits_attitude = inherits_attitude
        """A mandatory hold keeps its predecessor's departure attitude."""
        self.earliness = earliness
        """For a request with a deadline, value per second of collection lost
        per second the arrival is delayed."""
        self.offset = offset
        """Value per second of collection added to the rate for an arrival at the
        chunk's origin, before the earliness discount; negative when the
        discount has already begun there."""
        self.late = late
        """For a request whose visits wait for its cadence, value per second of
        collection lost per second the slew starts after the visit is due, for
        up to a cadence."""
        self.due = due
        """For such a request, when its first visit in the chunk is due."""
        self.cadence = cadence
        """For such a request, its cadence, in whole seconds."""
        self.data = data
        """Kilobits the snapshot puts on the recorder per second of collection,
        and once whatever its length."""
        self.power = power
        """Net watts the snapshot draws in sunlight, at its attitude, and in
        eclipse."""
        self.slew_in = 0
        """The shortest slew into the snapshot, in seconds."""
        self.spans = list(spans)
        """Allocated time the candidate's collection can count against."""

    @property
    def obsid(self) -> int | None:
        return self.key[0] if self.key is not None else None

    @property
    def optional(self) -> bool:
        """Whether this is a candidate the solver may leave out."""
        return self.key is not None

    @property
    def shortest(self) -> int:
        """Seconds from arrival to the end, at the shortest collection."""
        return self.duration + self.overhead + self.collection[0]


class _ChunkModel:
    """The CP-SAT model of one chunk.

    Task 0 is the start, where the spacecraft is at the chunk's origin. The
    solver chooses which candidates are present, a circuit from the start
    through them and the passes that orders them, and each task's slew step,
    arrival and collection length.
    """

    def __init__(
        self,
        tasks: Sequence[_Task],
        slews: npt.NDArray[np.int64],
        step: int,
        chunk_seconds: int,
        budget: dict[int, float],
        recorder: _ChunkRecorder | list[_ChunkRecorder] | None = None,
        battery: _ChunkBattery | None = None,
        allocated_left: Mapping[SpanKey, float] | None = None,
        category_caps: Sequence[tuple[int, Sequence[int]]] = (),
        delivered_history: Mapping[str, float] | None = None,
    ) -> None:
        from ortools.sat.python import cp_model

        self.tasks = tasks
        self.category_caps = list(category_caps)
        """For each category with a time budget: the seconds its candidates
        may collect in this chunk together, and the candidates' indices."""
        self.recorders = (
            recorder
            if isinstance(recorder, list)
            else ([] if recorder is None else [recorder])
        )
        self.battery = battery
        self.slews = slews
        """Seconds of the scheduled slew from each task to each other task."""
        self.step = step
        self.chunk_seconds = chunk_seconds
        self.allocated_left = dict(allocated_left or {})
        """Allocated seconds left in each span the candidates can use."""
        model = self.model = cp_model.CpModel()
        self.solve_cache: _ChunkSolveCache | None = None
        self.arrival = [
            model.new_int_var(*task.arrival, f"arrival{k}")
            for k, task in enumerate(tasks)
        ]
        self.present = [
            model.new_bool_var(f"present{k}")
            if task.optional
            else model.new_constant(1)
            for k, task in enumerate(tasks)
        ]
        self.collection = [
            model.new_int_var(*task.collection, f"collection{k}")
            for k, task in enumerate(tasks)
        ]
        # New snapshots depart on a simulation step. Fixed tasks already have
        # settled times and can need an ingress between those steps.
        last_step = max(task.arrival[1] for task in tasks) // step
        self.slew_step = [
            model.new_int_var(0, last_step, f"slew{k}") for k in range(len(tasks))
        ]
        self.fixed_slew_start = {
            k: model.new_int_var(0, task.arrival[1], f"fixed_slew_start{k}")
            for k, task in enumerate(tasks)
            if not task.optional
        }
        for k, start in self.fixed_slew_start.items():
            # Keep the step index as a projection for hints and diagnostics;
            # it does not round the fixed task's actual departure time.
            model.add_division_equality(self.slew_step[k], start, step)
        self.last_slew = step * last_step
        """The latest a new snapshot's step-aligned slew can start."""
        self._add_snapshot_constraints()
        self._add_cadence_spacing()
        self._add_visit_windows()
        self._add_circuit()
        self._add_objective(budget)
        self.recorder_variables = [
            self._add_recorder(recorder) for recorder in self.recorders
        ]
        self._add_battery()
        self.delivered_variables: ProgramCounters[cp_model.IntVar] | None = None
        if delivered_history is not None and any(
            task.science.allocated_share is not None and task.science.weight > 0
            for task in tasks
        ):
            self.delivered_variables = add_delivered_shares(
                self,
                DeliveredShares(
                    history=dict(delivered_history),
                    nodes=tuple(task.science for task in tasks),
                ),
            )

    def _slew_start(self, k: int) -> cp_model.LinearExpr:
        """Departure seconds, quantized only for a new snapshot."""
        start = self.fixed_slew_start.get(k)
        return start if start is not None else self.step * self.slew_step[k]

    def _add_snapshot_constraints(self) -> None:
        """Keep each present candidate in its window and the chunk."""
        model, step = self.model, self.step
        arrival, present, collection = self.arrival, self.present, self.collection
        for k, task in enumerate(self.tasks):
            if task.optional:
                # Collection, cleanup and handoff finish inside the window.
                model.add(
                    arrival[k] + task.overhead + collection[k] <= task.window[1]
                ).only_enforce_if(present[k])
                # ACS starts a slew only once its target is visible.
                model.add(step * self.slew_step[k] >= task.window[0]).only_enforce_if(
                    present[k]
                )
                # The chunk holds the snapshots whose slews start in it.
                model.add(
                    step * self.slew_step[k] < self.chunk_seconds
                ).only_enforce_if(present[k])
            if (
                task.copy > 0
                and self.tasks[k - 1].key == task.key
                and self.tasks[k - 1].visit == task.visit
            ):
                # Copies of the same visit are used in order. Distinct visit
                # windows remain independently optional.
                model.add_implication(present[k], present[k - 1])
                model.add(
                    arrival[k] >= arrival[k - 1] + task.overhead + collection[k - 1]
                ).only_enforce_if(present[k])

    def _add_visit_windows(self) -> None:
        """Take at most one candidate per visit window of a target with visit
        windows: a window that spans two visibility windows has a candidate
        in each."""
        by_visit: dict[tuple[int, int], list[int]] = {}
        for k, task in enumerate(self.tasks):
            if task.visit is not None and task.obsid is not None:
                by_visit.setdefault((task.obsid, task.visit), []).append(k)
        for candidates in by_visit.values():
            if len(candidates) > 1:
                self.model.add(sum(self.present[k] for k in candidates) <= 1)

    def _add_cadence_spacing(self) -> None:
        """Keep a cadence request's visits at least its cadence apart, and
        measure how late each visit is."""
        visits_of: dict[int, list[int]] = {}
        self.visits_of = visits_of
        """Each cadence request's candidates, in time order."""
        for k, task in enumerate(self.tasks):
            if task.spacing is not None and task.obsid is not None:
                visits_of.setdefault(task.obsid, []).append(k)
        for visits in visits_of.values():
            # Candidates are ranked, with the windows the priority-first plan
            # used first, so a later window can come before an earlier one.
            # Visit-specific pointings can have visibility spans in another
            # order. Arrival bounds put the visits in time order: each waits
            # for its cadence after the preceding collection ends.
            visits.sort(key=lambda k: (self.tasks[k].arrival[0], self.tasks[k].copy))
            for n, i in enumerate(visits):
                spacing = self.tasks[i].spacing
                assert spacing is not None
                for j in visits[n + 1 :]:
                    self.model.add(
                        self.step * self.slew_step[j]
                        >= self.arrival[i] + self.collection[i] + spacing
                    ).only_enforce_if([self.present[i], self.present[j]])
                # The plan kept after the chunk releases the request's next
                # visit at a fixed time. A visit in the chunk that ends less
                # than a cadence before it makes the decoder place that visit,
                # and every snapshot after it, later.
                next_visit = self.tasks[i].next_visit
                if next_visit is not None:
                    self.model.add(
                        self.arrival[i] + self.collection[i] + spacing <= next_visit
                    ).only_enforce_if(self.present[i])
        model, step = self.model, self.step
        self.next_due: dict[int, cp_model.IntVar] = {}
        """When the visit after a cadence candidate is due, if it is present."""
        self.due: dict[int, cp_model.IntVar] = {}
        """When a cadence candidate is due."""
        self.overdue: dict[int, cp_model.IntVar] = {}
        """At least the seconds a present cadence candidate's slew starts after
        it is due, and no less than 0."""
        self.lateness: dict[int, cp_model.IntVar] = {}
        """Its overdue seconds, up to a cadence; its discount follows this."""
        for visits in visits_of.values():
            changing_value = any(
                self.tasks[k].science.weight > 0
                and self.tasks[k].science.allocated_share is not None
                and self.tasks[k].science.late > 0
                for k in visits
            )
            if self.tasks[visits[0]].late == 0.0 and not changing_value:
                continue
            for n, j in enumerate(visits):
                task = self.tasks[j]
                spacing = task.spacing
                assert spacing is not None
                next_due = self.next_due[j] = model.new_int_var(
                    0, _next_due_bound(task), f"next_due{j}"
                )
                model.add(
                    next_due == self.arrival[j] + self.collection[j] + spacing
                ).only_enforce_if(self.present[j])
                model.add(next_due == 0).only_enforce_if(~self.present[j])
                # A visit is due a cadence after the latest present visit
                # before it ends or, if none, when the request's next visit
                # is. An absent visit's next_due is 0, no later than task.due.
                earlier = [self.next_due[i] for i in visits[:n]]
                due_bound = max(
                    [task.due, *(_next_due_bound(self.tasks[i]) for i in visits[:n])]
                )
                due = self.due[j] = model.new_int_var(task.due, due_bound, f"due{j}")
                model.add_max_equality(due, [task.due, *earlier])
                # Lateness up to a cadence costs value, so a visit after a
                # long gap is still worth taking.
                overdue = self.overdue[j] = model.new_int_var(
                    0, self.last_slew, f"overdue{j}"
                )
                if changing_value:
                    # Delivered shares can make a zero origin rate positive,
                    # or reverse its sign. A lower bound on lateness alone
                    # would then let the solver invent delay to improve value.
                    delay = model.new_int_var(
                        -due_bound, self.last_slew, f"cadence_delay{j}"
                    )
                    model.add(delay == step * self.slew_step[j] - due).only_enforce_if(
                        self.present[j]
                    )
                    model.add(delay == 0).only_enforce_if(~self.present[j])
                    model.add_max_equality(overdue, [0, delay])
                else:
                    model.add(
                        overdue >= step * self.slew_step[j] - due
                    ).only_enforce_if(self.present[j])
                lateness = self.lateness[j] = model.new_int_var(
                    0, task.cadence, f"lateness{j}"
                )
                model.add_min_equality(lateness, [overdue, task.cadence])

    def _add_circuit(self) -> None:
        """Order the tasks by a circuit from the start, timing each slew.

        An arc joins two tasks only if the second can be reached in time
        straight after the first.
        """
        model, step, tasks = self.model, self.step, self.tasks
        arrival, collection = self.arrival, self.collection
        # A fixed successor can depart as soon as its predecessor finishes.
        leaves = [task.arrival[0] + task.shortest for task in tasks]
        opens = [_ceil(task.window[0], step) if task.optional else 0 for task in tasks]
        arcs: list[tuple[int, int, cp_model.LiteralT]] = []
        self.arc_literals: dict[tuple[int, int], cp_model.IntVar] = {}
        self.inherited_pose = {
            k: model.new_int_var(0, len(tasks) - 1, f"inherited_pose{k}")
            for k, task in enumerate(tasks)
            if task.inherits_attitude
        }
        self.inherited_slew: dict[tuple[int, int], cp_model.IntVar] = {}
        # A candidate left out loops to itself.
        for k, task in enumerate(self.tasks):
            if task.optional:
                arcs.append((k, k, ~self.present[k]))
        self.empty = model.new_bool_var("empty")
        """Whether the chunk observes nothing: the start loops to itself."""
        arcs.append((0, 0, self.empty))
        for i, before in enumerate(tasks):
            for j in range(1, len(tasks)):
                if i == j:
                    continue
                after = tasks[j]
                earliest = max(
                    _ceil(leaves[i], step) if after.optional else leaves[i],
                    opens[j],
                )
                if after.inherits_attitude:
                    minimum_slew = 0
                elif before.inherits_attitude:
                    minimum_slew = int(self.slews[:, j].min())
                else:
                    minimum_slew = int(self.slews[i, j])
                if earliest + minimum_slew > after.arrival[1]:
                    continue
                literal = model.new_bool_var(f"arc{i}_{j}")
                arcs.append((i, j, literal))
                self.arc_literals[(i, j)] = literal
                if before.optional and not after.optional:
                    # The decoder starts the slew from a new snapshot into
                    # the fixed block after it on a simulation step, so the
                    # snapshot ends by the last step from which the block is
                    # still reached. Without this the model fits a snapshot
                    # the decoder then places after the block instead.
                    ingress = 0 if after.inherits_attitude else minimum_slew
                    model.add(
                        arrival[i] + before.overhead + collection[i]
                        <= _floor(after.arrival[1] - ingress, step)
                    ).only_enforce_if(literal)
                # An ingress waits for its predecessor to finish, without
                # imposing a new-snapshot grid on an already settled task.
                slew_start = self._slew_start(j)
                model.add(
                    slew_start
                    >= arrival[i] + before.duration + before.overhead + collection[i]
                ).only_enforce_if(literal)
                if after.inherits_attitude:
                    # A hold does not slew to a pose copied from an earlier
                    # priority plan. Carry the last commanded pose through
                    # consecutive inherited holds, then slew from that pose.
                    pose = self.inherited_pose[i] if before.inherits_attitude else i
                    model.add(self.inherited_pose[j] == pose).only_enforce_if(literal)
                    model.add(arrival[j] >= slew_start).only_enforce_if(literal)
                elif before.inherits_attitude:
                    column = [int(seconds) for seconds in self.slews[:, j]]
                    duration = model.new_int_var(
                        min(column), max(column), f"inherited_slew{i}_{j}"
                    )
                    self.inherited_slew[(i, j)] = duration
                    model.add_element(self.inherited_pose[i], column, duration)
                    model.add(arrival[j] >= slew_start + duration).only_enforce_if(
                        literal
                    )
                else:
                    model.add(arrival[j] >= slew_start + minimum_slew).only_enforce_if(
                        literal
                    )
            if i != 0:
                closing = model.new_bool_var(f"arc{i}_0")
                arcs.append((i, 0, closing))
                self.arc_literals[(i, 0)] = closing
        # Arrival times rise along every arc, so the only circuit that skips
        # the start is the start's own loop, with nothing else present.
        model.add_circuit(arcs)

    def _add_objective(self, budget: dict[int, float]) -> None:
        """Maximize the value of the collection, within each request's budget."""
        model, present = self.model, self.present
        self.counted: dict[int, cp_model.IntVar] = {}
        """A candidate's collection if present, and 0 if not."""
        self.collection_arrival: dict[int, cp_model.IntVar] = {}
        """A deadline candidate's collection times its arrival, which its
        earliness discount follows; 0 if it is absent."""
        self.collection_lateness: dict[int, cp_model.IntVar] = {}
        """A cadence candidate's collection times its lateness, which its
        discount follows; 0 if it is absent."""
        totals: dict[int, list[cp_model.IntVar]] = {}
        self.urgency_factor: dict[int, cp_model.IntVar] = {}
        self.urgency_counted: dict[int, cp_model.IntVar] = {}
        objective = []
        for k, task in enumerate(self.tasks):
            obsid = task.obsid
            if obsid is None:
                continue
            counted = self.counted[k] = model.new_int_var(
                0, task.collection[1], f"counted{k}"
            )
            model.add(counted == self.collection[k]).only_enforce_if(present[k])
            model.add(counted == 0).only_enforce_if(~present[k])
            totals.setdefault(obsid, []).append(counted)
            objective.append((task.rate + task.offset) * counted)
            if task.earliness != 0.0:
                # A late snapshot loses a fraction of its value, so a shorter
                # one loses less: the discount is per second of collection.
                # counted is 0 when the candidate is absent, and so is this.
                product = self.collection_arrival[k] = model.new_int_var(
                    0, task.collection[1] * task.arrival[1], f"collection_arrival{k}"
                )
                model.add_multiplication_equality(product, [counted, self.arrival[k]])
                objective.append(-task.earliness * product)
            if k in self.lateness:
                # Likewise for a cadence visit's lateness.
                product = self.collection_lateness[k] = model.new_int_var(
                    0, task.collection[1] * task.cadence, f"collection_lateness{k}"
                )
                model.add_multiplication_equality(product, [counted, self.lateness[k]])
                objective.append(-task.late * product)
            objective.extend(self._urgency_objective(k, task, counted))
        for obsid, counted_list in totals.items():
            model.add(sum(counted_list) <= int(budget[obsid]))
        # A snapshot below the request's minimum is the remainder of its
        # exposure, as in the other planners: at most one per request, and
        # only where the chunk's snapshots of it take all the exposure the
        # chunk may place.
        remainders: dict[int, list[cp_model.IntVar]] = {}
        for k, task in enumerate(self.tasks):
            obsid = task.obsid
            if obsid is None or task.whole is None:
                continue
            remainder = model.new_bool_var(f"remainder{k}")
            model.add_implication(remainder, present[k])
            model.add(self.collection[k] >= task.whole).only_enforce_if(
                [present[k], ~remainder]
            )
            model.add(sum(totals[obsid]) == int(budget[obsid])).only_enforce_if(
                remainder
            )
            remainders.setdefault(obsid, []).append(remainder)
        for literals in remainders.values():
            model.add_at_most_one(literals)
        for cap, members in self.category_caps:
            # A category's time budget: its candidates share what is left.
            model.add(sum(self.counted[k] for k in members) <= cap)
        # Allocated seconds: collection that starts in a span of the request's
        # allocated time, up to what is left of it, is worth allocation_bonus
        # more.
        self.in_span: dict[tuple[int, int], cp_model.IntVar] = {}
        """Whether a candidate's collection starts in one of its spans."""
        self.span_seconds: dict[tuple[int, int], cp_model.IntVar] = {}
        """The seconds of that collection the span's allocated time counts."""
        used: dict[SpanKey, list[cp_model.IntVar]] = {}
        for k, task in enumerate(self.tasks):
            for n, span in enumerate(task.spans):
                within = self.in_span[(k, n)] = model.new_bool_var(f"in_span{k}_{n}")
                seconds = self.span_seconds[(k, n)] = model.new_int_var(
                    0, task.collection[1], f"span_seconds{k}_{n}"
                )
                model.add_implication(within, present[k])
                model.add(self.arrival[k] >= span.arrival[0]).only_enforce_if(within)
                model.add(self.arrival[k] <= span.arrival[1]).only_enforce_if(within)
                model.add(seconds <= self.counted[k])
                model.add(seconds == 0).only_enforce_if(~within)
                used.setdefault(span.key, []).append(seconds)
                objective.append(span.rate * seconds)
                urgency = task.urgency
                if urgency is not None and urgency.allocation_bonus != 0:
                    valued = model.new_int_var(
                        0, urgency.scale * task.collection[1], f"urgency_span{k}_{n}"
                    )
                    model.add_multiplication_equality(
                        valued, [self.urgency_factor[k], seconds]
                    )
                    objective.append(
                        urgency.weight
                        * urgency.allocation_bonus
                        / urgency.scale
                        * valued
                    )
        for key, seconds_list in used.items():
            left = self.allocated_left.get(key, 0.0)
            if np.isfinite(left):
                model.add(sum(seconds_list) <= int(left))
        model.maximize(sum(objective))

    def _urgency_objective(
        self, k: int, task: _Task, counted: cp_model.IntVar
    ) -> list[cp_model.LinearExpr]:
        """Value collection at the chosen slew step, including absent candidates."""
        urgency = task.urgency
        if urgency is None:
            return []
        model = self.model
        index = model.new_int_var(0, len(urgency.values) - 1, f"urgency_step{k}")
        model.add(index == self.slew_step[k]).only_enforce_if(self.present[k])
        model.add(index == 0).only_enforce_if(~self.present[k])
        factor = self.urgency_factor[k] = model.new_int_var(
            min(urgency.values), max(urgency.values), f"urgency_factor{k}"
        )
        model.add_element(index, urgency.values, factor)
        valued = self.urgency_counted[k] = model.new_int_var(
            0, urgency.scale * task.collection[1], f"urgency_collection{k}"
        )
        model.add_multiplication_equality(valued, [factor, counted])
        rate = urgency.weight / urgency.scale
        terms: list[cp_model.LinearExpr] = [rate * (1 + urgency.offset) * valued]
        if urgency.earliness > 0:
            delayed = model.new_int_var(
                0,
                urgency.scale * task.collection[1] * task.arrival[1],
                f"urgency_delayed{k}",
            )
            model.add_multiplication_equality(delayed, [valued, self.arrival[k]])
            terms.append(-rate * urgency.earliness * delayed)
        if k in self.lateness and urgency.late > 0:
            overdue = model.new_int_var(
                0,
                urgency.scale * task.collection[1] * task.cadence,
                f"urgency_overdue{k}",
            )
            model.add_multiplication_equality(overdue, [valued, self.lateness[k]])
            terms.append(-rate * urgency.late * overdue)
        return terms

    def _add_recorder(
        self, recorder: _ChunkRecorder
    ) -> tuple[dict[tuple[int, int], cp_model.IntVar], list[cp_model.IntVar]]:
        """Keep the recorder within its limit at the end of every segment.

        A candidate's data goes in the segment its collection starts in. Each
        segment's volume is what entered it after its contact, plus the
        housekeeping and science in it; what a contact cannot remove carries
        over. The carry-over is only bounded below, which is exact here: a
        larger carry-over only tightens the limit on the segments after it.
        """
        from ortools.sat.python import cp_model

        model, present, counted = self.model, self.present, self.counted
        segments = len(recorder.accrual)
        starts = [-(2**40), *recorder.edges]
        ends = [*recorder.edges, 2**40]
        in_segment: dict[tuple[int, int], cp_model.IntVar] = {}
        """Whether a candidate's collection starts in a segment, where it could
        start in more than one."""
        volume: list[list[cp_model.LinearExprT]] = [[] for _ in range(segments)]
        for k, task in enumerate(self.tasks):
            data = task.data if recorder.data is None else recorder.data[k]
            if not task.optional or data == (0, 0):
                continue
            per_second, fixed = data
            # The snapshot's data, 0 when it is absent (counted is 0 then).
            total = per_second * counted[k] + fixed * present[k]
            lo = task.arrival[0] + task.setup
            hi = task.arrival[1] + task.setup
            possible = [s for s in range(segments) if starts[s] <= hi and lo < ends[s]]
            if len(possible) == 1:
                volume[possible[0]].append(total)
                continue
            bound = per_second * task.collection[1] + fixed
            literals = []
            for s in possible:
                literal = in_segment[(k, s)] = model.new_bool_var(f"segment{k}_{s}")
                literals.append(literal)
                begins = self.arrival[k] + task.setup
                if s > 0:
                    model.add(begins >= starts[s]).only_enforce_if(literal)
                if s < segments - 1:
                    model.add(begins < ends[s]).only_enforce_if(literal)
                part = model.new_int_var(0, bound, f"volume{k}_{s}")
                model.add(part == total).only_enforce_if(literal)
                model.add(part == 0).only_enforce_if(~literal)
                volume[s].append(part)
            model.add(sum(literals) == present[k])
        carry_vars: list[cp_model.IntVar] = []
        """What each segment after the first starts with, after its contact."""
        level: cp_model.LinearExpr = cp_model.LinearExpr.constant(recorder.entering)
        for s in range(segments):
            if s > 0:
                carry = model.new_int_var(
                    0, recorder.limit + recorder.removal_accrual[s], f"carry{s}"
                )
                model.add(
                    carry >= level + recorder.removal_accrual[s] - recorder.removal[s]
                )
                carry_vars.append(carry)
                level = carry
            level = cp_model.LinearExpr.sum(
                [level, recorder.accrual[s] + recorder.fixed[s], *volume[s]]
            )
            model.add(level <= recorder.limit)
        return in_segment, carry_vars

    def _add_battery(self) -> None:
        """Keep the battery above its level at the end of every run.

        A candidate is in the run its arrival falls in, and what spills past
        that run's end is in the runs after, each for the seconds it holds
        of the candidate. Its energy is its net power less the
        run's idle power for the seconds it occupies in each, plus the slewing
        power less the idle power for its slew in; so a run's energy is its
        idle power for its whole length, plus what each candidate changes. In
        an eclipse run everything draws, so the run's end is its peak; in a
        sunlit run the deficit can rise and fall, and the decoder, which walks
        the plan exactly, has the last word. The carry-over between runs is
        only bounded below, which is exact: a larger carry-over only tightens
        the later limits. Where charging is credited only down to a recharge
        floor, the carry-over is also at least the smaller of the floor and
        the deficit entering the run, as the walk never goes below that.
        """
        battery = self.battery
        if battery is None:
            return
        from ortools.sat.python import cp_model

        model, present, counted = self.model, self.present, self.counted
        runs = len(battery.idle)
        starts = [-(2**40), *battery.edges]
        ends = [*battery.edges, 2**40]
        lengths = [
            min(ends[r], battery.horizon) - max(starts[r], 0) for r in range(runs)
        ]
        self.in_run: dict[tuple[int, int], cp_model.IntVar] = {}
        """Whether a candidate arrives in a run, where it could in more than one."""
        self.occupied: dict[int, cp_model.IntVar] = {}
        """Seconds a candidate occupies: its collection and overhead, 0 if absent."""
        energy: list[list[cp_model.LinearExprT]] = [[] for _ in range(runs)]
        for k, task in enumerate(self.tasks):
            if not task.optional:
                continue
            longest = task.collection[1] + task.overhead
            occupied = self.occupied[k] = model.new_int_var(0, longest, f"occupied{k}")
            model.add(occupied == counted[k] + task.overhead * present[k])
            lo, hi = task.arrival
            possible = [r for r in range(runs) if starts[r] <= hi and lo < ends[r]]
            literals = []
            # What spills past each run's end, the seconds of the candidate
            # after it: defined whatever run the candidate is in, so its
            # domain allows an arrival after the run's end, and 0 where the
            # candidate cannot reach past the end at all. A long candidate
            # spills through several runs: the seconds in each run after the
            # one it arrives in are what spills past the run before, less
            # what spills past the run itself.
            beyond: dict[int, cp_model.IntVar] = {}
            for b in range(runs - 1):
                if hi + longest - ends[b] <= 0:
                    continue
                spill = model.new_int_var(0, hi + longest - ends[b], f"spill{k}_{b}")
                model.add_max_equality(spill, [0, self.arrival[k] + occupied - ends[b]])
                beyond[b] = spill

            def rate(r: int) -> int:
                return (task.power[0] if battery.sunlit[r] else task.power[1]) - (
                    battery.idle[r]
                )

            for r in possible:
                slew_change = (battery.slew[r] - battery.idle[r]) * task.slew_in
                changes: dict[int, cp_model.LinearExprT] = {}
                inside: cp_model.LinearExpr = (
                    occupied - beyond[r] if r in beyond else occupied
                )
                changes[r] = rate(r) * inside + slew_change * present[k]
                bound = max(abs(rate(r)), 1) * longest + abs(slew_change)
                q = r + 1
                while q - 1 in beyond:
                    past: cp_model.LinearExpr | int = beyond[q] if q in beyond else 0
                    changes[q] = rate(q) * (beyond[q - 1] - past)
                    bound += abs(rate(q)) * longest
                    q += 1
                if len(possible) == 1:
                    for q, change in changes.items():
                        energy[q].append(change)
                    continue
                literal = self.in_run[(k, r)] = model.new_bool_var(f"run{k}_{r}")
                literals.append(literal)
                if r > 0:
                    model.add(self.arrival[k] >= starts[r]).only_enforce_if(literal)
                if r < runs - 1:
                    model.add(self.arrival[k] < ends[r]).only_enforce_if(literal)
                for q, change in changes.items():
                    part = model.new_int_var(-bound, bound, f"energy{k}_{r}_{q}")
                    model.add(part == change).only_enforce_if(literal)
                    model.add(part == 0).only_enforce_if(~literal)
                    energy[q].append(part)
            if len(possible) > 1:
                model.add(sum(literals) == present[k])
        self.level: list[cp_model.IntVar] = []
        """The deficit as each run after the first starts."""
        level: cp_model.LinearExpr = cp_model.LinearExpr.constant(battery.entering)
        entering: cp_model.LinearExprT = battery.entering
        for r in range(runs):
            level = cp_model.LinearExpr.sum(
                [level, battery.idle[r] * lengths[r] + battery.fixed[r], *energy[r]]
            )
            model.add(level <= battery.limit)
            if r < runs - 1:
                carry = model.new_int_var(0, battery.limit, f"level{r + 1}")
                model.add(carry >= level)
                if battery.floor > 0:
                    if isinstance(entering, int):
                        model.add(carry >= min(entering, battery.floor))
                    else:
                        kept = model.new_int_var(0, battery.limit, f"kept{r + 1}")
                        model.add_min_equality(kept, [entering, battery.floor])
                        model.add(carry >= kept)
                self.level.append(carry)
                level = carry
                entering = carry

    def _hint_battery(self, hint: dict[int, _TaskHint]) -> None:
        """Hint the run and carry-over variables from the hinted snapshots."""
        battery = self.battery
        if battery is None:
            return
        model = self.model
        runs = len(battery.idle)
        starts = [-(2**40), *battery.edges]
        ends = [*battery.edges, 2**40]
        lengths = [
            min(ends[r], battery.horizon) - max(starts[r], 0) for r in range(runs)
        ]
        energy = [battery.idle[r] * lengths[r] + battery.fixed[r] for r in range(runs)]
        for k, task in enumerate(self.tasks):
            if not task.optional:
                continue
            run = None
            occupied = 0
            if k in hint:
                arrival = hint[k].arrival
                run = sum(1 for edge in battery.edges if edge <= arrival)
                occupied = hint[k].collection + task.overhead
                energy[run] += (battery.slew[run] - battery.idle[run]) * task.slew_in
                # The seconds in each run, from the one it arrives in through
                # every run it spills into.
                beyond = [
                    max(0, arrival + occupied - ends[q]) if q < runs - 1 else 0
                    for q in range(runs)
                ]
                for q in range(run, runs):
                    inside = (occupied if q == run else beyond[q - 1]) - beyond[q]
                    net = task.power[0] if battery.sunlit[q] else task.power[1]
                    energy[q] += (net - battery.idle[q]) * inside
            model.add_hint(self.occupied[k], occupied)
            for r in range(runs):
                literal = self.in_run.get((k, r))
                if literal is not None:
                    model.add_hint(literal, r == run)
        level = battery.entering
        for r in range(runs - 1):
            level = max(level + energy[r], min(level, battery.floor), 0)
            model.add_hint(self.level[r], min(level, battery.limit))

    def add_hint(self, hint: dict[int, _TaskHint]) -> None:
        """Hint every variable, from the hinted tasks in time order.

        The solver then starts from the hint even when its time runs out
        before it improves on it. Tasks left out of the hint are hinted absent.
        """
        model = self.model
        chain = [0, *hint, 0]
        on_chain = set(zip(chain, chain[1:]))
        model.add_hint(self.empty, len(chain) == _EMPTY_CHAIN)
        pose = 0
        poses = {}
        for k in hint:
            if self.tasks[k].inherits_attitude:
                poses[k] = pose
            else:
                pose = k
        for k, variable in self.inherited_pose.items():
            model.add_hint(variable, poses.get(k, 0))
        for (i, j), variable in self.inherited_slew.items():
            model.add_hint(variable, int(self.slews[poses.get(i, 0), j]))
        for (i, j), literal in self.arc_literals.items():
            model.add_hint(literal, (i, j) in on_chain)
        fixed_starts = {0: 0}
        free = 0
        for k, task_hint in hint.items():
            task = self.tasks[k]
            if not task.optional:
                fixed_starts[k] = free
            free = (
                task_hint.arrival + task.duration + task.overhead + task_hint.collection
            )
        for k, task in enumerate(self.tasks):
            first_step = _ceil(task.window[0], self.step) // self.step
            slew_step, arrival, collection = hint.get(
                k, (first_step, task.arrival[0], task.collection[0])
            )
            if not task.optional:
                start = fixed_starts.get(k, task.arrival[0])
                model.add_hint(self.fixed_slew_start[k], start)
                slew_step = start // self.step
            model.add_hint(self.slew_step[k], slew_step)
            model.add_hint(self.arrival[k], arrival)
            model.add_hint(self.collection[k], collection)
            if task.optional:
                model.add_hint(self.present[k], k in hint)
                model.add_hint(self.counted[k], collection if k in hint else 0)
                if k in self.collection_arrival:
                    model.add_hint(
                        self.collection_arrival[k],
                        collection * arrival if k in hint else 0,
                    )
        for visits in self.visits_of.values():
            if visits[0] not in self.due:
                continue
            due = self.tasks[visits[0]].due
            for k in visits:
                task = self.tasks[k]
                assert task.spacing is not None
                overdue = 0
                if k in hint:
                    slew_step, arrival, collection = hint[k]
                    overdue = max(0, self.step * slew_step - due)
                model.add_hint(self.due[k], due)
                model.add_hint(self.overdue[k], overdue)
                lateness = min(overdue, task.cadence)
                model.add_hint(self.lateness[k], lateness)
                if k in self.collection_lateness:
                    model.add_hint(
                        self.collection_lateness[k],
                        collection * lateness if k in hint else 0,
                    )
                next_due = arrival + collection + task.spacing if k in hint else 0
                model.add_hint(self.next_due[k], next_due)
                due = max(due, next_due)
        # The hinted snapshots use allocated time in time order, as decoding does.
        left = dict(self.allocated_left)
        for k in sorted(hint, key=lambda k: hint[k].arrival):
            _, arrival, collection = hint[k]
            for n, span in enumerate(self.tasks[k].spans):
                taken = 0
                if span.arrival[0] <= arrival <= span.arrival[1]:
                    taken = int(min(collection, left.get(span.key, 0.0)))
                    left[span.key] = left.get(span.key, 0.0) - taken
                model.add_hint(self.in_span[(k, n)], taken > 0)
                model.add_hint(self.span_seconds[(k, n)], taken)
        for (k, n), within in self.in_span.items():
            if k not in hint:
                model.add_hint(within, False)
                model.add_hint(self.span_seconds[(k, n)], 0)
        for recorder, (in_segment, carry) in zip(
            self.recorders, self.recorder_variables, strict=True
        ):
            self._hint_recorder(hint, recorder, in_segment, carry)
        self._hint_battery(hint)
        hint_delivered_shares(self, hint)
        self._complete_hint()

    def _complete_hint(self) -> None:
        """Extend the hint to every variable of the model.

        The hint above names the snapshots and most of what follows from
        them, but not every auxiliary variable. A solver given a partial
        hint has to search for the rest, and a short chunk search can end
        before it has rebuilt the hinted plan at all. With the hinted
        variables fixed, the rest follow by propagation in a few
        milliseconds, and the whole solution replaces the hint. A hint the
        model does not accept is left as it is.
        """
        from ortools.sat.python import cp_model

        solver = cp_model.CpSolver()
        solver.parameters.fix_variables_to_their_hinted_value = True
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = _HINT_COMPLETION_SECONDS
        status = solver.solve(self.model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return
        model = self.model
        model.clear_hints()  # type: ignore[no-untyped-call]
        for index, value in enumerate(solver.response_proto.solution):
            model.add_hint(model.get_int_var_from_proto_index(index), value)

    def _hint_recorder(
        self,
        hint: dict[int, _TaskHint],
        recorder: _ChunkRecorder,
        in_segment: dict[tuple[int, int], cp_model.IntVar],
        carry_vars: list[cp_model.IntVar],
    ) -> None:
        """Hint the segment and carry-over variables from the hinted snapshots."""
        model = self.model
        segments = len(recorder.accrual)
        volume = list(recorder.fixed)
        for k, task in enumerate(self.tasks):
            data = task.data if recorder.data is None else recorder.data[k]
            if not task.optional or data == (0, 0):
                continue
            segment = None
            if k in hint:
                begins = hint[k].arrival + task.setup
                segment = sum(1 for edge in recorder.edges if edge <= begins)
                per_second, fixed = data
                volume[segment] += per_second * hint[k].collection + fixed
            for s in range(segments):
                literal = in_segment.get((k, s))
                if literal is not None:
                    model.add_hint(literal, s == segment)
        level = recorder.entering
        for s in range(segments):
            if s > 0:
                carry = max(
                    0, level + recorder.removal_accrual[s] - recorder.removal[s]
                )
                model.add_hint(carry_vars[s - 1], carry)
                level = carry
            level += recorder.accrual[s] + volume[s]

    def solve(
        self,
        time_limit: float,
        workers: int,
        seed: int,
        origin_time: float,
        deterministic_time: float | None = None,
    ) -> tuple[str, str, list[_Snapshot] | None]:
        """Solve, returning CP-SAT's status, what ended its search (see
        :func:`search_ending`) and the chosen snapshots in order.

        The search ends at ``time_limit`` seconds of wall-clock time, or at
        ``deterministic_time`` units of CP-SAT's deterministic time when
        given, whichever comes first. A model CP-SAT finds invalid is one
        the scheduler built wrong, not a search that ran out of time, and
        raises. The snapshots are None if the solver found no solution in
        time. A
        snapshot whose collection counts against allocated time is released
        (``origin_time`` plus its seconds from the origin) no earlier than its
        slew start, nor than the first arrival in the span: the model's slew
        may start early and wait at the target, but decoding collects as soon
        as the slew ends, and would collect before the span.
        """
        solver, status_name, ended = self._search(
            time_limit, workers, seed, deterministic_time
        )
        if status_name not in ("OPTIMAL", "FEASIBLE"):
            return status_name, ended, None
        return status_name, ended, self._chosen_snapshots(solver, origin_time)

    def _search(
        self,
        time_limit: float,
        workers: int,
        seed: int,
        deterministic_time: float | None,
    ) -> tuple[cp_model.CpSolver, str, str]:
        """Run CP-SAT, or reuse the response of an equal model already
        searched, returning the solver, its status and what ended it."""
        from ortools.sat.python import cp_model

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        if deterministic_time is not None:
            solver.parameters.max_deterministic_time = deterministic_time
        solver.parameters.num_workers = workers
        # CP-SAT's seed is a signed 32-bit integer; the search's seed, like
        # Python's, can be any integer.
        solver.parameters.random_seed = seed % _SEED_RANGE
        # Presolve can take longer than a short time limit leaves a chunk, and
        # the search does better with the time.
        solver.parameters.cp_model_presolve = False
        # Resolve route-dependent share fractions by propagation, preserving
        # the short chunk budget for the feasible hint and subsequent search.
        solver.parameters.linearization_level = (
            0 if self.delivered_variables is not None else 2
        )
        if workers == 1:
            # A single worker runs one tree search and none of the
            # neighbourhood searches that a multi-worker portfolio adds.
            # Branch on each variable's value in the best solution so far,
            # which keeps the tree search near the incumbent.
            solver.parameters.exploit_best_solution = True
            if self.delivered_variables is None:
                # Without delivered-share variables the tree search seldom
                # improves on the hint within a chunk's budget. Spend the
                # budget on large-neighbourhood searches around the incumbent
                # instead; interleaving runs them in turn on the one worker,
                # in a fixed order, so the search still repeats exactly.
                solver.parameters.interleave_search = True
                solver.parameters.use_lns_only = True
        cache = (
            self.solve_cache
            if workers == 1 and deterministic_time is not None
            else None
        )
        cached = None
        probe = None
        if cache is not None:
            cached, probe = cache.find(self.model, str(solver.parameters))
        if cached is not None:
            return cached.solver, cached.status, "reused"
        status = solver.solve(self.model)
        status_name = solver.status_name(status)
        if status == cp_model.MODEL_INVALID:
            raise ValueError(
                f"CP-SAT found the chunk's model invalid: {solver.solution_info()}"
            )
        ended = search_ending(
            status_name,
            float(solver.wall_time),
            time_limit,
            float(solver.deterministic_time),
            deterministic_time,
        )
        # Only a search that would end the same way again is worth keeping.
        repeatable = ended == "deterministic budget" or status_name in (
            "OPTIMAL",
            "INFEASIBLE",
        )
        if cache is not None and probe is not None and repeatable:
            cache.remember(probe, self.model, solver, status_name)
        return solver, status_name, ended

    def _chosen_snapshots(
        self, solver: cp_model.CpSolver, origin_time: float
    ) -> list[_Snapshot]:
        """The snapshots present in the solver's solution, in arrival order."""
        chosen = sorted(
            (solver.value(self.arrival[k]), k)
            for k, task in enumerate(self.tasks)
            if task.optional and solver.boolean_value(self.present[k])
        )
        snapshots = []
        for _, k in chosen:
            obsid = self.tasks[k].obsid
            assert obsid is not None
            seconds = float(solver.value(self.collection[k]))
            release = None
            for n, span in enumerate(self.tasks[k].spans):
                if solver.value(self.span_seconds[(k, n)]) > 0:
                    slew = self.step * solver.value(self.slew_step[k])
                    release = origin_time + max(slew, _ceil(span.arrival[0], self.step))
            snapshots.append(
                _Snapshot(
                    obsid=obsid,
                    seconds=seconds,
                    release=release,
                    visit=self.tasks[k].visit,
                )
            )
        return snapshots


LIMIT_REACHED_FRACTION = 0.95
"""The fraction of a limit a search's time must reach to count as ended by it."""


def search_ending(
    status: str,
    wall_seconds: float,
    time_limit: float,
    deterministic_seconds: float,
    deterministic_time: float | None,
) -> str:
    """What ended a chunk's search: ``"optimal"`` where the solver proved its
    answer, ``"deterministic budget"`` where that budget was reached,
    ``"wall clock"`` where the wall-clock limit was, else ``"solver"`` for a
    search the solver ended itself, as for an infeasible model.

    Limit endings are inferred from the counters. An unfinished search near
    both limits is conservatively wall-limited, so a possible load-dependent
    stop is not reported as deterministic. Completed proofs take precedence.
    """
    if status == "OPTIMAL":
        return "optimal"
    if status == "INFEASIBLE":
        return "solver"
    if wall_seconds >= LIMIT_REACHED_FRACTION * time_limit:
        return "wall clock"
    if (
        deterministic_time is not None
        and deterministic_seconds >= LIMIT_REACHED_FRACTION * deterministic_time
    ):
        return "deterministic budget"
    return "solver"


class CpSatScheduler(LocalSearchScheduler):
    """Plan chunk by chunk with CP-SAT, decoding each chunk exactly.

    1. The priority-first plan is built. Its snapshots in each chunk are
       the solver's starting hint.
    2. The horizon is split into ``chunk`` lengths. For each, CP-SAT chooses
       snapshots and their order within its share of ``solver_time_limit``,
       leaving room and exposure for the plan after the chunk, as the chunks
       before it left it, to follow unchanged. Empty time before that continuation
       permits up to one chunk of lookahead, so a flexible visit can move
       after a closing window. The order is decoded with the scheduler's
       exact checks and kept if the whole plan scores at least as well as
       with the snapshots the chunk had; otherwise, or if the solver finds no
       solution in time, those are kept instead.
    3. Any remaining ``time_limit`` is spent improving the result by local
       search (see :class:`~conops.schedulers.LocalSearchScheduler`).

    With ``local_search_first`` the local search of step 3 runs before the
    chunks of step 2 instead, from the priority-first plan, and the chunks
    are solved from its result.

    The plan returned is never worse than the priority-first plan;
    :attr:`solver_chunks_used` shows where the solver improved on it,
    :attr:`solver_statuses` CP-SAT's status for each chunk and
    :attr:`solver_limits` what ended each chunk's search. A chunk model
    CP-SAT finds invalid raises a ``ValueError``. Takes
    the arguments of :class:`~conops.schedulers.LocalSearchScheduler`
    (``time_limit`` defaults to 0, so no local search), plus:

    Args:
        solver_time_limit: Seconds CP-SAT may search, shared across chunks.
        solver_deterministic_time: Units of CP-SAT's deterministic time the
            search may take, shared across chunks, so the search ends at the
            same point every run whatever the machine's speed; the wall-clock
            limit still applies. Set it, with ``workers`` 1 and ``seed``, for
            runs that repeat exactly.
        chunk: Spacing of the horizon's solve boundaries (an hour and a half
            by default). Each model may use up to one further chunk of empty
            time before the incumbent tail.
        workers: CP-SAT search workers.
        max_candidates: Candidate snapshots in a chunk's model at most, those
            of the priority-first plan first, then in priority order. A
            chunk's model grows with the square of its candidates, and a
            search of a few seconds improves a small model more than a large
            one; raise it together with ``solver_time_limit``.
        local_search_first: Run the local search, for ``time_limit`` seconds
            or ``max_iterations`` changes, before the chunks are solved, not
            after. The chunks then start from the searched plan, which is
            their hint and the plan they have to match or beat.
    """

    scheduler_name = "cp_sat"

    def __init__(
        self,
        config: MissionConfig,
        targets: Sequence[Pointing],
        begin: datetime,
        end: datetime,
        *,
        solver_time_limit: float = 20.0,
        solver_deterministic_time: float | None = None,
        chunk: timedelta = timedelta(hours=1.5),
        workers: int = 8,
        max_candidates: int = 40,
        time_limit: float = 0.0,
        local_search_first: bool = False,
        **options: object,
    ) -> None:
        super().__init__(
            config,
            targets,
            begin,
            end,
            time_limit=time_limit,
            **options,  # type: ignore[arg-type]
        )
        if solver_time_limit <= 0 or chunk <= timedelta(0):
            raise ValueError("solver_time_limit and chunk must be positive")
        if workers < 1 or max_candidates < 1:
            raise ValueError("workers and max_candidates must be positive")
        if solver_deterministic_time is not None and solver_deterministic_time <= 0:
            raise ValueError("solver_deterministic_time must be positive")
        self.solver_time_limit = solver_time_limit
        self.solver_deterministic_time = solver_deterministic_time
        self._deterministic_per_chunk: float | None = None
        self.chunk = chunk
        self.workers = workers
        self.max_candidates = max_candidates
        self.local_search_first = local_search_first
        self.solver_statuses: list[str] = []
        """CP-SAT's final status for each chunk, such as OPTIMAL or FEASIBLE."""
        self.solver_limits: list[str] = []
        """What ended each chunk's search, or ``reused`` for a cached response."""
        self.solver_search_statuses: list[str] = []
        """Every actual chunk search's status across this schedule's passes."""
        self.solver_search_limits: list[str] = []
        """What ended each corresponding search, including earlier passes."""
        self.solver_chunks_used: list[bool] = []
        """For each chunk, whether the solver's snapshots were kept; if not,
        the priority-first plan's were, as they scored better."""
        self.solver_score: float | None = None
        """Objective of the solver's plan after exact decoding."""
        self.solver_seconds = 0.0
        """Wall-clock time spent building, solving and decoding chunks."""
        self._solve_cache = _ChunkSolveCache()
        self._intermediate_solve_cache = _ChunkSolveCache()

    @property
    def solver_reused_chunks(self) -> int:
        """Responses reused across this schedule's momentum passes, not searches."""
        return self._solve_cache.hits + self._intermediate_solve_cache.hits

    def schedule(self) -> Plan:
        """Build the priority-first plan, solve chunk by chunk, and optionally
        polish, within the wheels' momentum where the configuration tracks it."""
        self.search_iterations.clear()
        self.search_limits.clear()
        self.solver_search_statuses.clear()
        self.solver_search_limits.clear()
        self._solve_cache = _ChunkSolveCache()
        self._intermediate_solve_cache = _ChunkSolveCache()
        self._window_repaired = False
        self._recovered_window = None
        plan = self._plan_within_momentum(self._plan_once)
        plan = self._refine_settled_plan(plan)
        return self._augment_selected_plan(plan)

    def _plan_once(self) -> Plan:
        start = self._start_from_priority_plan()
        if self.local_search_first:
            # The search's result is the plan the chunks start from.
            start = self._search(self._repair_window(start))
        started_at = self._objective(start.final)
        began = time.perf_counter()
        solved = self._solve(start)
        self.solver_seconds = time.perf_counter() - began
        self.solver_score = self._objective(solved.final)
        candidate = solved if self.solver_score >= started_at else start
        candidate = self._repair_window(candidate)
        if not self.local_search_first:
            candidate = self._search(candidate)
        best = self._best = candidate
        return self._finish_best(best)

    # ── Chunks ───────────────────────────────────────────────────────────

    def _solve(self, start: _Decoded) -> _Decoded:
        """Solve and decode each chunk in turn.

        Each chunk is solved against the plan as it then stands: the start
        plan with the snapshots of the chunks already kept, every snapshot
        released where the decoder placed it. A chunk that places more
        science than the start plan had therefore moves the bounds of the
        chunks after it with the plan.
        """
        _require_ortools()
        chunk = self.chunk.total_seconds()
        windows: list[tuple[float, float]] = []
        chunk_end = self.ctx.ustart
        while chunk_end < self.ctx.uend:
            chunk_begin, chunk_end = chunk_end, min(chunk_end + chunk, self.ctx.uend)
            windows.append((chunk_begin, chunk_end))
        chunks = max(1, len(windows))
        per_chunk = self.solver_time_limit / chunks
        self._deterministic_per_chunk = (
            None
            if self.solver_deterministic_time is None
            else self.solver_deterministic_time / chunks
        )
        self.solver_statuses = []
        self.solver_limits = []
        self.solver_chunks_used = []

        # Every snapshot is released where the start plan placed it, so the
        # snapshots of a chunk are those released in it, and the plan after a
        # chunk stays in place while the chunk is solved.
        current = self._normalized_placements(start)
        if self._objective(current.final) < self._objective(start.final):
            current = start
        for chunk_begin, chunk_end in windows:
            if self._resume_from is not None and chunk_end <= self._resume_from:
                # A pass planning on from a dump keeps the science before it.
                continue
            current, used = self._solve_window(
                current, chunk_begin, chunk_end, per_chunk
            )
            self.solver_chunks_used.append(used)
        return current

    def _solve_window(
        self, current: _Decoded, begin: float, end: float, per_chunk: float
    ) -> tuple[_Decoded, bool]:
        """Solve the snapshots of ``current`` released in ``[begin, end)`` again.

        The snapshots released before ``begin`` and their decoded states are
        kept. The model starts from the state after them, places snapshots up
        to the release of the first snapshot after ``end``, and leaves the
        snapshots after ``end`` their exposure. The solver's snapshots followed
        by those are decoded exactly and replace the chunk's snapshots only if
        the whole plan then scores at least as well, so the result is never
        worse than ``current``. Returns the plan and whether the solver's
        snapshots were kept.
        """
        sequence = current.sequence
        if any(snapshot.release is None for snapshot in sequence):
            return current, False
        first = sum(1 for s in sequence if s.release is not None and s.release < begin)
        last = sum(1 for s in sequence if s.release is not None and s.release < end)
        state = current.states[first]
        later = sequence[last:]
        hints = [
            block
            for block in current.final.timeline
            if int(block.entry.obsid) in self._by_obsid and block.slew is not None
        ]
        budget = dict(state.remaining)
        for snapshot in later:
            budget[snapshot.obsid] -= snapshot.seconds
        finish = later[0].release if later else None
        solved = self._solve_chunk(
            state,
            end,
            hints,
            per_chunk,
            budget,
            finish if finish is not None else self.ctx.uend,
            _Decoded.model_construct(sequence=later, states=current.states[last:]),
        )
        if solved is None:
            return current, False
        # The chunk may take the short end of an exposure whose rest
        # the plan collects after it; the decoder meets it first.
        solved = [
            snapshot.model_copy(update={"remainder": True})
            if self._below_minimum(self._by_obsid[snapshot.obsid], snapshot.seconds)
            else snapshot
            for snapshot in solved
        ]
        tail = [*solved, *later]
        states = [*current.states[:first], *self._decoded_states(state, tail)]
        owed = states[-1].owed
        if owed:
            # A remainder shorter than the minimum is valid only if a full
            # snapshot of its request follows. Where decoding did not place
            # that snapshot, decode again without the remainder, so that one
            # request does not discard the rest of the chunk's result.
            tail = [
                snapshot
                for snapshot in tail
                if not (snapshot.remainder and snapshot.obsid in owed)
            ]
            states = [*current.states[:first], *self._decoded_states(state, tail)]
        candidate = _Decoded.model_construct(
            sequence=[*sequence[:first], *tail], states=states
        )
        unchanged = self._objective(current.final)
        if not self._improves(
            self._objective(candidate.final),
            candidate.final.timeline,
            unchanged,
            current.final.timeline,
            accept_equal_timing=True,
        ):
            return current, False
        # Release the kept snapshots where they were placed, for the chunks
        # still to solve.
        normalized = self._normalized_placements(candidate)
        if self._objective(normalized.final) < unchanged:
            return current, False
        return normalized, True

    def _decoded_states(
        self, state: _State, sequence: Sequence[_Snapshot]
    ) -> list[_State]:
        """The states of decoding ``sequence`` from ``state``: ``state``
        first, then one after each snapshot."""
        states = [state]
        for snapshot in sequence:
            states.append(self._step(states[-1], snapshot))
        return states

    def _chunk_origin(self, state: _State) -> tuple[float, Attitude]:
        """Return when and from which attitude the next snapshot can start."""
        if state.cursor > 0:
            last = state.timeline[state.cursor - 1]
            return self.ctx.ceil_step(last.end), last.attitude_out
        if self._origin is not None:
            return self._origin.end, self._origin.attitude_out
        return self.ctx.ustart, self.ctx.initial_attitude(self.ctx.ustart)

    def _solve_chunk(
        self,
        state: _State,
        chunk_end: float,
        hints: Sequence[_Block],
        time_limit: float,
        budget: dict[int, float],
        finish: float,
        continuation: _Decoded | None = None,
    ) -> list[_Snapshot] | None:
        """Choose snapshots in a chunk and its bounded empty-time lookahead.

        ``budget`` is the most exposure the chunk may collect for each request,
        every snapshot ends by ``finish``. ``continuation`` is the incumbent
        after the chunk, decoded from the current state, whose data and energy
        must also fit. Returns None if the solver found no solution in time.
        """
        origin_time, origin_attitude = self._chunk_origin(state)
        if origin_time >= chunk_end:
            return []
        # A flexible visit can move into otherwise empty time after this
        # chunk, making room for a visit whose visibility closes first. Look
        # ahead by at most one chunk, stopping before the unchanged tail.
        # Exact whole-horizon decoding still decides whether to keep it.
        search_end = min(finish, chunk_end + self.chunk.total_seconds())
        planned = self._planned_in_chunk(hints, origin_time, chunk_end)
        tasks = [
            _Task(None, (origin_attitude, origin_attitude), (0, 0)),
            *self._pass_tasks(state, origin_time, search_end),
            *self._candidates(
                state,
                budget,
                origin_time,
                search_end,
                finish,
                planned,
                self._next_visits(continuation),
            ),
        ]
        if not any(task.optional for task in tasks):
            return []

        slews = self._slews(tasks, origin_time)
        for k, task in enumerate(tasks):
            if task.optional:
                # The shortest slew in: the model errs on the side of letting
                # the solver try, and the decoder, which is exact, decides.
                others = [int(x) for i, x in enumerate(slews[:, k]) if i != k]
                task.slew_in = min(others) if others else 0
        chunk_seconds = int(round(search_end - origin_time))
        recorder = [
            self._chunk_recorder(
                state, continuation, origin_time, ledger, offset, tasks
            )
            for _, ledger, offset in self._ledger.members
            if ledger.active
        ]
        battery = (
            self._chunk_battery(state, continuation, origin_time, tasks)
            if self._battery.active
            else None
        )
        chunk = _ChunkModel(
            tasks,
            slews,
            self.ctx.step_size,
            chunk_seconds,
            budget,
            recorder,
            battery,
            state.allocated_left,
            self._category_caps(tasks, state),
            delivered_history=(
                state.programs
                if any(
                    task.science.allocated_share is not None and task.science.weight > 0
                    for task in tasks
                )
                else None
            ),
        )
        chunk.add_hint(
            self._hint(tasks, planned, origin_time, slews, budget, chunk_seconds)
        )
        # Dumps can leave intermediate chunks unchanged too. The cache checks
        # the complete current model and solver parameters, including hints
        # and downstream resource reservations; it never reuses a timeline.
        # Decode the response against the current tasks and physical state.
        # Keep final responses in their existing store: many intermediate
        # models must not evict a final model that the prior cache retained.
        chunk.solve_cache = (
            self._solve_cache
            if chunk_end == self.ctx.uend
            else self._intermediate_solve_cache
        )
        status, ended, snapshots = chunk.solve(
            time_limit,
            self.workers,
            self.seed,
            origin_time,
            self._deterministic_per_chunk,
        )
        self.solver_statuses.append(status)
        self.solver_limits.append(ended)
        if ended != "reused":
            self.solver_search_statuses.append(status)
            self.solver_search_limits.append(ended)
        return snapshots

    def _next_visits(self, continuation: _Decoded | None) -> dict[int, float]:
        """The release of the first snapshot of each request with a cadence
        in the plan kept after the chunk."""
        first: dict[int, float] = {}
        if continuation is None:
            return first
        for snapshot in continuation.sequence:
            if (
                snapshot.release is not None
                and snapshot.obsid not in first
                and self._by_obsid[snapshot.obsid].cadence is not None
            ):
                first[snapshot.obsid] = snapshot.release
        return first

    def _chunk_recorder(
        self,
        state: _State,
        continuation: _Decoded | None,
        origin_time: float,
        ledger: RecorderLedger,
        offset: int,
        tasks: Sequence[_Task],
    ) -> _ChunkRecorder:
        """The recorder from the chunk's segment to the end of the horizon.

        What is already planned counts as fixed: the science placed before the
        chunk, locked entries, and the decoded incumbent after the chunk.
        The continuation's ledger delta includes actual collection intervals,
        sequence calibration data and any reconnected contact ingress; its
        prefix is subtracted so the chunk's old snapshots are not counted.
        """
        volumes = list(state.volumes[offset : offset + ledger.segments])
        if continuation is not None:
            before = continuation.states[0].volumes
            after = continuation.final.volumes
            for segment in range(ledger.segments):
                index = offset + segment
                extra = combine_amounts(after[index], before[index], -1.0)
                volumes[segment] = combine_amounts(volumes[segment], extra)
        first = ledger.segment(origin_time)
        entering = ledger.level_at(volumes, origin_time)
        accrual, fixed, removal = ledger.model_vectors(volumes, origin_time)
        limit = ledger.limit
        assert limit is not None
        # Round production up and credits down in the coarse chunk model.
        # Decoding checks every candidate's concurrent production and downlink
        # against the exact ledger before keeping it.
        return _ChunkRecorder(
            edges=[
                int(round(bound - origin_time))
                for bound in ledger.bounds[first + 1 : -1]
            ],
            entering=_kb_up(entering),
            accrual=[_kb_up(x) for x in accrual],
            fixed=[_kb_up(x) for x in fixed],
            removal=[_kb_down(x) for x in removal],
            removal_accrual=[_kb_up(x) for x in ledger.removal_accrual[first:]],
            limit=_kb_down(limit) - 1,
            data=[
                self._candidate_store_data(ledger, self._by_obsid[task.key[0]].target)
                if task.key is not None
                else (0, 0)
                for task in tasks
            ],
        )

    # ── Tasks ────────────────────────────────────────────────────────────

    def _chunk_battery(
        self,
        state: _State,
        continuation: _Decoded | None,
        origin_time: float,
        tasks: Sequence[_Task],
    ) -> _ChunkBattery:
        """The battery from the chunk's run to the end of the horizon.

        What is already planned counts as fixed, relative to each run's idle
        power, exactly as the ledger counts it: the passes after the cursor
        and the decoded incumbent's science after the chunk.
        """
        ledger = self._battery
        limit = ledger.limit
        assert limit is not None
        bounds = [ledger.bounds[0]]
        sunlit = []
        for stretch in ledger.stretches:
            if stretch.begin > bounds[-1]:
                bounds.append(stretch.begin)
                sunlit.append(False)
            bounds.append(stretch.end)
            sunlit.append(True)
        if bounds[-1] < ledger.bounds[-1]:
            bounds.append(ledger.bounds[-1])
            sunlit.append(False)
        else:
            bounds.pop()
        # Runs from the one the chunk starts in.
        first = max(0, sum(1 for b in bounds[1:] if b <= origin_time))
        edges = [int(round(b - origin_time)) for b in bounds[first + 1 :]]
        sunlit = sunlit[first:]
        runs = len(sunlit)
        starts = [0, *edges]
        idle = []
        slew = []
        for r in range(runs):
            at = origin_time + starts[r]
            eclipse = not sunlit[r]
            idle_watts = int(np.ceil(ledger._watts(ACSMode.IDLE, eclipse)))
            lit = ledger.stretch_at(at) if sunlit[r] else None
            if lit is not None and lit.attitude is not None:
                charging = lit.charge[lit.charge > 0.0]
                if len(charging):
                    idle_watts = -int(np.floor(charging.mean()))
            idle.append(idle_watts)
            slew.append(int(np.ceil(ledger._watts(ACSMode.SLEWING, eclipse))))

        def run_of(utime: float) -> int:
            return min(
                sum(1 for edge in edges if origin_time + edge <= utime), runs - 1
            )

        # What is already planned, exactly as the ledger counts it, step by
        # step in the run of each step, relative to the run's idle power: the
        # passes after the cursor, and the decoded incumbent after the chunk,
        # which the chunk must leave room for.
        fixed = [0] * runs
        step_size = self.ctx.step_size
        groups = [
            ([b for b in state.timeline[state.cursor :] if b.is_pass], state.energy)
        ]
        if continuation is not None:
            groups.append(
                (
                    [
                        after.timeline[after.cursor - 1]
                        for before, after in pairwise(continuation.states)
                        if after.cursor > before.cursor
                    ],
                    continuation.final.energy,
                )
            )
        # Fixed passes keep the current prefix's drive history. Later science
        # uses its decoded continuation; skipped snapshots add no block/energy.
        for blocks, energy in groups:
            if not blocks:
                continue
            counted = ledger.walk_deltas(energy)
            for block in blocks:
                addition = self._block_addition(block)
                steps = ledger.steps(addition.begin, addition.end)
                for utime, delta in zip(steps, counted.get(addition, addition.deltas)):
                    if utime < origin_time:
                        continue
                    r = run_of(float(utime))
                    fixed[r] += int(np.ceil(delta * 3600.0)) - idle[r] * step_size
        entering = ledger.level_at(state.energy, origin_time) * 3600.0
        return _ChunkBattery(
            edges=edges,
            sunlit=sunlit,
            entering=int(np.ceil(entering)),
            idle=idle,
            slew=slew,
            fixed=fixed,
            limit=int(np.floor(limit * 3600.0)),
            floor=int(np.ceil(ledger.recharge_floor * 3600.0)),
            horizon=int(round(ledger.bounds[-1] - origin_time)),
        )

    def _candidate_power(self, target: Pointing, when: float) -> tuple[int, int]:
        """Net watts a snapshot of ``target`` draws in sunlight, at the
        power-optimal roll for ``when``, and in eclipse; draws rounded up and
        generation down."""
        ledger = self._battery
        if not ledger.active:
            return (0, 0)
        attitude = target.target_body_attitude(
            self.ctx.instrument_roll(target, when), at=when
        )
        # The grid ascends, so the first sunlit step at or after ``when`` is
        # looked for from the first step at or after it.
        grid = ledger.grid
        first = int(np.searchsorted(grid, when, side="left"))
        lit = next(
            (float(s) for s in grid[first:] if not ledger.in_eclipse(float(s))),
            None,
        )
        generation = 0.0 if lit is None else ledger.generation_watts(attitude, lit)
        modes = target.effective_instrument_modes()
        sunlit = int(
            np.ceil(ledger._watts(ACSMode.SCIENCE, False, modes)) - np.floor(generation)
        )
        eclipse = int(np.ceil(ledger._watts(ACSMode.SCIENCE, True, modes)))
        return (sunlit, eclipse)

    def _pass_tasks(
        self, state: _State, origin_time: float, chunk_end: float
    ) -> list[_Task]:
        """Passes after the cursor that a chunk's snapshots must leave room for."""
        # A snapshot's slew starts in the chunk, so it ends at most a slew,
        # its setup and cleanup, and its longest collection after the chunk.
        reach = (
            chunk_end
            + Slew.duration_upper_bound(self.config.spacecraft_bus.attitude_control)
            + self.ctx.setup_seconds
            + self.ctx.post_collection_seconds
            + max(
                (float(r.target.ss_max) for r in self._by_obsid.values()),
                default=0.0,
            )
        )
        tasks = []
        for block in state.timeline[state.cursor :]:
            if block.ready >= reach:
                break
            ready = int(round(block.ready - origin_time))
            end = int(round(block.end - origin_time))
            if ready < 0:
                continue
            tasks.append(
                _Task(
                    None,
                    (block.attitude_in, block.attitude_out),
                    (ready, ready),
                    duration=max(0, end - ready),
                    inherits_attitude=block.follows,
                    science=self._fixed_science(block, origin_time),
                )
            )
        return tasks

    def _fixed_science(self, block: _Block, origin_time: float) -> NodeScience:
        """Science a retained block delivers before the next native decision."""
        if block.is_fixed:
            return NodeScience()
        seconds = sum(
            entry.collection_seconds_between(
                max(origin_time, self.ctx.ustart), block.end
            )
            for entry in block.steps or [block.entry]
            if not entry.calibration
        )
        if seconds <= 0:
            return NodeScience()
        category = self.config.observation_categories.get_category(
            int(block.entry.obsid)
        )
        return NodeScience(program=category.program_name, fixed_seconds=seconds)

    def _planned_in_chunk(
        self, hints: Sequence[_Block], origin_time: float, chunk_end: float
    ) -> dict[WindowKey, list[_PlannedSnapshot]]:
        """The priority-first plan's snapshots in the chunk, by request and window.

        A snapshot belongs to the chunk its slew starts in, as when the
        priority-first plan's snapshots are compared chunk by chunk. A long
        exposure can take several snapshots in one window; they are listed in
        time order.
        """
        planned: dict[WindowKey, list[_PlannedSnapshot]] = {}
        for block in hints:
            assert block.slew is not None
            if not origin_time <= float(block.slew.slewstart) < chunk_end:
                continue
            arrival = float(block.slew.slewend)
            entry = block.entry
            obsid = int(entry.obsid)
            seconds = float(entry.collection_end or 0.0) - float(
                entry.collection_begin or 0.0
            )
            for w0, w1 in self._by_obsid[obsid].windows:
                if w0 <= arrival < w1:
                    planned.setdefault((obsid, w0), []).append(
                        _PlannedSnapshot(arrival, seconds, entry.visit)
                    )
                    break
        return planned

    def _category_caps(
        self, tasks: Sequence[_Task], state: _State
    ) -> list[tuple[int, list[int]]]:
        """For each category with a time budget among the chunk's candidates:
        the seconds left of it, with what ``state`` has collected and
        planned, and the candidates' indices."""
        members: dict[str, list[int]] = {}
        budgets: dict[str, float] = {}
        for k, task in enumerate(tasks):
            if task.obsid is None:
                continue
            category = self._by_obsid[task.obsid].category
            if category.time_budget_seconds is None:
                continue
            members.setdefault(category.name, []).append(k)
            budgets[category.name] = category.time_budget_seconds
        return [
            (
                int(
                    np.floor(max(0.0, budgets[name] - state.categories.get(name, 0.0)))
                ),
                indices,
            )
            for name, indices in members.items()
        ]

    def _candidates(
        self,
        state: _State,
        budget: dict[int, float],
        origin_time: float,
        chunk_end: float,
        finish: float,
        planned: dict[WindowKey, list[_PlannedSnapshot]],
        next_visits: Mapping[int, float] | None = None,
    ) -> list[_Task]:
        """Candidate snapshots of each request in each window open during the chunk.

        ``next_visits`` gives, for a request with a cadence, the release of its
        next visit in the plan kept after the chunk.

        Candidates in windows the priority-first plan used come first, then the
        rest, each in priority order, up to ``max_candidates``. Resolve each
        visit's own science pose and visibility before building its tasks.
        """
        ctx = self.ctx
        shares = program_shares(state.programs) if self._deficit_weight else {}
        ranked = sorted(
            self._by_obsid.values(), key=lambda r: r.merit.value, reverse=True
        )
        candidates: list[tuple[int, int, _Task]] = []
        for rank, request in enumerate(ranked):
            target = request.target
            obsid = int(target.obsid)
            timing = ctx.timing_for(obsid)
            setup = float(timing.setup_seconds)
            overhead = int(np.ceil(timing.total_seconds))
            remaining = budget[obsid]
            shortest, longest = self._collection_bounds(request, remaining)
            if longest < shortest:
                continue
            # The remainder of the exposure may be shorter than the minimum
            # once another snapshot is placed, as in the other planners, so
            # the model can hold a plan that ends an exposure with one.
            least = self._remainder_bound(request, shortest)
            slews_from, opens = self._opens(request, state, origin_time)
            spacing = cadence = None
            if request.cadence is not None:
                spacing = int(np.ceil(setup + request.cadence))
                cadence = int(np.ceil(request.cadence))
            slots = self._visit_slots(request, state, origin_time, opens, setup)
            pointings = {visit: target.visit_pointing(visit) for _, _, visit in slots}
            visible = {
                visit: (
                    ctx.visibility_windows(pointing)
                    if visit is not None
                    else request.windows
                )
                for visit, pointing in pointings.items()
            }
            windows = sorted({window for spans in visible.values() for window in spans})
            for w0, w1 in windows:
                if w0 >= chunk_end:
                    continue
                window_key = (obsid, w0)
                copy = 0
                for slot_opens, slot_deadline, visit in slots:
                    if (w0, w1) not in visible[visit]:
                        continue
                    pointing = pointings[visit]
                    if w1 <= slot_opens:
                        continue
                    window = (
                        int(np.ceil(max(w0, slews_from) - origin_time)),
                        int(np.floor(min(w1, ctx.uend, finish) - origin_time)),
                    )
                    # The slew may start before the earliest start, which
                    # bounds only the arrival.
                    earliest = int(np.ceil(max(w0, slot_opens) - origin_time))
                    # The slew must start in the chunk (see _ChunkModel); the
                    # snapshot may arrive after it ends.
                    floor = shortest if visit is not None else least
                    latest = window[1] - overhead - floor
                    if slot_deadline is not None:
                        latest = min(latest, int(slot_deadline - origin_time - setup))
                    if latest < earliest or window[0] >= chunk_end - origin_time:
                        continue
                    when = max(w0, origin_time)
                    attitudes = self._candidate_attitudes(pointing, when)
                    task_overhead = overhead + self._sequence_overhead(pointing)
                    bounds = (
                        (slot_opens + setup, slot_deadline)
                        if visit is not None
                        else (target.earliest_start, target.deadline)
                    )
                    rate, earliness, offset, late = self._candidate_value(
                        request, shares, origin_time, bounds
                    )
                    discount_earliness, discount_offset, discount_late = (
                        self._candidate_discounts(request, origin_time, bounds)
                    )
                    urgency = self._candidate_urgency(
                        request,
                        origin_time,
                        chunk_end,
                        bounds,
                        (w0, w1),
                        visit,
                        longest,
                        latest,
                        cadence or 0,
                    )
                    # Allocated time is worth allocation_bonus more, beyond the rate.
                    spans = self._spans(
                        state,
                        obsid,
                        origin_time,
                        (earliest, latest),
                        (self._allocated_factor - 1.0) * rate,
                    )
                    data = self._candidate_data(pointing)
                    power = self._candidate_power(pointing, when)
                    if visit is not None:
                        # One visit per window.
                        copies = 1
                    else:
                        # As many snapshots as the exposure needs and the
                        # window holds.
                        copies = min(
                            int(np.ceil(remaining / longest)),
                            max(1, (window[1] - earliest) // (overhead + shortest)),
                        )
                        if spacing is not None:
                            copies = min(copies, 1 + (window[1] - earliest) // spacing)
                        # A fixed task in the window can split the exposure
                        # into more, shorter snapshots; keep at least those of
                        # the priority-first plan, so the hint can reproduce it.
                        copies = max(copies, len(planned.get(window_key, ())))
                    priority = 0 if window_key in planned else 1
                    for _ in range(copies):
                        task = _Task(
                            window_key,
                            attitudes,
                            (earliest, latest),
                            copy=copy,
                            spacing=spacing,
                            overhead=task_overhead,
                            setup=int(np.ceil(setup)),
                            collection=(floor, longest),
                            whole=shortest if floor < shortest else None,
                            window=window,
                            rate=rate,
                            earliness=earliness,
                            offset=offset,
                            late=late,
                            due=int(np.ceil(opens - origin_time)),
                            cadence=cadence or 0,
                            spans=spans,
                            data=data,
                            power=power,
                            visit=visit,
                            urgency=urgency,
                            next_visit=(
                                int(np.floor(next_visits[obsid] - origin_time))
                                if spacing is not None
                                and next_visits is not None
                                and obsid in next_visits
                                else None
                            ),
                            science=NodeScience(
                                program=request.category.program_name,
                                allocated_share=request.category.time_share,
                                weight=self._deficit_weight * request.value_factor,
                                earliness=discount_earliness,
                                offset=discount_offset,
                                late=discount_late,
                                allocation_bonus=self._allocated_factor - 1.0,
                            ),
                        )
                        copy += 1
                        candidates.append((priority, rank, task))
        # Stable, so a window's snapshots stay together and in order.
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [task for _, _, task in candidates[: self.max_candidates]]

    def _collection_bounds(
        self, request: _Request, remaining: float
    ) -> tuple[int, int]:
        """Shortest and longest collection of a snapshot of ``request`` with
        ``remaining`` seconds of exposure left to place; the longest is below
        the shortest where no snapshot is possible."""
        target = request.target
        # A snapshot must collect something, as in the priority-first
        # scheduler, even with an ss_min of zero; this also keeps the
        # snapshot counts from dividing by zero.
        shortest = int(np.ceil(snapshot_min_seconds(target, request.step)))
        placed_before = remaining < self._initial_remaining[int(target.obsid)]
        if placed_before and remaining >= request.step:
            # A remainder may be shorter than ss_min, but not than a step.
            shortest = min(shortest, int(np.ceil(remaining)))
        longest = int(np.floor(min(float(target.ss_max), remaining)))
        return max(1, shortest), longest

    @staticmethod
    def _remainder_bound(request: _Request, shortest: int) -> int:
        """The least a snapshot of ``request`` collects where it is the
        remainder of the exposure: a simulation step, or ``shortest`` where
        that is less or the request is observed in whole visits."""
        if request.timed or request.whole or request.target.sequence is not None:
            return shortest
        return min(shortest, max(1, int(np.ceil(request.step))))

    def _visit_slots(
        self,
        request: _Request,
        state: _State,
        origin_time: float,
        opens: float,
        setup: float,
    ) -> list[tuple[float, float | None, int | None]]:
        """Where the request's snapshots may go: the earliest arrival, the
        collection deadline and the visit window of each slot. A request has
        one slot, or one per visit window still to come for a target with
        visit windows."""
        target = request.target
        if not request.timed:
            return [(opens, target.deadline, None)]
        obsid = int(target.obsid)
        return [
            (
                max(opens, target.visit_windows[k].start - setup),
                target.visit_windows[k].deadline,
                k,
            )
            for k in request.open_visits(
                state.last_visit.get(obsid),
                origin_time,
                after_visit=state.last_visit_window.get(obsid),
            )
        ]

    def _candidate_attitudes(
        self, pointing: Pointing, when: float
    ) -> tuple[Attitude, Attitude]:
        """The attitudes a snapshot of ``pointing`` arrives and leaves at, at
        the power-optimal roll for ``when``: the same, unless it is a
        sequence, which arrives at its first step and leaves at its last."""
        ctx = self.ctx
        if pointing.sequence is None:
            attitude = pointing.target_body_attitude(
                ctx.instrument_roll(pointing, when), at=when
            )
            return attitude, attitude
        first = pointing.step_pointing(0)
        last = pointing.step_pointing(len(pointing.sequence.steps) - 1)
        return (
            first.target_body_attitude(ctx.instrument_roll(first, when), at=when),
            last.target_body_attitude(ctx.instrument_roll(last, when), at=when),
        )

    def _sequence_overhead(self, pointing: Pointing) -> int:
        """Seconds a sequence adds to a snapshot's overhead: a visit runs
        whole, so its calibration, the slews between its steps and any step
        setup are part of its length. 0 for a pointing without a sequence."""
        if pointing.sequence is None:
            return 0
        return int(
            np.ceil(
                pointing.sequence_overhead_seconds(
                    self.config.spacecraft_bus.attitude_control,
                    self.config.payload.observation_timing,
                )
            )
        )

    def _candidate_store_data(
        self, ledger: RecorderLedger, target: Pointing
    ) -> tuple[int, int]:
        once = ledger.science_volume(target, 0.0)
        per_second = ledger.science_volume(target, 1.0) - once
        return (_kb_up(per_second), _kb_up(once))

    def _candidate_data(self, target: Pointing) -> tuple[int, int]:
        """Kilobits a snapshot of ``target`` generates per second, and once,
        each rounded up so the model never counts less than the ledger."""
        if not self._ledger.active:
            return (0, 0)
        modes = instrument_modes_of(target)
        zero = self.config.science_generated(0.0, target.science_data, modes)
        per_second = self.config.science_generated(1.0, target.science_data, modes)
        # The once-only volume is the science at zero seconds plus the
        # entry's extra data, its steps' data among it, as the ledger counts
        # it; the rate is what a second of collection adds to that.
        once = zero + extra_data_gb(target)
        return (_kb_up(per_second - zero), _kb_up(once))

    def _opens(
        self, request: _Request, state: _State, origin_time: float
    ) -> tuple[float, float]:
        """Earliest slew and earliest arrival of the request's next snapshot.

        The slew starts no earlier than the chunk's origin and, for a cadence
        request, a cadence after its last visit ends. The snapshot also
        arrives no earlier than its earliest start less setup.
        """
        slews_from = origin_time
        target = request.target
        if request.cadence is not None:
            last = state.last_visit.get(int(target.obsid))
            if last is not None:
                slews_from = max(slews_from, last + request.cadence)
        opens = slews_from
        if target.earliest_start is not None:
            # Collection begins setup after the snapshot arrives.
            opens = max(
                opens, target.earliest_start - self.ctx.setup_for(int(target.obsid))
            )
        return slews_from, opens

    def _candidate_value(
        self,
        request: _Request,
        shares: dict[str, float],
        origin_time: float,
        bounds: tuple[float | None, float | None] | None = None,
    ) -> tuple[float, float, float, float]:
        """A candidate's objective terms per second of collection: its rate,
        earliness, offset and lateness discount (see :class:`_Task`).

        The value counts the program shares delivered before the chunk. A
        candidate of a request with a deadline loses value the later it
        arrives, and one with a cadence the later after its visit is due, in
        proportion to the collection it gets.
        """
        rate = self._value(request, shares)
        if self._merit_model.urgency_weight > 0:
            # The solver adds urgency at its decision variable, not the horizon.
            rate -= request.value_factor * request.merit.urgency
        earliness, offset, late = self._candidate_discounts(
            request, origin_time, bounds, rate
        )
        return rate, earliness, offset, late

    def _candidate_discounts(
        self,
        request: _Request,
        origin_time: float,
        bounds: tuple[float | None, float | None] | None,
        rate: float = 1.0,
    ) -> tuple[float, float, float]:
        """Per-unit-value discount factors, shared by steady and urgent value."""
        ctx = self.ctx
        target = request.target
        setup = ctx.setup_for(int(target.obsid))
        earliness = offset = late = 0.0
        earliest_start, deadline = (
            bounds if bounds is not None else (target.earliest_start, target.deadline)
        )
        if deadline is not None and self.earliness_weight > 0.0:
            released = max(ctx.ustart, earliest_start or ctx.ustart)
            available = deadline - released
            if available > 0:
                # Delay counts from the horizon start, or the earliest
                # start if later, at collection start, as in local search.
                earliness = rate * self.earliness_weight / available
                offset = -earliness * (origin_time + setup - released)
        if request.cadence is not None and self.earliness_weight > 0.0:
            # A visit is worth taking soon after it is due, so the
            # visits keep to the cadence: a visit a whole cadence late
            # loses earliness_weight of its value.
            late = rate * self.earliness_weight / request.cadence
        return earliness, offset, late

    def _candidate_urgency(
        self,
        request: _Request,
        origin_time: float,
        chunk_end: float,
        bounds: tuple[float | None, float | None],
        window: tuple[float, float],
        visit: int | None,
        longest: int,
        latest: int,
        cadence: int,
    ) -> _Urgency | None:
        """Tabulate the shared urgency function at native decision steps.

        Fractions are conservatively quantised only inside the integer model.
        Exact decoding and executed entries use the unrounded shared function.
        """
        merit = self._merit_model
        if merit.urgency_weight == 0:
            return None
        deadline = (
            request.target.visit_windows[visit].deadline
            if visit is not None
            else request.target.deadline
        )
        close = MeritModel.urgency_close(deadline, request.windows, window)
        if close is None:
            return None
        # Bound all products (including configured earliness/cadence discounts)
        # without overflowing CP-SAT's signed integer domains on long horizons.
        scale = max(
            1,
            min(_URGENCY_SCALE, (2**60) // max(1, longest * max(latest, cadence, 1))),
        )
        last_step = max(
            0, (int(round(chunk_end - origin_time)) - 1) // self.ctx.step_size
        )
        values = tuple(
            int(
                merit.urgency_factor(origin_time + n * self.ctx.step_size, close)
                * scale
            )
            for n in range(last_step + 1)
        )
        earliness, offset, late = self._candidate_discounts(
            request, origin_time, bounds
        )
        return _Urgency(
            values=values,
            scale=scale,
            weight=merit.urgency_weight * request.value_factor,
            earliness=earliness,
            offset=offset,
            late=late,
            allocation_bonus=self._allocated_factor - 1.0,
        )

    def _hint(
        self,
        tasks: Sequence[_Task],
        planned: dict[WindowKey, list[_PlannedSnapshot]],
        origin_time: float,
        slews: npt.NDArray[np.int64],
        budget: dict[int, float],
        chunk_seconds: int,
    ) -> dict[int, _TaskHint]:
        """The priority-first plan's snapshots, and the passes, as a feasible hint.

        Returns a hint for each hinted task, in time order. The snapshots are
        repaired to satisfy the model: its slews are approximate and can be a
        little longer than the exact ones, so a snapshot is moved later where
        it needs to be, shortened to leave room for the next pass, and left
        out if it no longer fits. The solver's first solution is then at least
        as good as the hint.
        """
        # Where the priority-first plan put each candidate, from the chunk's origin.
        wanted: dict[int, _PlannedSnapshot] = {}
        for k, task in enumerate(tasks):
            snapshots = planned.get(task.key) if task.key is not None else None
            if snapshots is None:
                continue
            if task.visit is not None:
                # A visit's candidate takes the plan's snapshot in its window.
                match = next((s for s in snapshots if s.visit == task.visit), None)
                if match is not None:
                    wanted[k] = _PlannedSnapshot(
                        match.arrival - origin_time, match.seconds, match.visit
                    )
            elif task.copy < len(snapshots):
                arrival, seconds, _ = snapshots[task.copy]
                wanted[k] = _PlannedSnapshot(arrival - origin_time, seconds)
        passes = [k for k, task in enumerate(tasks) if k and not task.optional]
        order = sorted(
            [*wanted, *passes],
            key=lambda k: wanted[k].arrival if k in wanted else tasks[k].arrival[0],
        )
        # The model takes a snapshot below its request's minimum only as
        # the one remainder that completes the exposure the chunk may place.
        # Each hinted collection is cut to whole seconds, which can leave a
        # few seconds of that exposure out: they are added to the remainder.
        # A short snapshot the hint still cannot hold as a remainder is
        # hinted at the minimum, or not at all, as any other snapshot is.
        added: dict[int, int] = {}
        whole_only: set[int] = set()
        while True:
            hint, exposure_left = self._hint_in_order(
                tasks, wanted, order, slews, budget, chunk_seconds, added, whole_only
            )
            hinted: dict[int, int] = {}
            short: dict[int, list[int]] = {}
            for k, task_hint in hint.items():
                task = tasks[k]
                if task.obsid is None:
                    continue
                hinted[task.obsid] = hinted.get(task.obsid, 0) + 1
                if task.whole is not None and task_hint.collection < task.whole:
                    short.setdefault(task.obsid, []).append(k)
            settled = True
            for obsid, candidates in short.items():
                left = exposure_left[obsid]
                if len(candidates) == 1 and left == 0:
                    continue
                settled = False
                k = candidates[0]
                if len(candidates) == 1 and k not in added and left < hinted[obsid]:
                    added[k] = left
                else:
                    whole_only.update(candidates)
            if settled:
                return hint

    def _hint_in_order(
        self,
        tasks: Sequence[_Task],
        wanted: dict[int, _PlannedSnapshot],
        order: Sequence[int],
        slews: npt.NDArray[np.int64],
        budget: dict[int, float],
        chunk_seconds: int,
        added: dict[int, int],
        whole_only: set[int],
    ) -> tuple[dict[int, _TaskHint], dict[int, int]]:
        """Hint the tasks of ``order``, in that order: the hint, and the
        exposure of each request the chunk may place that the hint does not.
        A candidate in ``added`` collects that many seconds more than the
        plan's snapshot; one in ``whole_only`` collects its request's
        minimum at least."""
        step = self.ctx.step_size
        passes = [k for k, task in enumerate(tasks) if k and not task.optional]
        exposure_left = {
            obsid: int(budget[obsid])
            for obsid in {task.obsid for task in tasks if task.obsid is not None}
        }
        hint: dict[int, _TaskHint] = {}
        due: dict[int, int] = {}
        """Earliest slew of each cadence request's next visit."""
        # The last task hinted, and when the spacecraft is free after it.
        free = 0
        pose = 0
        for position, k in enumerate(order):
            task = tasks[k]
            obsid = task.obsid
            if obsid is None:
                # A pass stays where it is.
                slew_step = _ceil(free, step) // step
                hint[k] = _TaskHint(slew_step, task.arrival[0], 0)
                free = task.arrival[0] + task.duration
                if not task.inherits_attitude:
                    pose = k
                continue
            slew_start = _ceil(max(free, task.window[0], due.get(obsid, 0)), step)
            arrival = max(
                int(np.ceil(wanted[k].arrival)),
                slew_start + int(slews[pose, k]),
                task.arrival[0],
            )
            ends_by = task.window[1]
            next_pass = next((n for n in order[position + 1 :] if n in passes), None)
            if next_pass is not None:
                # The settled pass can depart immediately after the snapshot;
                # only newly selected snapshots need a step-aligned departure.
                next_task = tasks[next_pass]
                ingress = 0 if next_task.inherits_attitude else int(slews[k, next_pass])
                latest_slew = _floor(next_task.arrival[0] - ingress, step)
                ends_by = min(ends_by, latest_slew)
            least = task.collection[0]
            if k in whole_only and task.whole is not None:
                least = task.whole
            seconds = min(
                max(int(wanted[k].seconds) + added.get(k, 0), least),
                task.collection[1],
                exposure_left[obsid],
                ends_by - arrival - task.overhead,
            )
            if (
                arrival > task.arrival[1]
                or seconds < least
                or slew_start >= chunk_seconds
            ):
                continue
            hint[k] = _TaskHint(slew_start // step, arrival, seconds)
            exposure_left[obsid] -= seconds
            if task.spacing is not None:
                due[obsid] = arrival + seconds + task.spacing
            free = arrival + task.overhead + seconds
            pose = k
        return hint, exposure_left

    # ── Model inputs ─────────────────────────────────────────────────────

    def _spans(
        self,
        state: _State,
        obsid: int,
        origin_time: float,
        arrival: tuple[int, int],
        rate: float,
    ) -> list[_Span]:
        """Spans of allocated time a candidate arriving in ``arrival`` can use."""
        if self.allocated is None or rate <= 0.0:
            return []
        setup = self.ctx.setup_for(obsid)
        spans = []
        for n, span in enumerate(self.allocated.get(obsid, [])):
            if state.allocated_left.get((obsid, n), 0.0) <= 0.0:
                continue
            # Collection begins setup after the snapshot arrives.
            lo = max(arrival[0], int(np.ceil(span.begin - setup - origin_time)))
            hi = min(arrival[1], int(np.ceil(span.end - setup - origin_time)) - 1)
            if lo <= hi:
                spans.append(_Span((obsid, n), (lo, hi), rate))
        return spans

    def _slews(
        self, tasks: Sequence[_Task], origin_time: float
    ) -> npt.NDArray[np.int64]:
        """Seconds of each task-to-task slew, including the ACS settling time."""
        acs = self.config.spacecraft_bus.attitude_control
        size = len(tasks)
        result = np.zeros((size, size), dtype=np.int64)
        if size == 0:
            return result
        # Compute every pair's rotation in the body frame at once.
        outs = [before.attitude_out for before in tasks]
        ins = [after.attitude_in for after in tasks]
        distances, axes = quaternion_deltas(
            np.array([attitude_to_quat(*a) for a in outs], dtype=np.float64),
            np.array([attitude_to_quat(*a) for a in ins], dtype=np.float64),
        )
        cache: dict[tuple[float, tuple[float, float, float]], int] = {}
        for i in range(size):
            for j in range(size):
                if i == j:
                    continue
                distance = float(distances[i, j])
                axis = (
                    float(axes[i, j, 0]),
                    float(axes[i, j, 1]),
                    float(axes[i, j, 2]),
                )
                key = (distance, axis)
                seconds = cache.get(key)
                if seconds is None:
                    seconds = scheduled_slew_time(acs.slew_time(distance, axis))
                    cache[key] = seconds
                result[i, j] = seconds
        return result


def _require_ortools() -> None:
    """Raise an ImportError that says how to install OR-Tools if it is missing."""
    try:
        from ortools.sat.python import cp_model  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "CpSatScheduler needs OR-Tools (the ortools package); install it "
            'with pip install "coast-sim[cpsat]", or use LocalSearchScheduler'
        ) from exc


def _next_due_bound(task: _Task) -> int:
    """The latest the visit after a cadence candidate can be due."""
    assert task.spacing is not None
    return task.arrival[1] + task.collection[1] + task.spacing


def _ceil(seconds: int, step: int) -> int:
    """Round seconds up to a whole number of steps."""
    return -(-seconds // step) * step


def _floor(seconds: int, step: int) -> int:
    """Round seconds down to a whole number of steps."""
    return seconds // step * step
