"""LocalSearchScheduler: improve priority-first plans without breaking execution."""

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel, Field

from conops import DITL
from conops.common import ObsType
from conops.config import MissionConfig, TargetConfig
from conops.config.observation_categories import ObservationCategory
from conops.ditl import RollingHorizonDITL
from conops.schedulers import CpSatScheduler, LocalSearchScheduler, PriorityScheduler
from conops.schedulers import local_search_scheduler as search_module
from conops.schedulers.priority_scheduler import program_shares
from conops.targets import Plan, PlanEntry, Pointing, VisitWindow

from .planning_scenario import BEGIN, CONSTRAINED, HOUR, MIN, PATCH, T0
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

MONITOR = ObservationCategory(
    name="Monitor", obsid_min=1, obsid_max=2, cadence_seconds=HOUR
)


class TestSearchBudgetReporting:
    @staticmethod
    def _scheduler(scheduler_type=LocalSearchScheduler, **options):
        return scheduler_type(
            _config(1), [], BEGIN, BEGIN + timedelta(hours=1), **options
        )

    @staticmethod
    def _clock(monkeypatch, ticks):
        values = iter(ticks)
        monkeypatch.setattr(
            search_module,
            "time",
            SimpleNamespace(perf_counter=lambda: next(values, ticks[-1])),
        )

    @pytest.mark.parametrize(
        "seconds,limit,ticks,count,ending",
        [
            (10, 2, [0, 0, 0, 0], 2, "iteration budget"),
            (1, 5, [0, 0, 2], 1, "wall clock"),
            (1, None, [0, 0, 2], 1, "wall clock"),
            (0, 5, [0, 0], 0, "disabled"),
            (10, 0, [0, 0], 0, "disabled"),
            (1, 2, [0, 0, 0, 2], 2, "iteration budget"),
        ],
    )
    def test_reports_the_budget_that_ended_a_pass(
        self, monkeypatch, seconds, limit, ticks, count, ending
    ):
        scheduler = self._scheduler(time_limit=seconds, max_iterations=limit)
        monkeypatch.setattr(scheduler, "_random_move", lambda *args: None)
        self._clock(monkeypatch, ticks)
        start = SimpleNamespace(final=SimpleNamespace(score=1.0, owed=frozenset()))
        assert scheduler._search(start) is start
        assert scheduler.search_iterations == [count]
        assert scheduler.search_limits == [ending]

    def test_a_later_completed_pass_does_not_hide_an_earlier_timeout(self, monkeypatch):
        scheduler = self._scheduler(time_limit=1, max_iterations=3)
        monkeypatch.setattr(scheduler, "_random_move", lambda *args: None)
        start = SimpleNamespace(final=SimpleNamespace(score=1.0, owed=frozenset()))
        self._clock(monkeypatch, [0, 0, 2])
        scheduler._search(start)
        self._clock(monkeypatch, [0])
        scheduler._search(start)
        assert scheduler.iterations == 3
        assert scheduler.search_iterations == [1, 3]
        assert scheduler.search_limits == ["wall clock", "iteration budget"]

    @pytest.mark.parametrize("scheduler_type", [LocalSearchScheduler, CpSatScheduler])
    def test_each_schedule_starts_with_fresh_diagnostics(
        self, monkeypatch, scheduler_type
    ):
        scheduler = self._scheduler(scheduler_type)
        scheduler.search_iterations.append(1)
        scheduler.search_limits.append("wall clock")
        empty = Plan(entries=[])

        def passes(build):
            assert scheduler.search_iterations == scheduler.search_limits == []
            return empty

        monkeypatch.setattr(scheduler, "_plan_within_momentum", passes)
        assert scheduler.schedule() is empty

    def test_a_noop_does_not_skip_an_evaluated_history_slot(self, monkeypatch):
        class State(BaseModel):
            score: float
            timeline: list[object] = Field(default_factory=list)
            owed: frozenset[int] = frozenset()

        class Candidate(BaseModel):
            final: State

        outcomes = []
        for proposals in [[(1,), (2,), (3,)], [(1,), None, (2,), (3,)]]:
            scheduler = self._scheduler(
                history_length=2, max_iterations=len(proposals), time_limit=60
            )
            moves = iter(proposals)
            decoded_from = []

            def decode(current, step):
                decoded_from.append(current.final.score)
                if step == 3:
                    score = 13 if current.final.score == 11 else 12
                else:
                    score = {1: 12, 2: 11}[step]
                return Candidate(final=State(score=score))

            monkeypatch.setattr(scheduler, "_random_move", lambda *args: next(moves))
            monkeypatch.setattr(scheduler, "_redecode", decode)
            best = scheduler._search(Candidate(final=State(score=10)))
            outcomes.append((best.final.score, decoded_from))
            assert scheduler.search_iterations == [len(proposals)]
            assert scheduler.search_limits == ["iteration budget"]
            assert len(decoded_from) == 3
        # A no-op proposal uses an attempt but leaves the evaluated neighbours unchanged.
        assert outcomes == [(13, [10, 12, 11]), (13, [10, 12, 11])]


def test_equal_value_does_not_postpone_the_priority_science() -> None:
    config = _config(4)
    config.constraint.sun_constraint = None
    config.constraint.earth_constraint = None
    target = _target(config, 100, *PATCH[0], minutes=20)
    scheduler = LocalSearchScheduler(
        config,
        [target],
        BEGIN,
        BEGIN + timedelta(hours=4),
        time_limit=0,
        max_iterations=0,
        include_passes=False,
    )
    start = scheduler._start_from_priority_plan()
    delayed = scheduler._decode(
        [
            s.model_copy(update={"release": float(s.release or T0) + HOUR})
            for s in start.sequence
        ]
    )
    assert scheduler._objective(delayed.final) == scheduler.initial_score
    assert (
        delayed.final.timeline[0].entry.collection_begin
        > scheduler._greedy_timeline[0].entry.collection_begin
    )
    plan = scheduler._finish_best(delayed)
    assert (
        plan.entries[0].collection_begin
        == scheduler._greedy_timeline[0].entry.collection_begin
    )
    assert _execute([target], plan, 4).validate_plan_matches_execution() == []


@pytest.mark.parametrize("scheduler_type", [LocalSearchScheduler, CpSatScheduler])
@pytest.mark.parametrize("completed_before", [False, True])
def test_optimizer_can_recover_a_visit_the_priority_order_could_not_fit(
    scheduler_type, completed_before
) -> None:
    config = _config(2, weights=TargetConfig(urgency_weight=0))
    config.constraint.sun_constraint = None
    config.constraint.earth_constraint = None
    filler = _target(config, 1, *PATCH[0], merit=1000, minutes=40)
    windows = [VisitWindow(start=T0 + 10 * MIN, deadline=T0 + 15 * MIN)]
    if completed_before:
        windows.insert(0, VisitWindow(start=T0 - HOUR, deadline=T0 - 50 * MIN))
    visit = Pointing(
        config=config,
        obsid=2,
        ra=PATCH[0][0],
        dec=PATCH[0][1],
        merit=100,
        ss_max=20 * MIN,
        visit_windows=windows,
    )
    if completed_before:
        visit.record_collection(T0 - 30 * MIN, 20 * MIN, visit=0)
    options = (
        dict(time_limit=30, max_iterations=50)
        if scheduler_type is LocalSearchScheduler
        else dict(solver_time_limit=30, solver_deterministic_time=1, workers=1)
    )
    scheduler = scheduler_type(
        config,
        [filler, visit],
        BEGIN,
        BEGIN + timedelta(hours=2),
        include_passes=False,
        seed=1,
        **options,
    )
    plan = scheduler.schedule()
    # The greedy order misses the narrow window. Reordering collects both
    # whole snapshots: the timed visit first, then the unchanged filler.
    assert [int(b.entry.obsid) for b in scheduler._greedy_timeline] == [1]
    assert [int(e.obsid) for e in plan] == [2, 1]
    assert plan.entries[0].visit == int(completed_before)
    assert float(plan.entries[0].collection_begin) <= T0 + 15 * MIN
    assert plan.entries[0].collection_seconds_between(T0, T0 + 2 * HOUR) == 20 * MIN
    assert plan.entries[1].collection_seconds_between(T0, T0 + 2 * HOUR) == 40 * MIN
    assert _execute([filler, visit], plan, 2).validate_plan_matches_execution() == []


def _targets(hours: int, config: MissionConfig | None = None) -> list[Pointing]:
    config = config if config is not None else _config(hours)
    return [
        _target(config, 100 + i, ra, dec, merit=90 - 7 * i, minutes=60, snapshot=20)
        for i, (ra, dec) in enumerate(PATCH + CONSTRAINED)
    ]


def _random_targets(config: MissionConfig) -> list[Pointing]:
    """Targets whose snapshots straddle Earth occultations, so the priority-first
    scheduler moves snapshots later to fill the time a target is hidden."""
    rng = np.random.default_rng(5)
    return [
        _target(
            config,
            100 + i,
            rng.uniform(0, 360),
            rng.uniform(-90, 90),
            merit=rng.uniform(10, 100),
            minutes=2000 / 60,
            snapshot=1000 / 60,
            ss_min=5,
        )
        for i in range(40)
    ]


def _monitored(config: MissionConfig) -> list[Pointing]:
    """A cadence target wanting three ten-minute visits, and filler."""
    monitor = _target(config, 1, *PATCH[0], merit=60, minutes=30, snapshot=10)
    filler = [
        _target(config, 10 + i, ra, dec, merit=40, minutes=60, snapshot=20)
        for i, (ra, dec) in enumerate(PATCH[1:])
    ]
    return [monitor, *filler]


def _science(plan: Plan) -> list[tuple[int, float, float]]:
    return [
        (int(e.obsid), float(e.begin), float(e.end))
        for e in plan
        if e.obstype != ObsType.GSP
    ]


def _visits(plan: Plan, obsid: int) -> list[tuple[float, float]]:
    return sorted(
        (float(e.collection_begin), float(e.collection_end))
        for e in plan
        if e.obsid == obsid
        and e.collection_begin is not None
        and e.collection_end is not None
    )


def _collection_seconds(entry: PlanEntry) -> float:
    return entry.collection_seconds_between(entry.begin, entry.end)


def _execute(targets: list[Pointing], plan: Plan, hours: int) -> DITL:
    config = targets[0].config
    assert config is not None
    ditl = DITL(
        config=config,
        ephem=config.constraint.ephem,
        plan=Plan.model_validate_json(plan.model_dump_json()),
        begin=BEGIN,
        end=BEGIN + timedelta(hours=hours),
    )
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _scheduler(
    targets: list[Pointing],
    hours: int,
    iterations: int,
    **options: float | dict[int, float] | list[PlanEntry],
) -> LocalSearchScheduler:
    config = targets[0].config
    assert config is not None
    return LocalSearchScheduler(
        config,
        targets,
        BEGIN,
        BEGIN + timedelta(hours=hours),
        time_limit=600,
        max_iterations=iterations,
        seed=1,
        **options,  # type: ignore[arg-type]
    )


def _priority_plan(targets: list[Pointing], hours: int) -> Plan:
    config = targets[0].config
    assert config is not None
    return PriorityScheduler(
        config, targets, BEGIN, BEGIN + timedelta(hours=hours)
    ).schedule()


class TestStartingPoint:
    def test_without_search_the_plan_is_the_priority_first_plan(self) -> None:
        targets = _targets(4)
        greedy = _priority_plan(targets, 4)

        scheduler = _scheduler(targets, 4, iterations=0)
        plan = scheduler.schedule()

        assert scheduler.start_score == scheduler.initial_score
        assert _science(plan) == _science(greedy)
        assert plan.metadata is not None
        assert plan.metadata["scheduler"] == "local_search"

    def test_snapshots_the_priority_first_scheduler_moved_start_where_it_left_them(
        self,
    ) -> None:
        """Moved, and sometimes cut short, they still decode to the same plan.

        Where the priority-first scheduler fitted a snapshot before another, the
        slew to that other one starts as late as it can, and may arrive before
        its collection starts. The decoder starts that collection on arrival,
        so it can start a little earlier, for the same length.
        """
        hours = 12
        config = _config(hours)
        greedy = PriorityScheduler(
            config, _random_targets(config), BEGIN, BEGIN + timedelta(hours=hours)
        )
        greedy.schedule()
        assert any("shorter" in e.description for e in greedy.log.events)

        scheduler = _scheduler(_random_targets(config), hours, iterations=0)
        plan = scheduler.schedule()

        def snapshots(plan: Plan) -> list[tuple[int, float, float]]:
            return [
                (int(e.obsid), float(e.begin), _collection_seconds(e))
                for e in plan
                if e.obstype != ObsType.GSP
            ]

        assert scheduler.start_score == scheduler.initial_score
        assert snapshots(plan) == snapshots(greedy.plan)
        for decoded, placed in zip(plan, greedy.plan):
            assert decoded.collection_begin is not None
            assert placed.collection_begin is not None
            assert decoded.collection_begin <= placed.collection_begin

    def test_with_slews_before_targets_rise_the_start_is_the_priority_plan(
        self,
    ) -> None:
        config = _config(4)
        config.spacecraft_bus.attitude_control.slew_before_visible = True
        greedy = _priority_plan(_targets(4, config), 4)

        scheduler = _scheduler(_targets(4, config), 4, iterations=0)
        plan = scheduler.schedule()

        assert scheduler.start_score == scheduler.initial_score
        assert _science(plan) == _science(greedy)


@pytest.fixture(scope="module")
def searched() -> tuple[LocalSearchScheduler, Plan, list[Pointing]]:
    targets = _targets(4)
    scheduler = _scheduler(targets, 4, iterations=400)
    return scheduler, scheduler.schedule(), targets


class TestSearch:
    def test_never_worse_than_priority_first(
        self, searched: tuple[LocalSearchScheduler, Plan, list[Pointing]]
    ) -> None:
        scheduler, _, _ = searched

        assert scheduler.score >= scheduler.initial_score
        assert scheduler.iterations == 400

    def test_improved_plan_executes_exactly_as_planned(
        self, searched: tuple[LocalSearchScheduler, Plan, list[Pointing]]
    ) -> None:
        _, plan, targets = searched

        ditl = _execute(targets, plan, 4)

        assert ditl.validate_plan_matches_execution() == []
        planned = sum(
            float(e.collection_end) - float(e.collection_begin)
            for e in plan
            if e.collection_begin is not None and e.collection_end is not None
        )
        executed = sum(
            hk.collection_seconds or 0.0 for hk in ditl.telemetry.housekeeping
        )
        assert executed == pytest.approx(planned)

    def test_incremental_decoding_matches_a_full_decode(self) -> None:
        targets = _targets(4)
        scheduler = _scheduler(targets, 4, iterations=200)
        scheduler.schedule()
        best = scheduler._best

        redecoded = scheduler._decode(best.sequence)

        assert scheduler._objective(redecoded.final) == scheduler._objective(best.final)
        assert [
            (b.entry.obsid, b.entry.begin, b.end) for b in redecoded.final.timeline
        ] == [(b.entry.obsid, b.entry.begin, b.end) for b in best.final.timeline]

    def test_replace_swaps_one_snapshot_for_another_request(self) -> None:
        """A replace move puts a full-length snapshot of a request with exposure
        left where another snapshot was, and decodes like a full decode."""

        class ReplaceAtOne:
            """Stands in for the search's random source: picks a replace move
            at position 1, with the first candidate request."""

            def random(self) -> float:
                return 0.3

            def choices(self, options: range, weights: list[float]) -> list[int]:
                return [1]

            def choice(self, options: list[int]) -> int:
                return options[0]

        targets = _targets(4)
        scheduler = _scheduler(targets, 4, iterations=0)
        start = scheduler._start_from_priority_plan()

        move = scheduler._random_move(start, ReplaceAtOne())  # type: ignore[arg-type]

        assert move is not None
        sequence, first, last, shift = move
        assert (first, last, shift) == (1, 1, 0)
        replaced = sequence[1]
        assert replaced.obsid != start.sequence[1].obsid
        assert start.final.remaining[replaced.obsid] > 0
        assert replaced == scheduler._released(replaced.obsid)
        assert sequence[:1] + sequence[2:] == start.sequence[:1] + start.sequence[2:]
        decoded = scheduler._redecode(start, *move)
        full = scheduler._decode(sequence)
        assert scheduler._objective(decoded.final) == scheduler._objective(full.final)

    def test_same_seed_and_budget_give_the_same_plan(self) -> None:
        first = _scheduler(_targets(3), 3, iterations=150).schedule()
        second = _scheduler(_targets(3), 3, iterations=150).schedule()

        assert _science(first) == _science(second)

    def test_inputs_are_not_modified(self) -> None:
        targets = _targets(3)

        _scheduler(targets, 3, iterations=100).schedule()

        assert all(t.exptime == 60 * MIN for t in targets)

    def test_with_slews_before_targets_rise_the_plan_executes_exactly(self) -> None:
        config = _config(4)
        config.spacecraft_bus.attitude_control.slew_before_visible = True
        targets = _targets(4, config)
        scheduler = _scheduler(targets, 4, iterations=300)

        plan = scheduler.schedule()

        assert scheduler.score >= scheduler.initial_score
        ditl = _execute(targets, plan, 4)
        assert ditl.validate_plan_matches_execution() == []


class TestShortWindowRequest:
    def test_search_fits_the_request_priority_order_lost(self) -> None:
        """Priority order fills B's only slot with A; the search fits both."""
        config = _config(3)
        flexible = _target(config, 1, 105.0, 10.0, merit=100, minutes=60)
        urgent = _target(
            config, 2, 110.0, 10.0, merit=70, minutes=30, deadline=T0 + 30 * MIN
        )

        scheduler = LocalSearchScheduler(
            config,
            [flexible, urgent],
            BEGIN,
            BEGIN + timedelta(hours=3),
            max_iterations=200,
            seed=1,
        )
        plan = scheduler.schedule()

        assert [obsid for obsid, _, _ in _science(plan)] == [2, 1]
        assert scheduler.unplaced == []
        assert scheduler.score > scheduler.initial_score


class TestEarliness:
    def test_deadline_request_moves_ahead_at_no_cost_in_science(self) -> None:
        """Equal science either way, so the deadline request should start first."""
        config = _config(3)
        filler = _target(config, 1, 105.0, 10.0, merit=60, minutes=20)
        deadline = _target(
            config, 2, 110.0, 10.0, merit=50, minutes=20, deadline=T0 + 2 * 3600
        )

        scheduler = LocalSearchScheduler(
            config,
            [filler, deadline],
            BEGIN,
            BEGIN + timedelta(hours=3),
            max_iterations=300,
            seed=1,
        )
        plan = scheduler.schedule()

        assert [obsid for obsid, _, _ in _science(plan)] == [2, 1]
        assert scheduler.score == scheduler.initial_score == (60 + 50) * 20 * MIN

    def test_earliest_start_is_kept_by_every_change(self) -> None:
        config = _config(3)
        filler = _target(config, 1, 105.0, 10.0, merit=60, minutes=20)
        later = _target(
            config,
            2,
            110.0,
            10.0,
            merit=50,
            minutes=20,
            earliest_start=T0 + HOUR,
            deadline=T0 + 2 * HOUR,
        )

        scheduler = LocalSearchScheduler(
            config,
            [filler, later],
            BEGIN,
            BEGIN + timedelta(hours=3),
            max_iterations=300,
            seed=1,
        )
        plan = scheduler.schedule()

        entry = next(e for e in plan if e.obsid == 2)
        assert entry.collection_begin is not None
        assert T0 + HOUR <= entry.collection_begin <= T0 + 2 * HOUR

    def test_earliest_start_and_deadline_met_when_the_slew_lengthens(
        self,
    ) -> None:
        """The slew to this target is a second longer at the step estimated
        from its duration at the horizon start, which would collect after
        the deadline; the step before meets both earliest start and deadline."""
        config = _config(6)
        target = _target(
            config,
            33,
            271.24954384622714,
            -10.971713550878292,
            minutes=10,
            snapshot=10,
            ss_min=5,
            earliest_start=T0 + 9809,
            deadline=T0 + 9819,
        )
        scheduler = LocalSearchScheduler(
            config,
            [target],
            BEGIN,
            BEGIN + timedelta(hours=6),
            step_size=60,
            include_passes=False,
            max_iterations=50,
            seed=1,
        )
        plan = scheduler.schedule()

        (entry,) = (e for e in plan if e.obstype != ObsType.GSP)
        assert entry.collection_begin is not None
        assert T0 + 9809 <= entry.collection_begin <= T0 + 9819
        ditl = _execute([target], plan, 6)
        assert ditl.validate_plan_matches_execution() == []

    def test_request_opening_after_the_horizon_does_not_abort_the_plan(
        self,
    ) -> None:
        """A request whose earliest start is past the horizon goes unplaced
        without stopping others from being placed."""
        config = _config(2)
        later = _target(config, 1, *PATCH[0], merit=100, earliest_start=T0 + 3 * HOUR)
        now = _target(config, 2, *PATCH[1], merit=50)
        scheduler = LocalSearchScheduler(
            config,
            [later, now],
            BEGIN,
            BEGIN + timedelta(hours=2),
            include_passes=False,
            max_iterations=50,
            seed=1,
        )
        plan = scheduler.schedule()

        assert [obsid for obsid, _, _ in _science(plan)] == [2]
        assert [target.obsid for target in scheduler.unplaced] == [1]

    def test_lateness_counts_from_the_earliest_start(self) -> None:
        """Starting at its earliest start, a request loses nothing."""
        config = _config(3)
        target = _target(
            config,
            1,
            105.0,
            10.0,
            merit=50,
            minutes=20,
            earliest_start=T0 + HOUR,
            deadline=T0 + 2 * HOUR,
        )
        scheduler = LocalSearchScheduler(
            config,
            [target],
            BEGIN,
            BEGIN + timedelta(hours=3),
            max_iterations=0,
            earliness_weight=1.0,
        )

        plan = scheduler.schedule()

        (entry,) = (e for e in plan if e.obstype != ObsType.GSP)
        assert entry.collection_begin is not None
        delay = float(entry.collection_begin) - (T0 + HOUR)
        expected = 50 * 20 * MIN * (1.0 - delay / HOUR)
        assert scheduler.score == pytest.approx(expected)

    def test_late_snapshot_still_counts(self) -> None:
        """A snapshot starting at its deadline keeps part of its value."""
        config = _config(2)
        target = _target(config, 1, 105.0, 10.0, merit=50, deadline=T0 + 3600)
        scheduler = LocalSearchScheduler(
            config,
            [target],
            BEGIN,
            BEGIN + timedelta(hours=2),
            max_iterations=0,
            earliness_weight=1.0,
        )

        scheduler.schedule()

        assert scheduler.score > 0


class TestDynamicMerit:
    """The search keeps the cadence and program-share rules of the
    priority-first scheduler."""

    HOURS = 4

    def _monitor_config(self) -> MissionConfig:
        return _config(
            self.HOURS,
            weights=TargetConfig(cadence_weight=50),
            categories=[MONITOR],
        )

    def test_cadence_visits_stay_apart(self) -> None:
        config = self._monitor_config()
        targets = _monitored(config)

        plan = _scheduler(targets, self.HOURS, iterations=300).schedule()

        visits = _visits(plan, 1)
        assert len(visits) >= 2
        for (_, end), (begin, _) in zip(visits, visits[1:]):
            assert begin >= end + HOUR
        ditl = _execute(targets, plan, self.HOURS)
        assert ditl.validate_plan_matches_execution() == []

    def test_committed_visits_delay_the_next(self) -> None:
        config = self._monitor_config()
        targets = _monitored(config)

        plan = _scheduler(
            targets,
            self.HOURS,
            iterations=300,
            reserved_visits={1: T0 + 20 * MIN},
        ).schedule()

        first, _ = _visits(plan, 1)[0]
        assert first >= T0 + 80 * MIN

    def test_cadence_visits_stay_clear_of_a_locked_visit(self) -> None:
        config = self._monitor_config()
        lock_start = T0 + 90 * MIN
        locked = PlanEntry(
            config=config,
            name="locked",
            ra=PATCH[0][0],
            dec=PATCH[0][1],
            roll=0.0,
            obsid=1,
            obstype=ObsType.AT,
            begin=lock_start,
            end=lock_start + 10 * MIN,
            collection_begin=lock_start,
            collection_end=lock_start + 10 * MIN,
            ss_min=60,
        )

        plan = _scheduler(
            _monitored(config), self.HOURS, iterations=300, locked=[locked]
        ).schedule()

        planned = [
            v for v in _visits(plan, 1) if v != (lock_start, lock_start + 10 * MIN)
        ]
        assert planned
        for begin, end in planned:
            assert end + HOUR <= lock_start or begin >= lock_start + 10 * MIN + HOUR

    def test_entries_carry_their_value_where_they_are_placed(self) -> None:
        """Each entry's merit counts the program shares the plan delivers before
        it, so a Target of Opportunity must beat that value to interrupt it."""
        config = _config(
            self.HOURS,
            weights=TargetConfig(completion_deficit_weight=100),
            categories=[
                ObservationCategory(
                    name="A", obsid_min=100, obsid_max=200, time_share=0.5
                ),
                ObservationCategory(
                    name="B", obsid_min=200, obsid_max=300, time_share=0.5
                ),
            ],
        )
        a = [
            _target(config, 100 + i, ra, dec, merit=100, minutes=120, snapshot=20)
            for i, (ra, dec) in enumerate(PATCH[:3])
        ]
        b = [
            _target(config, 200 + i, ra, dec, merit=60, minutes=120, snapshot=20)
            for i, (ra, dec) in enumerate(PATCH[2:])
        ]
        scheduler = _scheduler([*a, *b], self.HOURS, iterations=300)

        plan = scheduler.schedule()

        programs: dict[str, float] = {}
        merits = []
        for entry in sorted(
            (e for e in plan if e.obstype != ObsType.GSP), key=lambda e: e.begin
        ):
            request = scheduler._by_obsid[int(entry.obsid)]
            expected = scheduler._value(request, program_shares(programs))
            merits.append(float(entry.merit))
            assert float(entry.merit) == pytest.approx(expected)
            program = request.category.program_name
            programs[program] = programs.get(
                program, 0.0
            ) + entry.collection_seconds_between(entry.begin, entry.end)
        # Not all at the value they had at the start of the horizon.
        assert len(set(merits)) > 2


class TestArguments:
    @pytest.mark.parametrize(
        "options",
        [
            {"time_limit": -1.0},
            {"max_iterations": -1},
            {"neighborhood": 0},
            {"history_length": 0},
            {"earliness_weight": 1.5},
        ],
    )
    def test_rejects_invalid_search_settings(
        self, options: dict[str, float | int]
    ) -> None:
        config = _config(1)

        with pytest.raises(ValueError):
            LocalSearchScheduler(
                config,
                [],
                BEGIN,
                BEGIN + timedelta(hours=1),
                **options,  # type: ignore[arg-type]
            )


class TestRollingHorizon:
    def test_rolling_replanning_uses_the_local_search_scheduler(self) -> None:
        targets = _targets(3)
        ditl = RollingHorizonDITL(
            targets[0].config,  # type: ignore[arg-type]
            targets,
            begin=BEGIN,
            end=BEGIN + timedelta(hours=3),
            replan_interval=timedelta(hours=1),
            scheduler=LocalSearchScheduler,
            scheduler_options={"time_limit": 600, "max_iterations": 100, "seed": 1},
        )
        ditl.step_size = 60

        assert ditl.calc()

        assert len(ditl.replans) == 3
        assert ditl.validate_plan_matches_execution() == []


class TestDecoderReuse:
    @staticmethod
    def _planner(*, battery: bool = True) -> LocalSearchScheduler:
        config = _config(
            2,
            weights=TargetConfig(urgency_weight=0, completion_deficit_weight=0),
            open_sky=True,
        )
        if not battery:
            config.battery.planning_level = None
        merits = [32.3900381556679, 15.093408900710946, 65.09693795925497]
        targets = [
            _target(config, n, *PATCH[0], merit=merit, minutes=5)
            for n, merit in enumerate(merits, 1)
        ]
        return LocalSearchScheduler(
            config,
            targets,
            BEGIN,
            BEGIN + timedelta(hours=2),
            time_limit=0,
            max_iterations=0,
            include_passes=False,
        )

    def test_an_unchanged_sequence_retains_its_exact_score(self) -> None:
        planner = self._planner(battery=False)
        start = planner._start_from_priority_plan()
        repeated = planner._redecode(start, list(start.sequence), 0, 0, 0)
        fresh = planner._decode(start.sequence)
        assert repeated.final.score == fresh.final.score == start.final.score

    @pytest.mark.parametrize(
        "left,right",
        [({"volumes": (0.3,)}, {"volumes": (0.3 + 5e-10,)}), ({}, {"score": 1.0})],
    )
    def test_a_small_state_difference_requires_fresh_decoding(self, left, right):
        planner = self._planner(battery=False)
        initial = planner._start_from_priority_plan().states[0]
        assert planner._ledger.active
        assert not planner._same_state(
            initial.model_copy(update=left), initial.model_copy(update=right)
        )
