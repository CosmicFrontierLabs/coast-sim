"""A plan seeded by a dispatch run: the local-search planners decode the plan
a queue dispatch executed as a candidate start and improve on the better of
it and the priority-first plan, so the plan they return scores at least as
well as the dispatch run; the benchmark reports both."""

import pytest

from conops.benchmark import dispatch, format_results, planned, run_benchmark
from conops.benchmark.contenders import _dispatch, too_targets
from conops.benchmark.scenarios import baseline, program
from conops.common import ObsType
from conops.ditl.plan_validator import PLAN_SCIENCE_OBSTYPES, entry_obstype
from conops.schedulers import LocalSearchScheduler, PriorityScheduler


def _weighted(results: list, name: str) -> float:
    result = next(r for r in results if r.contender == name)
    assert result.error is None, result.error
    return result.weighted_science


TLE = "examples/example.tle"


def _dynamic(results: list, name: str) -> float:
    result = next(r for r in results if r.contender == name)
    assert result.error is None, result.error
    assert result.dynamic_science is not None
    return result.dynamic_science


class TestStartPlan:
    def test_a_dispatch_plan_decodes_to_its_snapshots_at_their_times(self) -> None:
        """Each science entry of the dispatch plan, for a request the planner
        has, becomes a snapshot at its own start; the ToO the queue observed
        is a request too, so it decodes with the rest."""
        scenario = baseline(TLE, hours=4)
        run = _dispatch(scenario)
        config = scenario.make_config()
        targets = [*scenario.make_targets(config), *too_targets(config, scenario.toos)]
        scheduler = LocalSearchScheduler(
            config,
            targets,
            scenario.begin,
            scenario.end,
            start_plan=run.plan,
            time_limit=0.0,
        )
        scheduler._reserve_fixed()
        start = scheduler._start_from_priority_plan()
        decoded = scheduler._decode_plan(run.plan)
        dispatched = [e for e in run.plan if entry_obstype(e) in PLAN_SCIENCE_OBSTYPES]
        assert any(int(e.obsid) == scenario.toos[0].obsid for e in dispatched)
        releases = {float(e.begin) for e in dispatched}
        assert decoded.sequence and all(s.release in releases for s in decoded.sequence)
        assert any(s.obsid == scenario.toos[0].obsid for s in decoded.sequence)
        placed = [
            b
            for b in decoded.final.timeline
            if entry_obstype(b.entry) in PLAN_SCIENCE_OBSTYPES
        ]
        # Each where the plan had it: at its release or a little after, and
        # before the plan's next snapshot begins.
        for k, (block, snapshot) in enumerate(
            zip(placed, decoded.sequence, strict=True)
        ):
            assert snapshot.release is not None
            assert float(block.entry.begin) >= snapshot.release
            following = (
                decoded.sequence[k + 1] if k + 1 < len(decoded.sequence) else None
            )
            if following is not None and following.release is not None:
                assert float(block.entry.begin) < following.release
        assert scheduler.seed_score is not None and scheduler.seed_score > 0.0
        assert scheduler._objective(start.final) == scheduler.start_score
        unseeded = LocalSearchScheduler(
            config, targets, scenario.begin, scenario.end, time_limit=0.0
        )
        unseeded._reserve_fixed()
        unseeded._start_from_priority_plan()
        assert scheduler.start_score == max(unseeded.start_score, scheduler.seed_score)

    def test_seeding_needs_a_local_search_scheduler(self) -> None:
        with pytest.raises(TypeError, match="start plan"):
            planned(PriorityScheduler, seeded_by_dispatch=True)


class TestAcceptance:
    """Compare executed science at the dynamic values selected by each mode."""

    BOUND = 0.99

    @pytest.mark.parametrize("make", [baseline, program])
    def test_the_seeded_local_search_plan_scores_at_least_dispatch(self, make) -> None:  # type: ignore[no-untyped-def]
        scenario = make(TLE, hours=6)
        results = run_benchmark(
            scenario,
            [
                dispatch(),
                planned(LocalSearchScheduler, seeded_by_dispatch=True, time_limit=2.0),
            ],
        )
        table = format_results(results)
        assert "planned:local_search seeded by dispatch" in table
        assert _dynamic(results, "planned:local_search seeded by dispatch") >= _dynamic(
            results, "dispatch"
        )

    def test_the_seeded_cp_sat_plan_beats_dispatch_deterministically(self) -> None:
        pytest.importorskip("ortools")
        from conops.schedulers import CpSatScheduler

        scenario = program(TLE, hours=6)
        results = run_benchmark(
            scenario,
            [
                dispatch(),
                planned(
                    CpSatScheduler,
                    seeded_by_dispatch=True,
                    solver_time_limit=60.0,
                    solver_deterministic_time=20.0,
                    workers=1,
                    seed=2029,
                ),
            ],
        )
        assert _dynamic(results, "planned:cp_sat seeded by dispatch") > _dynamic(
            results, "dispatch"
        )

    def test_the_seeded_cp_sat_plan_scores_at_least_dispatch(self) -> None:
        pytest.importorskip("ortools")
        from conops.schedulers import CpSatScheduler

        scenario = program(TLE, hours=6)
        results = run_benchmark(
            scenario,
            [
                dispatch(),
                # A deterministic budget: with a wall-clock limit the result
                # depends on how busy the machine is, and the test failed at
                # times when run with the rest of the suite.
                planned(
                    CpSatScheduler,
                    seeded_by_dispatch=True,
                    solver_time_limit=60.0,
                    solver_deterministic_time=20.0,
                    workers=1,
                    seed=2029,
                ),
            ],
        )
        assert _weighted(
            results, "planned:cp_sat seeded by dispatch"
        ) >= self.BOUND * _weighted(results, "dispatch")


class TestProgramScenario:
    def test_every_contender_executes_the_activities(self) -> None:
        scenario = program(TLE, hours=6)
        results = run_benchmark(scenario, [dispatch(), planned(PriorityScheduler)])
        for result in results:
            assert result.error is None, result.error
        run = _dispatch(scenario)
        assert any(e.obstype == ObsType.ACTIVITY for e in run.plan)


class TestSeedActivityReservations:
    @pytest.mark.parametrize("kind", ["local_search", "cp_sat"])
    def test_a_losing_seed_does_not_move_activities_into_the_priority_plan(self, kind):
        from datetime import timedelta

        from conops.targets import Plan, ScheduledActivity

        from .planning_scenario import BEGIN, MIN, T0, make_config, make_target
        from .test_activity_safety import _planner

        config = make_config(3)
        config.constraint.sun_constraint = None
        config.constraint.earth_constraint = None
        activity = ScheduledActivity(
            name="Calibration",
            begin=T0 + 60 * MIN,
            duration_seconds=30 * MIN,
            slide_seconds=60 * MIN,
            obsid=998000,
        )
        target = make_target(
            config,
            100,
            105,
            10,
            minutes=80,
            snapshot=80,
            ss_min=80,
            deadline=T0 + 20 * MIN,
        )
        scheduler_class, options = _planner(kind)
        settings = dict(
            config=config,
            targets=[target],
            begin=BEGIN,
            end=BEGIN + timedelta(hours=3),
            activities=[activity],
            include_passes=False,
            **options,
        )
        unseeded = scheduler_class(**settings)
        baseline = unseeded._start_from_priority_plan()
        assert baseline.final.score > 0
        seed = Plan(entries=[activity.plan_entry(config, (105, 10, 0))])
        seeded = scheduler_class(**settings, start_plan=seed)
        start = seeded._start_from_priority_plan()
        assert seeded.seed_score == 0
        assert seeded.start_score == unseeded.start_score
        assert start.final.score == baseline.final.score
        [hold] = [b for b in start.final.timeline if b.is_activity]
        assert hold.ready > activity.begin
        # The chosen fixed reservations must be the ones used when a
        # search move or CP-SAT chunk redecodes from the starting state.
        replay = seeded._decode(list(start.sequence))
        assert replay.final.score == start.final.score
        from conops import DITL

        plan = seeded.schedule()
        run = DITL(config, plan=plan, begin=BEGIN, end=settings["end"])
        assert run.calc()
        assert run.validate_plan_matches_execution() == []
        assert (
            sum(
                h.collection_seconds or 0
                for h in run.telemetry.housekeeping
                if not h.calibration
            )
            == 80 * MIN
        )

    @pytest.mark.parametrize("kind", ["local_search", "cp_sat"])
    def test_a_better_seed_retains_its_activity_reservations(self, kind):
        from conops.common import ObsType

        from .test_activity_safety import _planner

        scenario = program(TLE, hours=6)
        dispatched = _dispatch(scenario)
        config = scenario.make_config()
        targets = [*scenario.make_targets(config), *too_targets(config, scenario.toos)]
        scheduler_class, options = _planner(kind)
        scheduler = scheduler_class(
            config,
            targets,
            scenario.begin,
            scenario.end,
            activities=scenario.activities,
            start_plan=dispatched.plan,
            **options,
        )
        start = scheduler._start_from_priority_plan()
        assert scheduler.seed_score > scheduler.initial_score
        assert scheduler.start_score == scheduler.seed_score
        held = {
            e.obsid: e.activity_hold_begin
            for e in dispatched.plan
            if e.obstype == ObsType.ACTIVITY
        }
        assert held
        for block in scheduler._fixed:
            if block.is_activity:
                assert block.ready == held[block.entry.obsid]
        assert scheduler._decode(list(start.sequence)).final.score == start.final.score

    def test_a_seed_keeps_the_science_flown_before_a_slid_activity(self) -> None:
        """Dispatch lets an observation under way run on into a sliding
        activity's window and begins the activity when it ends. The seeded
        planner holds the activity where the start plan held it, later than
        the priority-first plan did, so that science decodes where it flew."""
        scenario = program(TLE, hours=24)
        dispatched = _dispatch(scenario)
        slid = {
            int(e.obsid): float(e.activity_hold_begin)
            for e in dispatched.plan
            if e.obstype == ObsType.ACTIVITY and e.activity_hold_begin is not None
        }
        before = [
            e
            for e in dispatched.plan
            if entry_obstype(e) in PLAN_SCIENCE_OBSTYPES
            and not e.calibration
            and any(
                activity.begin < float(e.end) <= slid[obsid]
                for obsid, activity in zip(
                    sorted(slid), scenario.activities, strict=False
                )
                if activity.slides
            )
        ]
        assert before, "the scenario no longer flies science into a slide window"
        config = scenario.make_config()
        targets = [*scenario.make_targets(config), *too_targets(config, scenario.toos)]
        scheduler = LocalSearchScheduler(
            config,
            targets,
            scenario.begin,
            scenario.end,
            activities=scenario.activities,
            start_plan=dispatched.plan,
            time_limit=0,
            max_iterations=0,
        )
        start = scheduler._start_from_priority_plan()
        decoded = {
            (int(b.entry.obsid), float(b.entry.begin))
            for b in start.final.timeline
            if not b.is_fixed
        }
        first = {}
        for e in sorted(dispatched.plan, key=lambda e: float(e.begin)):
            if entry_obstype(e) in PLAN_SCIENCE_OBSTYPES:
                first.setdefault((int(e.obsid), e.visit), float(e.begin))
        for entry in before:
            begin = first[(int(entry.obsid), entry.visit)]
            assert (int(entry.obsid), begin) in decoded


def test_a_plan_of_three_days_fills_every_day() -> None:
    """The program's calibrations and maintenance inherit their attitude.
    Several in a row once held one target's attitude for the hours they
    spanned, the block after them could be reached from no other, and a plan
    of three days placed 7 hours of science on its first day. Each is now
    held at a safe hold attitude where idle time comes before it, and every
    day holds about as much as a plan of one day does."""
    hours = 72
    scenario = program(TLE, hours=hours)
    config = scenario.make_config()
    plan = PriorityScheduler(
        config,
        scenario.make_targets(config),
        scenario.begin,
        scenario.end,
        activities=scenario.activities,
    ).schedule()
    start = scenario.begin.timestamp()
    per_day = [0.0] * (hours // 24)
    for entry in plan:
        if (
            entry.collection_begin is None
            or entry.collection_end is None
            or not 10000 <= int(entry.obsid) < 1_000_000
        ):
            continue
        day = int((float(entry.collection_begin) - start) // 86400)
        per_day[day] += float(entry.collection_end) - float(entry.collection_begin)
    assert min(per_day) > 12 * 3600


class TestProgramPlanIsDecoded:
    """Local search and CP-SAT start from the priority-first plan as the
    decoder reproduces it. The program scenario has activities that may
    begin late, and the decoding lost a tenth of the plan there."""

    @staticmethod
    def _started(hours: int) -> LocalSearchScheduler:
        scenario = program(TLE, hours=hours)
        config = scenario.make_config()
        scheduler = LocalSearchScheduler(
            config,
            scenario.make_targets(config),
            scenario.begin,
            scenario.end,
            activities=scenario.activities,
            time_limit=0,
        )
        scheduler._start_from_priority_plan()
        return scheduler

    @pytest.mark.parametrize("hours", [24, 48])
    def test_the_decoded_plan_scores_what_the_priority_plan_does(
        self, hours: int
    ) -> None:
        scheduler = self._started(hours)
        assert scheduler.start_score == pytest.approx(scheduler.initial_score)

    def test_no_block_begins_before_the_block_before_it_ends(self) -> None:
        """A visit moved later to make room for a snapshot ends later. The
        activity after it, which may begin late, begins when the visit now
        ends, not where it was held before the move."""
        scheduler = self._started(48)
        timeline = scheduler._greedy_timeline
        for before, block in zip(timeline, timeline[1:]):
            assert float(block.entry.begin) >= before.end - 1e-6
            assert block.ready >= before.end - 1e-6
