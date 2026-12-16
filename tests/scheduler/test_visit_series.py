"""A visit series: visits a fixed interval apart whose first visit the
scheduler places. The later visits are due from when the first one began."""

from datetime import timedelta

import pytest

from conops import QueueDITL, create_ditl
from conops.config import SchedulerConfig, SchedulerKind, SchedulerMode
from conops.ditl import RollingHorizonDITL
from conops.schedulers import PriorityScheduler
from conops.targets import Pointing, Program, VisitSeries

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, planner, science_entries
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 8
END = BEGIN + timedelta(hours=HOURS)
SERIES = 2
VISIT = 20 * MIN
INTERVAL = 90 * MIN
SLACK = 20 * MIN
COUNT = 3
KINDS = ["priority", "local_search", "cp_sat"]


def _series(config, **series) -> Pointing:  # type: ignore[no-untyped-def]
    target = _target(config, SERIES, *PATCH[2], merit=90, minutes=VISIT / MIN)
    return Pointing.model_validate(
        {
            **target.model_dump(exclude={"exptime"}),
            "config": config,
            "visit_series": VisitSeries(
                interval_seconds=INTERVAL,
                count=COUNT,
                slack_seconds=SLACK,
                **series,
            ),
        }
    )


def _targets(config, **series):  # type: ignore[no-untyped-def]
    filler = _target(config, 100, *PATCH[4], merit=10, minutes=600, snapshot=20)
    return [_series(config, **series), filler]


def _visits(plan) -> list[float]:  # type: ignore[no-untyped-def]
    """When each whole visit of the series began collecting."""
    return sorted(
        float(e.collection_begin)
        for e in science_entries(plan)
        if int(e.obsid) == SERIES
        and e.collection_begin is not None
        and float(e.collection_end) - float(e.collection_begin) >= VISIT - 1
    )


def _assert_at_the_cadence(visits: list[float]) -> None:
    assert len(visits) == COUNT
    first = visits[0]
    for k, begin in enumerate(visits):
        assert first + k * INTERVAL <= begin <= first + k * INTERVAL + SLACK


def test_the_first_visit_spans_leave_every_visit_visible() -> None:
    series = VisitSeries(interval_seconds=9 * HOUR, count=4, slack_seconds=HOUR)
    visible = [(0.0, 20.0 * HOUR), (26.0 * HOUR, 40.0 * HOUR)]
    # A first visit from hour 7 to 8 is the only one with a visit 9, 18 and
    # 27 hours later, each with 3 hours of visibility ahead of it.
    assert series.first_visit_spans(visible, 3 * HOUR) == [(7.0 * HOUR, 8.0 * HOUR)]


def test_a_series_needs_slack_shorter_than_its_interval() -> None:
    with pytest.raises(ValueError, match="shorter than its interval"):
        VisitSeries(interval_seconds=HOUR, count=2, slack_seconds=HOUR)


def test_a_series_is_not_given_with_windows_or_a_deadline() -> None:
    config = _config(HOURS)
    series = VisitSeries(interval_seconds=INTERVAL, count=COUNT)
    with pytest.raises(ValueError, match="visit_series bounds its first visit"):
        Pointing(
            config=config,
            obsid=1,
            ra=10.0,
            dec=10.0,
            ss_min=VISIT,
            ss_max=VISIT,
            deadline=T0 + HOUR,
            visit_series=series,
        )


def test_dispatch_keeps_the_cadence_from_the_first_visit() -> None:
    config = _config(HOURS)
    targets = _targets(config)
    ditl = create_ditl(config, targets, BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    assert ditl.calc()
    visits = _visits(ditl.plan)
    _assert_at_the_cadence(visits)
    series = next(t for t in ditl.queue.targets if int(t.obsid) == SERIES)
    assert series.series_anchor == pytest.approx(visits[0], abs=120)
    assert len(series.visit_windows) == COUNT
    assert series.done
    assert ditl.validate_plan_matches_execution() == []


def test_dispatch_waits_for_the_series_earliest_start() -> None:
    config = _config(HOURS)
    targets = _targets(config, earliest_start=T0 + 2 * HOUR)
    ditl = create_ditl(config, targets, BEGIN, END)
    assert ditl.calc()
    visits = _visits(ditl.plan)
    _assert_at_the_cadence(visits)
    assert visits[0] >= T0 + 2 * HOUR


def test_one_plan_holds_every_visit_of_the_series() -> None:
    config = _config(HOURS)
    targets = _targets(config)
    plan = PriorityScheduler(config, targets, BEGIN, END, step_size=60).schedule()
    _assert_at_the_cadence(_visits(plan))
    # The plan leaves the series as it found it: not begun, with the one
    # window its first visit may begin in. The later windows are set when
    # the first visit is flown.
    series = targets[0]
    assert series.series_anchor is None
    assert len(series.visit_windows) == 1
    assert series.visit_windows[0].deadline > T0 + HOURS * HOUR


def test_a_plan_of_the_whole_series_is_flown_as_planned() -> None:
    config = _config(HOURS)
    config.scheduler = SchedulerConfig(
        mode=SchedulerMode.PLANNED, kind=SchedulerKind.PRIORITY, include_passes=False
    )
    targets = _targets(config)
    ditl = create_ditl(config, targets, BEGIN, END)
    ditl.step_size = 60
    assert ditl.calc()
    _assert_at_the_cadence(_visits(ditl.plan))
    assert ditl.validate_plan_matches_execution() == []


@pytest.mark.parametrize("kind", KINDS)
def test_rolling_plans_keep_the_cadence_from_the_first_visit(kind: str) -> None:
    scheduler, options = planner(kind)
    config = _config(HOURS)
    targets = _targets(config)
    ditl = RollingHorizonDITL(
        config,
        targets,
        begin=BEGIN,
        end=END,
        horizon=timedelta(hours=4),
        # No scheduled replan falls between the visits: the later visits are
        # planned because the series began.
        replan_interval=timedelta(hours=6),
        scheduler=scheduler,
        scheduler_options=options,
    )
    ditl.step_size = 60
    assert ditl.calc()
    _assert_at_the_cadence(_visits(ditl.plan))
    assert any(r.reason.value == "rapid" for r in ditl.replans)
    assert ditl.validate_plan_matches_execution() == []


def test_a_program_saves_the_series_without_windows(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    program = Program(name="series", begin=BEGIN, end=END, requests=[_series(config)])
    path = program.save(tmp_path / "program.json")
    request = Program.load(path).requests[0]
    assert isinstance(request, Pointing)
    assert request.visit_series == VisitSeries(
        interval_seconds=INTERVAL, count=COUNT, slack_seconds=SLACK
    )
    assert request.visit_windows == []
    assert request.series_anchor is None
    assert request.exptime == COUNT * VISIT
