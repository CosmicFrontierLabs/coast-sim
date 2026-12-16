"""Slews and rolls a planner has worked out are kept through the passes of
one plan, and a slew path between two attitudes is sampled once."""

from datetime import timedelta

import pytest
from rust_ephem import SunConstraint

from conops.common.vector import quaternion_slew_path
from conops.schedulers import PriorityScheduler
from conops.schedulers import context as scheduling_context
from conops.schedulers.context import SchedulingContext

from .planning_scenario import BEGIN, HOUR, PATCH, T0, patch_targets
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 6
END = BEGIN + timedelta(hours=HOURS)


def _context(config) -> SchedulingContext:  # type: ignore[no-untyped-def]
    return SchedulingContext(config, BEGIN, END, step_size=60)


@pytest.fixture
def rolls(monkeypatch):  # type: ignore[no-untyped-def]
    """The directions and times a roll was worked out for, in order."""
    calls: list[tuple[float, float, float]] = []
    worked_out = scheduling_context.optimum_roll

    def counted(ra, dec, utime, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append((ra, dec, utime))
        return worked_out(ra, dec, utime, *args, **kwargs)

    monkeypatch.setattr(scheduling_context, "optimum_roll", counted)
    return calls


def test_a_roll_is_worked_out_once_for_a_direction_and_time(rolls) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    ctx = _context(config)
    target = _target(config, 1, *PATCH[2])
    same_place = _target(config, 2, *PATCH[2])
    first = ctx.optimum_roll(target, T0 + HOUR)
    assert ctx.optimum_roll(target, T0 + HOUR) == first
    assert ctx.optimum_roll(same_place, T0 + HOUR) == first
    ctx.optimum_roll(target, T0 + 2 * HOUR)
    ctx.optimum_roll(_target(config, 3, *PATCH[4]), T0 + HOUR)
    assert rolls == [
        (*PATCH[2], T0 + HOUR),
        (*PATCH[2], T0 + 2 * HOUR),
        (*PATCH[4], T0 + HOUR),
    ]


def test_a_target_with_its_own_constraint_has_its_own_roll(rolls) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    ctx = _context(config)
    target = _target(config, 1, *PATCH[2])
    own = _target(config, 2, *PATCH[2])
    own.extra_constraint = SunConstraint(min_angle=50)
    ctx.optimum_roll(target, T0 + HOUR)
    ctx.optimum_roll(own, T0 + HOUR)
    assert len(rolls) == 2


def test_the_passes_of_a_plan_share_slews_and_rolls() -> None:
    config = _config(HOURS)
    scheduler = PriorityScheduler(config, patch_targets(config), BEGIN, END)
    scheduler.schedule()
    first = scheduler.ctx
    assert first._slew_cache
    scheduler._reserve_fixed()
    assert scheduler.ctx is not first
    assert scheduler.ctx._slew_cache is first._slew_cache
    assert scheduler.ctx._roll_memo is first._roll_memo


def test_another_span_starts_its_own_slews() -> None:
    config = _config(HOURS)
    scheduler = PriorityScheduler(config, patch_targets(config), BEGIN, END)
    scheduler.schedule()
    first = scheduler.ctx
    scheduler.end = END - timedelta(hours=1)
    scheduler._reserve_fixed()
    assert scheduler.ctx._slew_cache is not first._slew_cache


def test_a_slew_path_is_returned_as_its_own_lists() -> None:
    path = quaternion_slew_path(10.0, 20.0, 5.0, 40.0, -10.0, 30.0, steps=20)
    kept = [list(axis) for axis in path]
    path[0][0] += 1.0
    path[2].clear()
    again = quaternion_slew_path(10.0, 20.0, 5.0, 40.0, -10.0, 30.0, steps=20)
    assert [list(axis) for axis in again] == kept
    assert all(isinstance(axis, list) for axis in again)
