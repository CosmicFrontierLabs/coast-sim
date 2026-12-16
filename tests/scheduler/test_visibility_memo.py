"""Windows over the whole ephemeris are evaluated once for a constraint,
pointing and roll, and kept from entry to entry and plan to plan."""

from copy import deepcopy

import pytest

from conops.targets import Pointing
from conops.targets.plan_entry import PlanEntry

from .planning_scenario import BEGIN, HOUR, PATCH
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 8


@pytest.fixture
def evaluations(monkeypatch):  # type: ignore[no-untyped-def]
    """The pointings whose windows were evaluated, in order."""
    calls: list[tuple[float, float]] = []
    evaluate = PlanEntry._evaluated_windows

    def counted(self, *args):  # type: ignore[no-untyped-def]
        calls.append((self.ra, self.dec))
        return evaluate(self, *args)

    monkeypatch.setattr(PlanEntry, "_evaluated_windows", counted)
    return calls


def test_the_same_pointing_is_evaluated_once(evaluations) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    first = _target(config, 1, *PATCH[2])
    again = _target(config, 2, *PATCH[2])
    elsewhere = _target(config, 3, *PATCH[4])
    for target in (first, again, elsewhere):
        target.visibility()
    assert evaluations == [PATCH[2], PATCH[4]]
    assert again.windows == first.windows
    assert first.windows


def test_kept_windows_are_not_shared_lists(evaluations) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    first = _target(config, 1, *PATCH[2])
    again = _target(config, 2, *PATCH[2])
    first.visibility()
    kept = deepcopy(first.windows)
    first.windows[0][0] += HOUR
    again.visibility()
    assert again.windows == kept


def test_a_changed_constraint_is_evaluated_again(evaluations) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    target = _target(config, 1, *PATCH[2])
    target.visibility()
    wide = list(target.windows)
    config.constraint.sun_constraint.min_angle = 120
    config.constraint.invalidate_combined_constraint_cache()
    target.visibility()
    assert len(evaluations) == 2
    assert target.windows != wide


def test_another_roll_is_evaluated_again(evaluations) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    config.constraint.ignore_roll = False
    target = _target(config, 1, *PATCH[2])
    rolled = Pointing.model_validate(
        {**target.model_dump(), "config": config, "roll": 40.0}
    )
    target.visibility()
    rolled.visibility()
    assert len(evaluations) == 2


def test_another_ephemeris_starts_again(evaluations) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    target = _target(config, 1, *PATCH[2])
    target.visibility()
    other = _config(HOURS + 4)
    target.ephem = config.constraint.ephem = other.constraint.ephem
    target.visibility()
    assert len(evaluations) == 2
    assert target.windows[-1][1] > BEGIN.timestamp() + HOURS * HOUR


def test_a_span_of_the_ephemeris_is_not_kept(evaluations) -> None:  # type: ignore[no-untyped-def]
    config = _config(HOURS)
    target = _target(config, 1, *PATCH[2])
    begin = BEGIN.timestamp()
    target.visibility_in(begin, begin + HOUR)
    target.visibility_in(begin, begin + HOUR)
    assert len(evaluations) == 2
