"""Dispatch runs the admission check for a Target of Opportunity (ToO) that
would replace the observation in progress only if admission could accept it.
The check is not run for a ToO that does not fit in its category's time budget,
or for one whose next visit window has not opened. If the observation in
progress needs cleanup time, each check copies the whole queue, so a check
repeated at every step for a ToO that is refused each time is expensive."""

from datetime import timedelta

import pytest

from conops import QueueDITL, create_ditl
from conops.config.observation_categories import ObservationCategory
from conops.targets import TOORequest
from conops.targets.visits import cadence_windows

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, science_entries
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 6
END = BEGIN + timedelta(hours=HOURS)
TOO = 2
CAPPED = ObservationCategory(
    name="Capped", obsid_min=1, obsid_max=10, time_budget_seconds=50 * MIN
)


def _run(config, too: TOORequest, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Dispatch a long filler with ``too`` submitted; the run and the times at
    which admission was tried for a replacement of the observation under way."""
    filler = _target(config, 100, *PATCH[4], merit=10, minutes=300, snapshot=20)
    ditl = create_ditl(config, [filler], BEGIN, END)
    assert isinstance(ditl, QueueDITL)
    tries: list[float] = []
    fetch = QueueDITL._fetch_new_ppt

    def counted(self, utime, *args, **kwargs):  # type: ignore[no-untyped-def]
        # A replacement is admitted without commanding its slew.
        if kwargs.get("enqueue_slew") is False:
            tries.append(float(utime))
        return fetch(self, utime, *args, **kwargs)

    monkeypatch.setattr(QueueDITL, "_fetch_new_ppt", counted)
    ditl.submit_too(too)
    assert ditl.calc()
    return ditl, tries


def _too_science(ditl: QueueDITL) -> list[float]:
    return sorted(
        float(e.collection_begin)
        for e in science_entries(ditl.plan)
        if int(e.obsid) == TOO and e.collection_begin is not None
    )


def test_admission_is_not_tried_for_a_too_over_its_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(HOURS, categories=[CAPPED])
    # An hour is asked of a budget of 50 minutes: admission refuses it.
    request = _target(config, TOO, *PATCH[2], merit=1000, minutes=60)
    ditl, tries = _run(
        config, TOORequest(request=request, submit_time=T0 + 30 * MIN), monkeypatch
    )
    assert not _too_science(ditl)
    assert not tries


def test_admission_is_not_tried_before_a_too_visit_window_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(HOURS)
    request = _target(config, TOO, *PATCH[2], merit=1000, minutes=20)
    opens = T0 + 3 * HOUR
    request.visit_windows = cadence_windows(opens, 90 * MIN, 2, 30 * MIN)
    request.exptime = 2 * request.per_visit_seconds
    # Submitted hours before the first follow-up may begin.
    ditl, tries = _run(
        config, TOORequest(request=request, submit_time=T0 + 30 * MIN), monkeypatch
    )
    assert all(tried >= opens for tried in tries)
    collected = _too_science(ditl)
    assert len(collected) == 2
    for begin, window in zip(collected, request.visit_windows, strict=True):
        assert window.start <= begin <= window.deadline
