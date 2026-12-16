"""An activity in an instrument's internal mode, such as a calibration behind
a closed shutter, is taken beside another instrument's observation instead of
as a block of its own."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from conops import QueueDITL, create_ditl
from conops.config import Instrument, InstrumentMode, MissionConfig, Payload
from conops.targets import Plan, Pointing, ScheduledActivity

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, make_config, make_target

HOURS = 8
END = BEGIN + timedelta(hours=HOURS)
CALIBRATION = "Lamp calibration"
IMAGER, SPECTROGRAPH = "Imager", "Spectrograph"
LAMP_W, IDLE_W = 70.0, 40.0


def _config() -> MissionConfig:
    config = make_config(HOURS, open_sky=True)
    config.payload = Payload(
        instruments=[
            Instrument(
                name=IMAGER,
                modes=[
                    InstrumentMode(name="IDLE", power_w=10.0),
                    InstrumentMode(name="SCIENCE", power_w=20.0),
                ],
            ),
            Instrument(
                name=SPECTROGRAPH,
                modes=[
                    InstrumentMode(name="IDLE", power_w=IDLE_W),
                    InstrumentMode(name="SCIENCE", power_w=50.0),
                    InstrumentMode(name="lamp", power_w=LAMP_W, internal=True),
                    InstrumentMode(name="sky_flat", power_w=LAMP_W),
                ],
            ),
        ]
    )
    return config


def _targets(config: MissionConfig, instrument: str = IMAGER) -> list[Pointing]:
    targets = [
        make_target(config, k, *PATCH[k], merit=m, minutes=60)
        for k, m in zip((1, 2, 3), (60, 50, 40), strict=True)
    ]
    for target in targets:
        target.instrument_modes = {instrument: "SCIENCE"}
    return targets


def _calibration(**changes: object) -> ScheduledActivity:
    """Twenty minutes, due two hours in, taken in parallel from the start."""
    values: dict[str, object] = {
        "name": CALIBRATION,
        "begin": T0 + 2 * HOUR,
        "duration_seconds": 20 * MIN,
        "instrument_modes": {SPECTROGRAPH: "lamp"},
        "data_gb": 2.0,
        "for_instrument": SPECTROGRAPH,
        "parallel_lead_seconds": 2 * HOUR,
    }
    values.update(changes)
    return ScheduledActivity(**values)  # type: ignore[arg-type]


def _dispatch(activity: ScheduledActivity, instrument: str = IMAGER) -> QueueDITL:
    config = _config()
    ditl = create_ditl(
        config, _targets(config, instrument), BEGIN, END, activities=[activity]
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


def _blocks(plan: Plan) -> list[float]:
    return [float(e.end) - float(e.begin) for e in plan if e.name == CALIBRATION]


def _taken(ditl: QueueDITL) -> float:
    return sum(
        float(r["end"]) - float(r["begin"])  # type: ignore[arg-type]
        for r in ditl.parallel_activities
    )


class TestTheRule:
    def test_a_parallel_activity_names_its_instrument_and_its_mode(self) -> None:
        with pytest.raises(ValidationError):
            _calibration(for_instrument=None)
        with pytest.raises(ValidationError):
            _calibration(instrument_modes={IMAGER: "SCIENCE"})

    def test_a_dump_or_a_safe_hold_is_not_taken_in_parallel(self) -> None:
        for kind in ("desaturation", "safe_hold"):
            with pytest.raises(ValidationError):
                _calibration(**{kind: True})

    def test_the_settled_condition_belongs_to_a_parallel_activity(self) -> None:
        with pytest.raises(ValidationError):
            ScheduledActivity(
                name="x", begin=T0, duration_seconds=600, settled_seconds=60
            )

    def test_the_mode_must_be_internal(self) -> None:
        with pytest.raises(ValueError, match="internal"):
            _dispatch(_calibration(instrument_modes={SPECTROGRAPH: "sky_flat"}))


class TestDispatch:
    def test_taken_beside_another_instruments_observation(self) -> None:
        ditl = _dispatch(_calibration())
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)
        assert ditl.parallel_activities[-1]["completed"] is True
        hosts = [e for e in ditl.plan if e.parallel_activities]
        assert hosts and all(e.obstype.name == "AT" for e in hosts)
        for host in hosts:
            for stretch in host.parallel_activities:
                assert stretch.instrument_modes == {SPECTROGRAPH: "lamp"}
                assert float(host.collection_begin) <= stretch.begin  # type: ignore[arg-type]
                assert stretch.end <= float(host.collection_end)  # type: ignore[arg-type]
        assert sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(2.0)

    def test_the_host_keeps_its_science_and_the_mode_is_recorded(self) -> None:
        plain = _dispatch(
            ScheduledActivity(name="none", begin=T0 + 7.9 * HOUR, duration_seconds=60)
        )
        ditl = _dispatch(_calibration())
        science = lambda d: sum(  # noqa: E731
            float(e.end) - float(e.begin) for e in d.plan if e.obstype.name == "AT"
        )
        assert science(ditl) >= science(plain)
        modes = ditl.telemetry.housekeeping.instrument_modes
        lamp = [m for m in modes if m and m.get(SPECTROGRAPH) == "lamp"]
        assert len(lamp) == 20
        assert all(m[IMAGER] == "SCIENCE" for m in lamp)

    def test_not_taken_while_its_own_instrument_observes(self) -> None:
        ditl = _dispatch(_calibration(), instrument=SPECTROGRAPH)
        assert _taken(ditl) == 0.0
        assert _blocks(ditl.plan) == [20 * MIN]

    def test_not_taken_before_its_lead(self) -> None:
        ditl = _dispatch(
            _calibration(parallel_lead_seconds=30 * MIN, slide_seconds=90 * MIN)
        )
        assert ditl.parallel_activities
        assert min(float(r["begin"]) for r in ditl.parallel_activities) >= (  # type: ignore[arg-type]
            T0 + 90 * MIN
        )

    def test_what_is_left_at_its_start_is_held_as_the_block(self) -> None:
        """The observation under way ends before the activity is done; the
        block holds the rest."""
        ditl = _dispatch(
            _calibration(parallel_lead_seconds=10 * MIN, slide_seconds=5 * MIN)
        )
        taken = _taken(ditl)
        assert 0.0 < taken < 20 * MIN
        assert sum(_blocks(ditl.plan)) == pytest.approx(20 * MIN - taken)

    def test_waits_for_the_spacecraft_to_settle(self) -> None:
        settled = _dispatch(_calibration(settled_seconds=30 * MIN))
        assert settled.parallel_activities
        first = settled.parallel_activities[0]
        host = next(e for e in settled.plan if int(e.obsid) == first["host_obsid"])
        stopped = float(host.begin) + float(host.slewtime)
        assert float(first["begin"]) >= stopped + 30 * MIN  # type: ignore[arg-type]


def _rolling(activity: ScheduledActivity, instrument: str = IMAGER):  # type: ignore[no-untyped-def]
    from conops.config import ReplanSettings, SchedulerConfig, SchedulerKind
    from conops.config import SchedulerMode as Mode

    config = _config()
    config.scheduler = SchedulerConfig(
        mode=Mode.ROLLING,
        kind=SchedulerKind.PRIORITY,
        replanning=ReplanSettings(
            horizon_seconds=HOURS * HOUR,
            replan_interval_seconds=HOURS * HOUR,
            commit_lead_time_seconds=10 * MIN,
        ),
    )
    ditl = create_ditl(
        config, _targets(config, instrument), BEGIN, END, activities=[activity]
    )
    ditl.step_size = 60
    assert ditl.calc()
    return ditl


class TestAPlannedRun:
    def test_taken_beside_the_observation_and_its_block_left_out(self) -> None:
        ditl = _rolling(_calibration())
        assert _blocks(ditl.plan) == []
        assert _taken(ditl) == pytest.approx(20 * MIN)
        assert ditl.parallel_activities[-1]["completed"] is True
        hosts = [e for e in ditl.plan if e.parallel_activities]
        assert hosts
        assert sum(
            s.data_gb for e in hosts for s in e.parallel_activities
        ) == pytest.approx(2.0)
        # The time of the block is planned again.
        assert any(r.reason.value == "rapid" for r in ditl.replans)

    def test_held_as_a_block_while_its_own_instrument_observes(self) -> None:
        ditl = _rolling(_calibration(), instrument=SPECTROGRAPH)
        assert ditl.parallel_activities == []
        # One block: the hold, and the slew to it.
        (block,) = _blocks(ditl.plan)
        assert block >= 20 * MIN

    def test_the_mode_must_be_internal(self) -> None:
        with pytest.raises(ValueError, match="internal"):
            _rolling(_calibration(instrument_modes={SPECTROGRAPH: "sky_flat"}))
