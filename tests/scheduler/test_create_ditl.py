"""create_ditl builds the simulation a configuration's scheduler section selects."""

import importlib.util
import math
from datetime import timedelta

import pytest
from rust_ephem import TLEEphemeris
from rust_ephem.constraints import SunConstraint

from conops import (
    DITL,
    QueueDITL,
    RollingHorizonDITL,
    angular_separation,
    create_ditl,
)
from conops.benchmark.reproducibility import execution_record
from conops.common import ObsType
from conops.config import (
    DataStorage,
    DataStore,
    HousekeepingData,
    MissionConfig,
    OnboardRecorder,
    Payload,
    ReplanSettings,
    SchedulerConfig,
    SchedulerKind,
    SchedulerMode,
    TargetConfig,
    Telescope,
)
from conops.config.observation_categories import ObservationCategory
from conops.schedulers import SCHEDULERS, LocalSearchScheduler, PriorityScheduler
from conops.targets import Pointing, visit_windows
from conops.targets.merit import MeritModel

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 2
END = BEGIN + timedelta(hours=HOURS)


def _setup(scheduler: SchedulerConfig) -> tuple[MissionConfig, list[Pointing]]:
    config = _config(HOURS)
    config.scheduler = scheduler
    targets = [
        _target(config, 100 + i, ra, dec, merit=90 - 10 * i, minutes=40)
        for i, (ra, dec) in enumerate(PATCH)
    ]
    return config, targets


def _run(ditl: QueueDITL | DITL | RollingHorizonDITL) -> None:
    assert ditl.calc()
    assert ditl.validate_plan_matches_execution() == []


class TestDispatch:
    def test_frame_adapter_is_shared_but_request_history_is_owned(self) -> None:
        from conops.config import Instrument, SpacecraftFrame

        config, targets = _setup(SchedulerConfig())
        config.spacecraft_bus.frame = SpacecraftFrame(
            boresight=(0, 0, 1), sun_side=(1, 0, 0)
        )
        config.payload = Payload(instruments=[Instrument(name="Camera")])
        target = targets[0]
        target.instrument_name = "Camera"
        mount = target.science_telescope()
        assert mount is not None
        run = create_ditl(config, [target], BEGIN, END)
        assert isinstance(run, QueueDITL)
        (queued,) = run.queue.targets
        assert queued.science_telescope() is mount
        assert queued.instrument_name == "Camera"
        assert queued.config is run.config
        queued.record_collection(T0 + 60, 60)
        assert queued.collected_seconds == 60
        assert target.collected_seconds == 0

    def test_execution_does_not_mutate_input_visit_history(self) -> None:
        config, _ = _setup(SchedulerConfig())
        target = Pointing(
            config=config,
            obsid=100,
            ra=PATCH[0][0],
            dec=PATCH[0][1],
            ss_min=5 * MIN,
            ss_max=5 * MIN,
            visit_windows=visit_windows([T0 + 20 * MIN, T0 + HOUR], 10 * MIN),
        )
        run = create_ditl(config, [target], BEGIN, END)
        _run(run)
        assert isinstance(run, QueueDITL)
        (executed,) = run.queue.targets
        assert executed.visits_done == frozenset({0, 1})
        assert target.visits_done == frozenset()
        assert not target.visit_complete(0)
        assert target.collected_seconds == 0
        assert target.exptime == 10 * MIN

    def test_a_target_can_name_a_plain_instrument(self) -> None:
        """A plain instrument has no mounting, so the queued target keeps its
        name and its science coordinates are the body attitude."""
        from conops.config import Instrument

        config, targets = _setup(SchedulerConfig())
        config.payload.instruments = [
            Instrument(name="Camera"),
            Telescope(name="Scope", boresight=(0.0, 0.0, 1.0)),
        ]
        targets[0].instrument_name = "Camera"

        ditl = create_ditl(config, targets[:1], BEGIN, END)

        assert isinstance(ditl, QueueDITL)
        queued = ditl.queue.targets[0]
        assert queued.instrument_name == "Camera"
        assert queued.science_telescope() is None
        assert not queued.uses_mounted_attitude()
        assert queued.target_body_attitude(0.0) == (
            targets[0].ra,
            targets[0].dec,
            0.0,
        )

    def test_queues_every_target_with_its_settings(self) -> None:
        config, targets = _setup(SchedulerConfig())
        targets[0].deadline = T0 + 30 * MIN
        targets[1].earliest_start = T0 + 20 * MIN
        # Merit is what counts, not the legacy fom, which is not kept in step.
        targets[2].merit = 33.0

        ditl = create_ditl(config, targets, BEGIN, END)

        assert isinstance(ditl, QueueDITL)
        queued = {int(t.obsid): t for t in ditl.queue.targets}
        assert set(queued) == {int(t.obsid) for t in targets}
        assert [queued[int(t.obsid)].merit for t in targets] == [
            t.merit for t in targets
        ]
        assert queued[102].merit == 33.0
        assert queued[100].deadline == T0 + 30 * MIN
        assert queued[101].earliest_start == T0 + 20 * MIN
        assert queued[100].exptime == targets[0].exptime
        _run(ditl)

    def test_queued_targets_keep_their_observation_history(self) -> None:
        monitor_category = ObservationCategory(
            name="Monitor", obsid_min=1, obsid_max=2, cadence_seconds=HOUR
        )
        config = _config(
            HOURS,
            weights=TargetConfig(cadence_weight=50),
            categories=[monitor_category],
        )
        monitor = _target(config, 1, *PATCH[0], merit=60, minutes=40)
        # Observed for 5 minutes, ending 10 minutes before the run starts.
        monitor.record_collection(T0 - 10 * MIN, 5 * MIN)

        ditl = create_ditl(config, [monitor], BEGIN, END)

        assert isinstance(ditl, QueueDITL)
        (queued,) = ditl.queue.targets
        assert queued is not monitor
        assert queued.collected_seconds == 5 * MIN
        assert queued.last_collection_time == T0 - 10 * MIN
        assert queued.exptime == 35 * MIN
        assert queued.exporig == 40 * MIN
        # Ten minutes into its hourly cadence, not due as if never observed.
        cadence = MeritModel(config).value_terms(queued, T0).cadence
        assert cadence == pytest.approx(50 * (10 * MIN) / HOUR)

    def test_a_target_from_an_earlier_run_is_not_left_invisible(self) -> None:
        """A target not visible during one run is ranked by its merit in the
        next, not by the penalty the queue gave it while hidden."""
        config = _config(HOURS)
        target = _target(config, 1, 30, 40, merit=60, minutes=40, snapshot=5, ss_min=1)
        split = BEGIN + timedelta(minutes=10)
        first = create_ditl(config, [target], BEGIN, split)
        _run(first)
        assert isinstance(first, QueueDITL)
        (previous,) = first.queue.targets
        assert previous.collected_seconds == 0  # Not visible in the first run.
        assert previous.merit == 60

        second = create_ditl(config, first.queue.targets, split, END)
        _run(second)

        assert isinstance(second, QueueDITL)
        (queued,) = second.queue.targets
        assert queued.collected_seconds == 40 * MIN

    def test_a_target_from_an_earlier_run_does_not_keep_its_bonus(self) -> None:
        """A target selected with a cadence bonus is ranked by its merit in the
        next run, not by the value it was selected with."""
        monitor_category = ObservationCategory(
            name="Monitor", obsid_min=1, obsid_max=2, cadence_seconds=HOUR
        )
        config = _config(
            HOURS,
            weights=TargetConfig(cadence_weight=1),
            categories=[monitor_category],
        )
        monitor = _target(config, 1, *PATCH[0], merit=60, minutes=60, snapshot=5)
        monitor.record_collection(T0 - HOUR, 5 * MIN)
        split = BEGIN + timedelta(minutes=8)
        first = create_ditl(config, [monitor], BEGIN, split)
        _run(first)
        assert isinstance(first, QueueDITL)
        (previous,) = first.queue.targets
        assert previous.merit_breakdown is not None
        assert previous.merit_breakdown.value == pytest.approx(61)
        assert previous.merit == 60
        fresh = _target(config, 3, *PATCH[1], merit=60.5, minutes=20, snapshot=5)

        second = create_ditl(config, [previous, fresh], split, END)
        _run(second)

        assert isinstance(second, QueueDITL)
        science = [e for e in second.plan if e.obstype != ObsType.GSP]
        assert int(science[0].obsid) == 3

    def test_a_target_made_with_only_a_merit_is_ranked_by_it(self) -> None:
        """Not by the default of fom, the legacy name of merit."""
        config, _ = _setup(SchedulerConfig())
        lower = Pointing(ra=PATCH[0][0], dec=PATCH[0][1], obsid=100, merit=50)
        higher = Pointing(ra=PATCH[1][0], dec=PATCH[1][1], obsid=101, merit=60)
        for target in (lower, higher):
            target.exptime = 20 * MIN

        ditl = create_ditl(config, [lower, higher], BEGIN, END)
        _run(ditl)

        science = [e for e in ditl.plan if e.obstype != ObsType.GSP]
        assert [int(e.obsid) for e in science[:2]] == [101, 100]

    def test_a_target_made_without_a_config_is_queued(self) -> None:
        config, _ = _setup(SchedulerConfig())
        bare = Pointing(ra=PATCH[0][0], dec=PATCH[0][1], obsid=100, merit=50)
        bare.exptime = 20 * MIN

        ditl = create_ditl(config, [bare], BEGIN, END)

        assert isinstance(ditl, QueueDITL)
        (queued,) = ditl.queue.targets
        assert queued.windows
        _run(ditl)

    def test_queued_targets_use_the_simulation_ephemeris(self) -> None:
        """Targets made with the configuration's ephemeris, run with a new one
        for the next day, are visible during the run, not the day before."""
        config, targets = _setup(SchedulerConfig())
        begin = BEGIN + timedelta(days=1)
        end = begin + timedelta(hours=HOURS)
        ephem = TLEEphemeris(
            tle="examples/example.tle", begin=begin, end=end, step_size=60
        )

        ditl = create_ditl(config, targets, begin, end, ephem=ephem)

        assert isinstance(ditl, QueueDITL)
        for queued in ditl.queue.targets:
            assert queued.ephem is ephem
            assert queued.windows
            assert all(
                begin.timestamp() <= start and stop <= end.timestamp()
                for start, stop in queued.windows
            )
        _run(ditl)

    def test_the_run_leaves_the_targets_passed_in_unchanged(self) -> None:
        config, targets = _setup(SchedulerConfig())

        ditl = create_ditl(config, targets, BEGIN, END)
        _run(ditl)

        assert isinstance(ditl, QueueDITL)
        assert sum(t.collected_seconds for t in ditl.queue.targets) > 0
        assert all(t.collected_seconds == 0 for t in targets)
        assert all(t.exptime == 40 * MIN for t in targets)


class TestPlanned:
    @pytest.mark.parametrize(
        ("scheduler", "name"),
        [
            (SchedulerConfig(mode=SchedulerMode.PLANNED), "priority"),
            (
                SchedulerConfig(
                    mode=SchedulerMode.PLANNED,
                    kind=SchedulerKind.LOCAL_SEARCH,
                    time_limit=600,
                    max_iterations=50,
                ),
                "local_search",
            ),
        ],
    )
    def test_builds_and_executes_the_configured_plan(
        self, scheduler: SchedulerConfig, name: str
    ) -> None:
        config, targets = _setup(scheduler)

        ditl = create_ditl(config, targets, BEGIN, END)

        assert isinstance(ditl, DITL)
        assert ditl.plan.metadata is not None
        assert ditl.plan.metadata["scheduler"] == name
        assert len(ditl.plan) > 0
        _run(ditl)

    @pytest.mark.skipif(
        importlib.util.find_spec("ortools") is None, reason="needs OR-Tools"
    )
    def test_cp_sat_scheduler(self) -> None:
        config, targets = _setup(
            SchedulerConfig(
                mode=SchedulerMode.PLANNED,
                kind=SchedulerKind.CP_SAT,
                solver_time_limit=3,
                workers=1,
                seed=1,
            )
        )

        ditl = create_ditl(config, targets, BEGIN, END)

        assert ditl.plan.metadata is not None
        assert ditl.plan.metadata["scheduler"] == "cp_sat"
        _run(ditl)

    @pytest.mark.skipif(
        importlib.util.find_spec("ortools") is None, reason="needs OR-Tools"
    )
    def test_a_configured_deterministic_budget_repeats_the_plan(self) -> None:
        """The notebooks set the planner through the configuration: the
        deterministic budget set there, with one worker and a seed, gives
        the same plan twice."""
        plans = []
        for _ in range(2):
            config, targets = _setup(
                SchedulerConfig(
                    mode=SchedulerMode.PLANNED,
                    kind=SchedulerKind.CP_SAT,
                    solver_time_limit=30,
                    solver_deterministic_time=0.5,
                    workers=1,
                    seed=1,
                )
            )
            ditl = create_ditl(config, targets, BEGIN, END)
            plans.append(
                [(int(e.obsid), float(e.begin), float(e.end)) for e in ditl.plan]
            )
        assert plans[0] and plans[0] == plans[1]

    def test_without_passes_the_plan_has_none(self) -> None:
        config, targets = _setup(
            SchedulerConfig(mode=SchedulerMode.PLANNED, include_passes=False)
        )

        ditl = create_ditl(config, targets, BEGIN, END)

        assert all(e.obstype.name != "GSP" for e in ditl.plan)
        _run(ditl)


class TestRolling:
    def test_passes_the_replanning_settings_through(self) -> None:
        config, targets = _setup(
            SchedulerConfig(
                mode=SchedulerMode.ROLLING,
                kind=SchedulerKind.LOCAL_SEARCH,
                include_passes=False,
                time_limit=600,
                max_iterations=20,
                replanning=ReplanSettings(
                    horizon_seconds=5400,
                    replan_interval_seconds=1800,
                    commit_lead_time_seconds=600,
                    rapid_replans=False,
                    allow_interrupts=False,
                ),
            )
        )

        ditl = create_ditl(config, targets, BEGIN, END)

        assert isinstance(ditl, RollingHorizonDITL)
        assert ditl.horizon == timedelta(minutes=90)
        assert ditl.replan_interval == timedelta(minutes=30)
        assert ditl.commit_lead_time == timedelta(minutes=10)
        assert not ditl.rapid_replans and not ditl.allow_interrupts
        assert not ditl.include_passes
        assert ditl.scheduler is LocalSearchScheduler
        assert ditl.scheduler_options == {
            "successor_retries": 3,
            "time_limit": 600,
            "max_iterations": 20,
        }
        _run(ditl)
        assert len(ditl.replans) == 4


class TestRuntimeBinding:
    """Targets loaded from JSON have no configuration attached; every mode
    gives them the simulation's, so they keep the telescope they ask for."""

    def _loaded_targets(
        self, scheduler: SchedulerConfig
    ) -> tuple[MissionConfig, list[Pointing]]:
        config, targets = _setup(scheduler)
        config.payload = Payload(
            instruments=[
                Telescope(name="Front", boresight=(1.0, 0.0, 0.0)),
                Telescope(name="Rear", boresight=(-1.0, 0.0, 0.0)),
            ]
        )
        for target in targets:
            target.instrument_name = "Rear"
        loaded = [Pointing.model_validate_json(t.model_dump_json()) for t in targets]
        assert all(target.config is None for target in loaded)
        return config, loaded

    @staticmethod
    def _instruments(ditl: DITL | RollingHorizonDITL) -> set[str | None]:
        return {e.instrument_name for e in ditl.plan if e.obstype != ObsType.GSP}

    def test_planned_targets_keep_their_telescope(self) -> None:
        config, targets = self._loaded_targets(
            SchedulerConfig(mode=SchedulerMode.PLANNED)
        )

        ditl = create_ditl(config, targets, BEGIN, END)

        assert isinstance(ditl, DITL)
        assert len(ditl.plan) > 0
        assert self._instruments(ditl) == {"Rear"}
        # The targets passed in are left as they were.
        assert all(target.config is None for target in targets)
        _run(ditl)

    def test_rolling_targets_keep_their_telescope(self) -> None:
        config, targets = self._loaded_targets(
            SchedulerConfig(mode=SchedulerMode.ROLLING, include_passes=False)
        )

        ditl = create_ditl(config, targets, BEGIN, END)
        _run(ditl)

        assert isinstance(ditl, RollingHorizonDITL)
        assert self._instruments(ditl) == {"Rear"}
        # Rolling replanning updates the targets passed in.
        assert sum(target.collected_seconds for target in targets) > 0


class TestDefaults:
    def test_horizon_defaults_to_the_ephemeris(self) -> None:
        config, targets = _setup(SchedulerConfig(mode=SchedulerMode.PLANNED))

        ditl = create_ditl(config, targets)

        assert ditl.begin == BEGIN
        assert ditl.end == END

    def test_requires_an_ephemeris(self) -> None:
        config, targets = _setup(SchedulerConfig())
        config.constraint.ephem = None

        with pytest.raises(ValueError, match="ephemeris"):
            create_ditl(config, targets, BEGIN, END)


class TestResourceIsolation:
    @pytest.mark.parametrize("named", [False, True])
    @pytest.mark.parametrize("mode", list(SchedulerMode))
    def test_factory_owns_resource_state_and_preserves_configured_initial_values(
        self, mode: SchedulerMode, named: bool
    ) -> None:
        config = _config(1)
        config.scheduler.mode = mode
        config.scheduler.kind = SchedulerKind.PRIORITY
        config.scheduler.include_passes = False
        config.battery.charge_level = 0.8 * config.battery.watthour
        config.recorder.current_volume_gb = 12.0
        if named:
            names = [instrument.name for instrument in config.payload.instruments]
            config.data_storage = DataStorage(
                stores={
                    "science": DataStore(
                        owner="payload",
                        recorder=OnboardRecorder(
                            capacity_gb=1000, current_volume_gb=12
                        ),
                    ),
                    "bus": DataStore(
                        owner="spacecraft_bus",
                        recorder=OnboardRecorder(capacity_gb=100, current_volume_gb=3),
                    ),
                },
                bus_housekeeping="bus",
                instrument_science=dict.fromkeys(names, "science"),
                instrument_housekeeping=dict.fromkeys(names, "bus"),
                downlinks=[],
            )
        # Exercise the view cache too: copied views must refer to their own stores.
        initial_volumes = {
            name: view.recorder.current_volume_gb
            for name, view in config.recorder_views().items()
        }
        first = create_ditl(config, begin=BEGIN, end=BEGIN + timedelta(hours=1))
        first.battery.charge_level = 0.4 * first.battery.watthour
        for view in first.config.recorder_views().values():
            view.recorder.add_data(10.0)
        second = create_ditl(config, begin=BEGIN, end=BEGIN + timedelta(hours=1))
        assert second.battery.battery_level == pytest.approx(0.8)
        assert config.battery.battery_level == pytest.approx(0.8)
        for name, view in second.config.recorder_views().items():
            assert view.recorder.current_volume_gb == initial_volumes[name]
            assert (
                config.recorder_views()[name].recorder.current_volume_gb
                == initial_volumes[name]
            )
            assert (
                first.config.recorder_views()[name].recorder.current_volume_gb
                == initial_volumes[name] + 10
            )

    def test_reusing_configuration_repeats_the_actual_dispatch_execution(self) -> None:
        config = _config(1)
        config.scheduler.mode = SchedulerMode.DISPATCH
        config.scheduler.include_passes = False
        config.battery.charge_level = 0.8 * config.battery.watthour
        config.recorder.current_volume_gb = 12.0
        config.spacecraft_bus.data_generation = HousekeepingData(rate_gbps=0.001)
        target = _target(config, 701, *PATCH[0], minutes=10)
        records = []
        for _ in range(2):
            run = create_ditl(
                config, targets=[target], begin=BEGIN, end=BEGIN + timedelta(hours=1)
            )
            assert isinstance(run, QueueDITL)
            assert run.battery.battery_level == pytest.approx(0.8)
            assert run.recorder.current_volume_gb == 12.0
            assert run.calc()
            assert run.recorder.current_volume_gb > 12.0
            assert run.battery.battery_level < 0.8
            records.append(execution_record(run, completed=True))
        assert records[0] == records[1]
        assert config.battery.battery_level == pytest.approx(0.8)
        assert config.recorder.current_volume_gb == 12.0


@pytest.mark.parametrize(
    "scheduler",
    [SchedulerConfig(), SchedulerConfig(mode=SchedulerMode.PLANNED)],
    ids=["dispatch", "planned"],
)
def test_an_instrument_behind_a_telescope_points_with_its_mounting(
    scheduler: SchedulerConfig,
) -> None:
    """A plain instrument that observes through a telescope has the
    telescope's boresight, 4 degrees from the spacecraft boresight here,
    pointed at its target. The run executes that attitude, and the
    telemetry gives the telescope's line of sight beside the spacecraft
    boresight's."""
    from conops.config import Instrument

    config, targets = _setup(scheduler)
    tilt = math.radians(4.0)
    scope = Telescope(name="Scope", boresight=(math.cos(tilt), 0.0, math.sin(tilt)))
    config.payload.instruments = [scope, Instrument(name="Camera", telescope="Scope")]
    target = targets[0]
    target.instrument_name = "Camera"

    ditl = create_ditl(config, [target], BEGIN, END)

    _run(ditl)
    (entry,) = (e for e in ditl.plan.entries if e.obstype == ObsType.AT)
    assert entry.instrument_name == "Camera"
    assert entry.science_telescope() is scope
    assert entry.uses_mounted_attitude()
    collecting = [s for s in ditl.telemetry.housekeeping if s.collection_seconds]
    assert collecting
    for sample in collecting:
        assert sample.ra is not None and sample.dec is not None
        assert sample.telescope_ra is not None and sample.telescope_dec is not None
        assert angular_separation(
            sample.telescope_ra, sample.telescope_dec, target.ra, target.dec
        ) == pytest.approx(0.0, abs=1e-3)
        assert angular_separation(
            sample.ra, sample.dec, target.ra, target.dec
        ) == pytest.approx(4.0, abs=1e-3)
        assert sample.sun_angle_deg is not None
        assert sample.telescope_sun_angle_deg is not None
        assert sample.telescope_sun_angle_deg != pytest.approx(
            sample.sun_angle_deg, abs=1e-3
        )


def _sun_angles_observed(
    scheduler: SchedulerConfig,
    imaging: SunConstraint | None = None,
    safety: SunConstraint | None = None,
) -> tuple[float, float] | None:
    """The Sun angles of the telescope's line of sight and of the spacecraft
    boresight where one target is first observed through a telescope 4
    degrees from the boresight, or None where it is not observed."""
    from conops.config import Instrument

    config, targets = _setup(scheduler)
    tilt = math.radians(4.0)
    config.payload.instruments = [
        Telescope(name="Scope", boresight=(math.cos(tilt), math.sin(tilt), 0.0)),
        Instrument(name="Camera", telescope="Scope"),
    ]
    config.constraint.sun_constraint = imaging
    config.constraint.anti_sun_constraint = None
    config.constraint.safety_constraint = safety
    targets[0].instrument_name = "Camera"
    ditl = create_ditl(config, targets[:1], BEGIN, END)
    # Start away from the Sun, so the run does not begin inside a Sun cone
    # on the spacecraft boresight.
    ditl.acs.ra, ditl.acs.dec = 36.0, 14.0
    assert ditl.calc()
    for sample in ditl.telemetry.housekeeping:
        if sample.collection_seconds:
            assert sample.telescope_sun_angle_deg is not None
            assert sample.sun_angle_deg is not None
            return sample.telescope_sun_angle_deg, sample.sun_angle_deg
    return None


def _between_the_axes(scheduler: SchedulerConfig) -> float:
    """A Sun angle between the telescope's and the spacecraft boresight's
    where the target is observed with no Sun cone."""
    free = _sun_angles_observed(scheduler)
    assert free is not None
    telescope, boresight = free
    assert boresight - telescope > 3.0
    return (telescope + boresight) / 2


@pytest.mark.parametrize(
    "scheduler",
    [SchedulerConfig(), SchedulerConfig(mode=SchedulerMode.PLANNED)],
    ids=["dispatch", "planned"],
)
def test_an_imaging_sun_cone_is_about_the_telescopes_line_of_sight(
    scheduler: SchedulerConfig,
) -> None:
    """With the telescope 4 degrees from the spacecraft boresight, a Sun
    cone between the two axes' Sun angles forbids the target as an imaging
    constraint, which is about the telescope's line of sight."""
    between = _between_the_axes(scheduler)

    assert (
        _sun_angles_observed(scheduler, imaging=SunConstraint(min_angle=between))
        is None
    )


def test_a_safety_sun_cone_is_about_the_spacecraft_boresight() -> None:
    """The same cone as the safety constraint, which is about the spacecraft
    boresight, allows the target. Dispatch only: a planned run plans from
    the default starting attitude, which points at the Sun and so lies
    inside any Sun cone on the spacecraft boresight."""
    scheduler = SchedulerConfig()
    between = _between_the_axes(scheduler)

    kept = _sun_angles_observed(scheduler, safety=SunConstraint(min_angle=between))
    assert kept is not None
    assert kept[1] >= between


def test_without_a_mounted_telescope_the_line_of_sight_is_the_boresight() -> None:
    config, targets = _setup(SchedulerConfig())

    ditl = create_ditl(config, targets[:1], BEGIN, END)

    _run(ditl)
    for sample in ditl.telemetry.housekeeping:
        assert (sample.telescope_ra, sample.telescope_dec) == (sample.ra, sample.dec)
        assert sample.telescope_sun_angle_deg == sample.sun_angle_deg


def test_registry_covers_every_scheduler_kind() -> None:
    assert set(SCHEDULERS) == set(SchedulerKind)
    assert SCHEDULERS[SchedulerKind.PRIORITY] is PriorityScheduler
