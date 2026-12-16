"""Test fixtures for queue subsystem tests."""

from collections.abc import Callable, Generator
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import rust_ephem
from astropy.time import Time  # type: ignore[import-untyped]

from conops import (
    DAY_SECONDS,
    AttitudeControlSystem,
    Constraint,
    DumbQueueScheduler,
    MissionConfig,
    QueueDITL,
    Slew,
    SolarArrayDriveState,
)
from conops.config import ObservationTiming, TargetConfig
from conops.config.observation_categories import ObservationCategories
from conops.targets.plan import Plan


class DummyEphemeris:
    """Minimal mock ephemeris for testing."""

    def __init__(self) -> None:
        self.step_size = 3600.0  # Use 1 hour steps for faster tests
        # Cover 2018 day 331 (Nov 27) for 1 day
        base_time = datetime(2018, 11, 27, tzinfo=timezone.utc)
        # timestamp must be a list of datetime objects for helper functions
        # Use 1 hour steps: 24 steps for 1 day
        self.timestamp = [
            base_time + timedelta(seconds=i * 3600)
            for i in range(25)  # 24 hours + 1 for end time
        ]
        # Add earth and sun attributes for ACS initialization (legacy SkyCoord style)
        self.earth = [Mock(ra=Mock(deg=0.0), dec=Mock(deg=0.0)) for _ in range(25)]
        self.sun = [Mock(ra=Mock(deg=45.0), dec=Mock(deg=23.5)) for _ in range(25)]
        # New direct array access (rust-ephem 0.3.0+)
        self.earth_ra_deg = [0.0] * 25
        self.earth_dec_deg = [0.0] * 25
        self.sun_ra_deg = [45.0] * 25
        self.sun_dec_deg = [23.5] * 25
        # Mock position/velocity data for roll calculation
        self.sun_pv = Mock(position=np.array([[1.5e8, 0.0, 0.0]] * 25))
        self.gcrs_pv = Mock(position=np.array([[0.0, 0.0, 6378.0]] * 25))

    def index(self, time: Any) -> Literal[0]:
        """Mock index method."""
        return 0

    def in_eclipse(self, utime: float) -> bool:
        """Mock eclipse check - always return False (in sunlight)."""
        return False


# Register as a virtual subclass so isinstance checks (e.g. Slew's pydantic
# field) pass without implementing every abstract Ephemeris member.
rust_ephem.Ephemeris.register(DummyEphemeris)


@pytest.fixture
def mock_ephem() -> DummyEphemeris:
    """Create a mock ephemeris object."""
    return DummyEphemeris()


@pytest.fixture
def mock_config() -> Mock:
    """Create a mock config with all required subsystems."""
    config = Mock()
    config.__class__ = MissionConfig

    # Mock constraint
    config.constraint = Mock()
    config.constraint.__class__ = Constraint
    config.constraint.ephem = DummyEphemeris()
    config.constraint.constraint = None  # no combined rust-ephem constraint in tests
    config.constraint.roll_dependent_constraint = None
    config.constraint.hardware_safety_constraint_config = None
    config.constraint.panel_constraint = Mock()
    config.constraint.panel_constraint.solar_panel = Mock()
    config.constraint.orbit_constraint = None
    config.constraint.in_constraint = Mock(return_value=False)
    config.constraint.in_sun = Mock(return_value=False)
    config.constraint.in_earth = Mock(return_value=False)
    config.constraint.in_panel = Mock(return_value=False)
    config.constraint.in_moon = Mock(return_value=False)
    config.constraint.in_anti_sun = Mock(return_value=False)
    config.constraint.in_orbit = Mock(return_value=False)
    config.constraint.in_star_tracker_hard = Mock(return_value=False)
    config.constraint.in_star_tracker_soft = Mock(return_value=False)
    config.constraint.in_radiator_hard = Mock(return_value=False)
    config.constraint.in_telescope_hard = Mock(return_value=False)
    config.constraint.in_ground_contact = Mock(return_value=False)
    config.constraint.in_eclipse = Mock(return_value=False)
    default_scope_config = MissionConfig()
    config.attitude_constraint_scopes_for_mode = Mock(
        side_effect=default_scope_config.attitude_constraint_scopes_for_mode
    )
    config.constraint.instantaneous_field_of_regard = Mock(return_value=1.234)

    # Mock battery
    config.battery = Mock()
    config.battery.battery_level = 0.8
    config.battery.battery_alert = False
    config.battery.below_minimum_charge_level = False
    config.battery.charge_state = 0  # NOT_CHARGING
    config.battery.max_depth_of_discharge = 0.3
    config.battery.drain = Mock()
    config.battery.charge = Mock()

    # Mock recorder
    config.recorder = Mock()
    config.recorder.current_volume_gb = 10.0
    config.recorder.yellow_threshold = 0.7
    config.recorder.red_threshold = 0.9
    config.recorder.get_fill_fraction = Mock(return_value=0.3)
    config.recorder.get_alert_level = Mock(return_value=0)
    config.recorder.add_data = Mock()
    config.recorder.remove_data = Mock(return_value=0.0)
    config.recorder.transfer = Mock(return_value=0.0)

    # Mock spacecraft bus
    config.spacecraft_bus = Mock()
    config.spacecraft_bus.power = Mock(return_value=50.0)
    config.spacecraft_bus.star_trackers = Mock()
    config.spacecraft_bus.star_trackers.num_trackers = Mock(return_value=0)
    config.spacecraft_bus.radiators = Mock()
    config.spacecraft_bus.radiators.num_radiators = Mock(return_value=0)
    config.spacecraft_bus.attitude_control = Mock()
    config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg = None
    config.spacecraft_bus.attitude_control.__class__ = AttitudeControlSystem
    config.spacecraft_bus.attitude_control.predict_slew = Mock(
        return_value=(10.0, [])
    )  # Return (distance, path)
    config.spacecraft_bus.attitude_control.slew_time = Mock(
        return_value=100.0
    )  # Return slew time in seconds
    config.spacecraft_bus.attitude_control.slew_accuracy = 0.01
    config.spacecraft_bus.attitude_control.max_slew_rate = 10.0
    config.spacecraft_bus.attitude_control.max_slew_rate_body = None
    config.spacecraft_bus.attitude_control.slew_acceleration_body = None
    config.spacecraft_bus.attitude_control.slew_acceleration = 0.5
    config.spacecraft_bus.attitude_control.settle_time = 0.0
    config.spacecraft_bus.attitude_control.idle_min_hold_s = 300.0
    config.spacecraft_bus.attitude_control.effective_max_slew_rate = Mock(
        side_effect=lambda _axis=None: float(
            config.spacecraft_bus.attitude_control.max_slew_rate
        )
    )
    config.spacecraft_bus.attitude_control.motion_time = Mock(
        side_effect=lambda distance, _axis=None: float(
            config.spacecraft_bus.attitude_control.slew_time(distance)
        )
    )
    config.spacecraft_bus.attitude_control.s_of_t = Mock(
        side_effect=lambda distance, tau, _axis=None: (
            0.0
            if config.spacecraft_bus.attitude_control.motion_time(distance) <= 0
            else float(distance)
            * min(
                1.0,
                float(tau)
                / config.spacecraft_bus.attitude_control.motion_time(distance),
            )
        )
    )

    # Mock fault management
    config.fault_management = Mock()
    config.fault_management.new_run.side_effect = lambda: Mock(
        check=Mock(), safe_mode_requested=False, events=[]
    )
    # MissionConfig's init_fault_management_defaults model_validator re-runs
    # whenever this config is embedded as a nested pydantic field elsewhere
    # (e.g. on PlanEntry.config) and iterates fault_management.thresholds.
    config.fault_management.thresholds = []

    # Mock payload
    config.payload = Mock()
    config.payload.observation_timing = ObservationTiming()
    config.payload.power = Mock(return_value=30.0)
    config.housekeeping_generated = Mock(return_value=0.0)
    config.science_generated = Mock(return_value=1.0)

    # Mock solar panel
    config.solar_panel = Mock()
    config.solar_panel.panels = []
    config.solar_panel.optimal_charging_pointing = Mock(return_value=(45.0, 23.5))
    config.solar_panel.illumination_and_power = Mock(return_value=(0.5, 100.0))
    drive_state = SolarArrayDriveState(angles_deg=())
    config.solar_panel.initial_drive_state = Mock(return_value=drive_state)
    config.solar_panel.evaluate_executed_attitude = Mock(
        return_value=(0.5, 100.0, drive_state)
    )

    # Mock ground stations
    config.ground_stations = Mock()

    # Scheduling parameters and observation categories (merit model inputs)
    config.targets = TargetConfig()
    config.observation_categories = ObservationCategories()

    return config


@pytest.fixture
def queue_ditl(mock_config: Mock, mock_ephem: DummyEphemeris) -> QueueDITL:
    """Create a QueueDITL instance with mocked dependencies."""
    with (
        patch("conops.Queue") as mock_queue_class,
        patch("conops.PassTimes") as mock_passtimes,
        patch("conops.ACS") as mock_acs_class,
    ):
        # Mock PassTimes
        mock_pt = Mock()
        mock_pt.passes = []
        mock_pt.dropped_overlapping_passes = []
        mock_pt.dropped_constraint_passes = []
        mock_pt.get = Mock()
        mock_pt.check_pass_timing = Mock(
            return_value={"start_pass": None, "end_pass": False, "updated_pass": None}
        )
        mock_pt.current_pass = Mock(return_value=None)
        mock_pt.next_pass = Mock(return_value=None)  # No upcoming passes by default
        mock_passtimes.return_value = mock_pt

        # Mock ACS
        mock_acs = Mock()
        mock_acs.ephem = mock_ephem
        mock_acs.slewing = False
        mock_acs.inpass = False
        mock_acs.saa = None
        mock_acs.pointing = Mock(return_value=(0.0, 0.0, 0.0, 0))
        mock_acs.enqueue_command = Mock()
        mock_acs.command_queue = []
        mock_acs.passrequests = mock_pt
        mock_acs.slew_dists = []
        mock_acs.executed_commands = []
        mock_acs.readmission_requests = []
        mock_acs._executor = None
        mock_acs.last_slew = None
        mock_acs.current_slew = None  # No active slew by default
        mock_acs.current_pass = None  # No acquired contact by default
        mock_acs.ra = 0.0  # Current pointing RA
        mock_acs.dec = 0.0  # Current pointing Dec
        mock_acs.roll = 0.0
        mock_acs.motion_ready_time = Mock(side_effect=lambda time: time)
        mock_acs.predicted_attitude = Mock(
            side_effect=lambda time: (
                (
                    mock_acs.last_slew.endra,
                    mock_acs.last_slew.enddec,
                    mock_acs.last_slew.endroll,
                )
                if mock_acs.last_slew is not None
                and time >= mock_acs.last_slew.slewstart + mock_acs.last_slew.slewtime
                else (mock_acs.ra, mock_acs.dec, mock_acs.roll)
            )
        )
        # Set acsmode to a real ACSMode enum value for logging
        from conops import ACSMode

        mock_acs.acsmode = ACSMode.IDLE
        mock_acs.get_mode = Mock(return_value=ACSMode.IDLE)
        mock_acs.in_safe_mode = False
        mock_acs.in_eclipse = False
        # Add star tracker attributes for Housekeeping telemetry
        mock_acs.configure_mock(
            star_tracker_status=[True, True, True],
            star_tracker_hard_violations=0,
            star_tracker_soft_violations=False,
            star_tracker_functional_count=3,  # Assume 3 functional star trackers by default
            radiator_hard_violations=0,
            telescope_hard_violations=0,
            radiator_sun_exposure=0.0,
            radiator_earth_exposure=0.0,
            radiator_heat_dissipation_w=0.0,
            solar_array_drive_state=SolarArrayDriveState(angles_deg=()),
        )
        # Mock the helper methods used in _fetch_new_ppt
        mock_target_request = Mock()
        mock_target_request.next_vis = Mock(return_value=1000.0)
        mock_acs._create_target_request = Mock(return_value=mock_target_request)
        mock_acs._initialize_slew_positions = Mock(return_value=True)
        mock_acs._is_slew_valid = Mock(return_value=True)
        mock_acs._calculate_slew_timing = Mock(return_value=1000.0)
        mock_acs_class.return_value = mock_acs

        # Mock solar panel in config (not ACS)
        mock_config.solar_panel.illumination_and_power = Mock(return_value=(0.5, 100.0))

        # Mock Queue
        mock_queue = Mock()
        mock_queue.get = Mock(return_value=None)
        mock_queue.targets = []
        mock_queue_class.return_value = mock_queue

        ditl = QueueDITL(
            config=mock_config,
            ephem=cast(Any, mock_ephem),
            queue=mock_queue,
        )
        ditl.acs = mock_acs

        return ditl


@pytest.fixture
def mock_ephemeris() -> Mock:
    """Create a mock ephemeris object."""
    ephem = Mock()
    # 24 hours of data starting 2021-01-04
    start_time = Time("2021-01-04 00:00:00", scale="utc").unix
    timestamps = np.arange(start_time, start_time + DAY_SECONDS, 60)
    ephem.timestamp = Mock()
    ephem.timestamp.unix = timestamps
    return ephem


class MockPointing:
    """Mock Pointing class for testing."""

    def __init__(
        self,
        targetid: int = 1,
        ra: float = 45.0,
        dec: float = 30.0,
        merit: float = 100.0,
        ss_min: int = 300,
        ss_max: int = 600,
        name: str = "",
    ) -> None:
        self.targetid = targetid
        self.ra = ra
        self.dec = dec
        self.merit = merit
        self.ss_min = ss_min  # Minimum exposure time
        self.ss_max = ss_max  # Maximum exposure time
        self.name = name or f"Target_{targetid}"
        self.done = False
        self.roll = 0.0
        self.slewtime = 0
        self.begin = 0
        self.end = 0

    def calc_slewtime(
        self, ra_from: float, dec_from: float, roll_from: float | None = None
    ) -> None:
        """Calculate slew time from prior position."""
        dist = np.sqrt((self.ra - ra_from) ** 2 + (self.dec - dec_from) ** 2)
        self.slewtime = max(0, int(dist / 0.5))  # Slew rate of 0.5 deg/sec

    def visible(self, start_time: float, end_time: float) -> bool:
        """Check if target is visible during time window."""
        # Mock: always visible unless explicitly marked invisible
        return getattr(self, "_visible", True)


@pytest.fixture
def mock_queue(mock_ephemeris: Mock) -> Mock:
    """Create a mock queue with sample targets."""
    queue = Mock()
    queue.ephem = mock_ephemeris
    queue.targets = []

    # Add sample targets
    target1 = MockPointing(targetid=1, ra=45.0, dec=30.0, merit=100, ss_min=300)
    target2 = MockPointing(targetid=2, ra=90.0, dec=-45.0, merit=90, ss_min=300)
    target3 = MockPointing(targetid=3, ra=180.0, dec=60.0, merit=80, ss_min=300)

    queue.targets = [target1, target2, target3]
    queue.__len__ = Mock(return_value=len(queue.targets))
    queue.__getitem__ = Mock(side_effect=lambda i: queue.targets[i])

    def mock_get(
        ra: float,
        dec: float,
        utime: float,
        roll: float | None = None,
    ) -> MockPointing | None:
        """Mock get method that returns next available target."""
        for target in queue.targets:
            if not target.done and target.merit > 0:
                target.calc_slewtime(ra, dec)
                if target.visible(utime, utime + target.slewtime + target.ss_max):
                    target.begin = int(utime)
                    target.end = int(utime + target.slewtime + target.ss_max)
                    return cast(MockPointing, target)
        return None

    def mock_meritsort(ra: float, dec: float) -> None:
        """Mock meritsort to sort by merit."""
        queue.targets.sort(key=lambda x: x.merit, reverse=True)

    queue.get = mock_get
    queue.meritsort = mock_meritsort
    queue.reset = Mock()

    return queue


@pytest.fixture
def scheduler(mock_queue: Mock, mock_ephemeris: Mock) -> DumbQueueScheduler:
    """Create a DumbQueueScheduler instance."""
    begin = datetime(2021, 1, 4, tzinfo=timezone.utc)
    end = begin + timedelta(days=1)
    scheduler = DumbQueueScheduler(queue=mock_queue, begin=begin, end=end)
    scheduler.queue.ephem = mock_ephemeris
    # Override get to return None for basic tests
    cast(Any, scheduler.queue).get = Mock(return_value=None)
    return scheduler


@pytest.fixture
def mock_pointing() -> Callable[..., Mock]:
    """Fixture to create a mock pointing object."""

    def _mock_pointing(
        targetid: int,
        ra: float,
        dec: float,
        merit: float,
        ss_min: int | None = None,
    ) -> Mock:
        pointing = Mock()
        pointing.targetid = targetid
        pointing.ra = ra
        pointing.dec = dec
        pointing.merit = merit
        if ss_min is not None:
            pointing.ss_min = ss_min
        pointing.done = False
        return pointing

    return _mock_pointing


@pytest.fixture
def make_target(mock_pointing: Callable[..., Mock]) -> Callable[..., Any]:
    """Return a factory to create targets quickly."""

    def _make(
        targetid: int = 1,
        ra: float = 45.0,
        dec: float = 30.0,
        merit: float = 100,
        ss_min: int = 300,
    ) -> Any:
        t = mock_pointing(targetid=targetid, ra=ra, dec=dec, merit=merit, ss_min=ss_min)
        t.done = False
        return t

    return _make


@pytest.fixture
def make_targets(make_target: Callable[..., Any]) -> Callable[..., list[Any]]:
    """Return a factory to create a list of targets."""

    def _make_many(count: int = 3, start_ra: float = 45.0) -> list[Any]:
        targets = []
        for i in range(count):
            ra = (start_ra + i * 45) % 360
            dec = -45 + i * 30
            targets.append(
                make_target(targetid=i + 1, ra=ra, dec=dec, merit=100 - i, ss_min=300)
            )
        return targets

    return _make_many


@pytest.fixture
def queue_get_from_list() -> Callable[..., list[tuple[float, float]]]:
    """
    Fixture returning a helper to set scheduler.queue.get to pop entries
    from a provided list. Returns the recorded positions list if tracking
    is enabled.
    """

    def _set_queue_get(
        scheduler: Any,
        targets: list[Any],
        track_positions: bool = False,
    ) -> list[tuple[float, float]]:
        call_count = {"count": 0}
        positions: list[tuple[float, float]] = []

        def getter(
            ra: float,
            dec: float,
            utime: float,
            roll: float | None = None,
        ) -> Any:
            if track_positions:
                positions.append((ra, dec))
            if call_count["count"] < len(targets):
                res = targets[call_count["count"]]
                res.done = False
                call_count["count"] += 1
                return res
            return None

        cast(Any, scheduler.queue).get = getter
        return positions

    return _set_queue_get


@pytest.fixture
def scheduler_2022_100_len2(mock_queue: Mock) -> DumbQueueScheduler:
    plan = Plan()
    begin = datetime(2022, 4, 10, tzinfo=timezone.utc)
    end = begin + timedelta(days=2)
    return DumbQueueScheduler(queue=mock_queue, plan=plan, begin=begin, end=end)


# TOO-related fixtures for reducing test code duplication


@pytest.fixture
def standard_too_params() -> dict[str, Any]:
    """Standard TOO parameters used in many tests."""
    return {
        "obsid": 1000001,
        "ra": 180.0,
        "dec": 45.0,
        "merit": 10000.0,
        "exptime": 3600,
        "name": "Test TOO",
    }


@pytest.fixture
def submitted_too(
    queue_ditl: QueueDITL,
    standard_too_params: dict[str, Any],
) -> Any:
    """A QueueDITL instance with a standard TOO already submitted."""
    return queue_ditl.submit_too(**standard_too_params)


@pytest.fixture
def low_merit_current_ppt(queue_ditl: QueueDITL) -> Any:
    """Create a current pointing object with low merit for TOO interrupt tests."""
    from conops import Pointing

    ppt = Pointing(
        config=queue_ditl.config,
        ra=0.0,
        dec=0.0,
        obsid=1,
        name="Current obs",
        fom=100.0,  # Lower merit than typical TOO
        merit=100.0,  # Lower merit than typical TOO
    )
    ppt.exptime = 1800
    queue_ditl.ppt = ppt
    return ppt


@pytest.fixture
def mock_pointing_visibility() -> Generator[Mock, None, None]:
    """Mock patch for Pointing.visibility method."""
    with patch("conops.targets.pointing.Pointing.visibility") as mock_visibility:
        mock_visibility.return_value = None  # visibility() just populates windows
        yield mock_visibility


@pytest.fixture
def mock_pointing_visible() -> Generator[Mock, None, None]:
    """Mock patch for Pointing.visible method."""
    with patch("conops.targets.pointing.Pointing.visible") as mock_visible:
        mock_visible.return_value = True  # Default to visible
        yield mock_visible


@pytest.fixture
def mock_terminate_ppt() -> Generator[Mock, None, None]:
    """Mock patch for QueueDITL._terminate_ppt method."""
    with patch("conops.QueueDITL._terminate_ppt") as mock_terminate:
        yield mock_terminate


@pytest.fixture
def mock_fetch_new_ppt() -> Generator[Mock, None, None]:
    """Mock patch for QueueDITL._fetch_new_ppt method."""
    with patch("conops.QueueDITL._fetch_new_ppt") as mock_fetch:
        yield mock_fetch


@pytest.fixture
def basic_too_request() -> Any:
    """Create a basic TOORequest object with standard parameters."""
    from conops.ditl import TOORequest

    return TOORequest(
        obsid=1000001,
        ra=180.0,
        dec=45.0,
        merit=10000.0,
        exptime=3600,
        name="GRB 250101A",
    )


@pytest.fixture
def custom_too_request() -> Any:
    """Create a TOORequest object with custom submit_time and executed=True."""
    from conops.ditl import TOORequest

    return TOORequest(
        obsid=1000002,
        ra=90.0,
        dec=-30.0,
        merit=5000.0,
        exptime=1800,
        name="Test TOO",
        submit_time=1234567890.0,
        executed=True,
    )


@pytest.fixture
def unix_timestamp_too(queue_ditl: QueueDITL) -> Any:
    """A QueueDITL instance with a TOO submitted using Unix timestamp."""
    submit_time = 1640995200.0  # 2022-01-01 00:00:00 UTC
    return queue_ditl.submit_too(
        obsid=1000002,
        ra=90.0,
        dec=-30.0,
        merit=5000.0,
        exptime=1800,
        name="Scheduled TOO",
        submit_time=submit_time,
    )


@pytest.fixture
def mock_too_interrupt_success(
    queue_ditl: QueueDITL,
    mock_pointing_visibility: Mock,
    mock_pointing_visible: Mock,
    mock_terminate_ppt: Mock,
    mock_fetch_new_ppt: Mock,
) -> Generator[dict[str, Mock], None, None]:
    """Combined mock setup for successful TOO interrupt tests.

    The mocked fetch admits the first queue target that is not held out.
    """
    mock_pointing_visibility.return_value = None  # visibility() just populates windows
    mock_pointing_visible.return_value = True  # Target is visible

    def admit_first_offered(
        utime: float, ra: float, dec: float, *, enqueue_slew: bool = True
    ) -> Mock:
        queue_ditl.ppt = next(
            (target for target in queue_ditl.queue.targets if not target.done), None
        )
        return Mock(spec=Slew)

    mock_fetch_new_ppt.side_effect = admit_first_offered
    with patch("conops.QueueDITL._command_ppt_slew") as mock_command:
        yield {
            "visibility": mock_pointing_visibility,
            "visible": mock_pointing_visible,
            "terminate": mock_terminate_ppt,
            "fetch": mock_fetch_new_ppt,
            "command": mock_command,
        }


@pytest.fixture
def mock_too_interrupt_no_current_obs(
    mock_pointing_visibility: Mock,
    mock_pointing_visible: Mock,
    mock_fetch_new_ppt: Mock,
) -> dict[str, Mock]:
    """Combined mock setup for TOO interrupt tests with no current observation."""
    mock_pointing_visibility.return_value = None  # visibility() just populates windows
    mock_pointing_visible.return_value = True  # Target is visible
    return {
        "visibility": mock_pointing_visibility,
        "visible": mock_pointing_visible,
        "fetch": mock_fetch_new_ppt,
    }


@pytest.fixture
def queue_ditl_no_queue_log(
    mock_config: Mock,
    mock_ephem: DummyEphemeris,
) -> QueueDITL:
    """Create a QueueDITL instance with a queue that has no log initially."""
    with (
        patch("conops.Queue") as mock_queue_class,
        patch("conops.PassTimes") as mock_passtimes,
        patch("conops.ACS") as mock_acs_class,
    ):
        # Mock PassTimes
        mock_pt = Mock()
        mock_pt.passes = []
        mock_pt.dropped_constraint_passes = []
        mock_pt.get = Mock()
        mock_pt.check_pass_timing = Mock(
            return_value={"start_pass": None, "end_pass": False, "updated_pass": None}
        )
        mock_pt.current_pass = Mock(return_value=None)
        mock_pt.next_pass = Mock(return_value=None)  # No upcoming passes by default
        mock_passtimes.return_value = mock_pt

        # Mock ACS
        mock_acs = Mock()
        mock_acs.ephem = mock_ephem
        mock_acs.slewing = False
        mock_acs.inpass = False
        mock_acs.saa = None
        mock_acs.pointing = Mock(return_value=(0.0, 0.0, 0.0, 0))
        mock_acs.enqueue_command = Mock()
        mock_acs.command_queue = []
        mock_acs.passrequests = mock_pt
        mock_acs.slew_dists = []
        mock_acs.last_slew = None
        mock_acs.current_slew = None  # No active slew by default
        mock_acs.current_pass = None  # No acquired contact by default
        mock_acs.ra = 0.0  # Current pointing RA
        mock_acs.dec = 0.0  # Current pointing Dec
        mock_acs.roll = 0.0
        mock_acs.motion_ready_time = Mock(side_effect=lambda time: time)
        mock_acs.predicted_attitude = Mock(
            side_effect=lambda time: (
                (
                    mock_acs.last_slew.endra,
                    mock_acs.last_slew.enddec,
                    mock_acs.last_slew.endroll,
                )
                if mock_acs.last_slew is not None
                and time >= mock_acs.last_slew.slewstart + mock_acs.last_slew.slewtime
                else (mock_acs.ra, mock_acs.dec, mock_acs.roll)
            )
        )
        # Set acsmode to a real ACSMode enum value for logging
        from conops import ACSMode

        mock_acs.acsmode = ACSMode.IDLE
        mock_acs.get_mode = Mock(return_value=ACSMode.IDLE)
        mock_acs.in_safe_mode = False
        mock_acs.in_eclipse = False
        # Add star tracker attributes for Housekeeping telemetry
        mock_acs.configure_mock(
            star_tracker_hard_violations=0,
            star_tracker_soft_violations=False,
            star_tracker_functional_count=3,  # Assume 3 functional star trackers by default
        )
        # Mock the helper methods used in _fetch_new_ppt
        mock_target_request = Mock()
        mock_target_request.next_vis = Mock(return_value=1000.0)
        mock_acs._create_target_request = Mock(return_value=mock_target_request)
        mock_acs._initialize_slew_positions = Mock(return_value=True)
        mock_acs._is_slew_valid = Mock(return_value=True)
        mock_acs._calculate_slew_timing = Mock(return_value=1000.0)
        mock_acs_class.return_value = mock_acs

        # Mock solar panel in config (not ACS)
        mock_config.solar_panel.illumination_and_power = Mock(return_value=(0.5, 100.0))

        # Mock Queue with no log initially
        mock_queue = Mock()
        mock_queue.get = Mock(return_value=None)
        mock_queue.log = None  # Explicitly set log to None
        mock_queue_class.return_value = mock_queue

        ditl = QueueDITL(
            config=mock_config,
            ephem=cast(Any, mock_ephem),
            queue=mock_queue,
        )
        ditl.acs = mock_acs

        return ditl


@pytest.fixture
def queue_ditl_acs_no_ephem(
    mock_config: Mock,
    mock_ephem: DummyEphemeris,
) -> QueueDITL:
    """Create a QueueDITL instance where ACS initially has no ephem."""
    with (
        patch("conops.Queue") as mock_queue_class,
        patch("conops.PassTimes") as mock_passtimes,
        patch("conops.ACS") as mock_acs_class,
    ):
        # Mock PassTimes
        mock_pt = Mock()
        mock_pt.passes = []
        mock_pt.dropped_constraint_passes = []
        mock_pt.get = Mock()
        mock_pt.check_pass_timing = Mock(
            return_value={"start_pass": None, "end_pass": False, "updated_pass": None}
        )
        mock_pt.next_pass = Mock(return_value=None)  # No upcoming passes by default
        mock_passtimes.return_value = mock_pt

        # Mock ACS with no ephem initially
        mock_acs = Mock()
        mock_acs.ephem = None  # ACS has no ephem initially
        mock_acs.slewing = False
        mock_acs.inpass = False
        mock_acs.saa = None
        mock_acs.pointing = Mock(return_value=(0.0, 0.0, 0.0, 0))
        mock_acs.enqueue_command = Mock()
        mock_acs.command_queue = []
        mock_acs.passrequests = mock_pt
        mock_acs.slew_dists = []
        mock_acs.last_slew = None
        mock_acs.current_slew = None  # No active slew by default
        mock_acs.current_pass = None  # No acquired contact by default
        mock_acs.ra = 0.0  # Current pointing RA
        mock_acs.dec = 0.0  # Current pointing Dec
        mock_acs.roll = 0.0
        mock_acs.motion_ready_time = Mock(side_effect=lambda time: time)
        mock_acs.predicted_attitude = Mock(
            side_effect=lambda time: (
                (
                    mock_acs.last_slew.endra,
                    mock_acs.last_slew.enddec,
                    mock_acs.last_slew.endroll,
                )
                if mock_acs.last_slew is not None
                and time >= mock_acs.last_slew.slewstart + mock_acs.last_slew.slewtime
                else (mock_acs.ra, mock_acs.dec, mock_acs.roll)
            )
        )
        # Set acsmode to a real ACSMode enum value for logging
        from conops import ACSMode

        mock_acs.acsmode = ACSMode.IDLE
        mock_acs.get_mode = Mock(return_value=ACSMode.IDLE)
        mock_acs.in_safe_mode = False
        mock_acs.in_eclipse = False
        # Add star tracker attributes for Housekeeping telemetry
        mock_acs.configure_mock(
            star_tracker_hard_violations=0,
            star_tracker_soft_violations=False,
            star_tracker_functional_count=3,  # Assume 3 functional star trackers by default
        )
        # Mock the helper methods used in _fetch_new_ppt
        mock_target_request = Mock()
        mock_target_request.next_vis = Mock(return_value=1000.0)
        mock_acs._create_target_request = Mock(return_value=mock_target_request)
        mock_acs._initialize_slew_positions = Mock(return_value=True)
        mock_acs._is_slew_valid = Mock(return_value=True)
        mock_acs._calculate_slew_timing = Mock(return_value=1000.0)
        mock_acs_class.return_value = mock_acs

        # Mock solar panel in config (not ACS)
        mock_config.solar_panel.illumination_and_power = Mock(return_value=(0.5, 100.0))

        # Mock Queue
        mock_queue = Mock()
        mock_queue.get = Mock(return_value=None)
        mock_queue_class.return_value = mock_queue

        ditl = QueueDITL(
            config=mock_config,
            ephem=cast(Any, mock_ephem),
            queue=mock_queue,
        )
        ditl.acs = mock_acs

        return ditl
