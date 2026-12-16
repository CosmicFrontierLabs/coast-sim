from typing import TYPE_CHECKING, cast

import rust_ephem

from ..common import (
    ACSCommandType,
    ACSMode,
    DITLEventType,
    ObsType,
    dtutcfromtimestamp,
    unixtime2date,
)
from ..common.numerics import (
    ANGLE_TOLERANCE_DEG,
    ATTITUDE_TOLERANCE_DEG,
    POLE_DEC_DEG,
    REST_RATE_DEG_S,
)
from ..common.vector import (
    _quaternion_delta,
    attitude_to_quat,
    quaternion_attitude_delta,
    sort_by_angular_separation,
)
from ..config import (
    AttitudeConstraintScope,
    AttitudeControlSystem,
    MissionConfig,
    SolarArrayDriveState,
    SolarPanelSet,
    SpacecraftFrame,
    Telescope,
)
from ..config.constraint import (
    attitude_constraint_names_for_scopes,
    attitude_constraint_scope_label,
    in_attitude_constraint_scopes,
)
from ..simulation.passes import PassTimes
from ..simulation.roll import optimum_body_roll, optimum_instrument_roll
from .acs_command import ACSCommand
from .attitude import (
    Attitude,
    AttitudeExecutionError,
    AttitudeExecutor,
    AttitudeState,
    AttitudeTrajectory,
)
from .emergency_charging import EmergencyCharging
from .momentum import StoredMomentumTracker
from .momentum_budget import MomentumBudget
from .passes import Pass
from .slew import Slew
from .target_tracking import TRACK_SAMPLE_SECONDS, target_tracking

if TYPE_CHECKING:
    from ..ditl.ditl_log import DITLLog
    from ..targets import PlanEntry, Pointing


IDLE_OBSID = 0
IDLE_SAFE_ATTITUDE_GRID_STEP_DEG = 15
_INITIAL_POINTING_CANDIDATES = 50
"""Idle hold candidates tried for the pointing a run starts at, where the
default one cannot be held."""
_PREPARED_ATTITUDE_TOLERANCE_DEG = 1e-8


class ACS:
    """
    Queue-driven state machine for spacecraft Attitude Control System (ACS).

    The ACS manages spacecraft pointing through a command queue, where each command
    represents a state transition (slew, pass, return to pointing, etc.). The state
    machine processes commands at their scheduled execution times and maintains
    current pointing state.
    """

    ephem: rust_ephem.Ephemeris
    slew_dists: list[float]
    obstype: ObsType
    acsmode: ACSMode
    command_queue: list[ACSCommand]
    executed_commands: list[ACSCommand]
    current_slew: Slew | None
    last_ppt: Slew | None
    last_slew: Slew | None
    in_eclipse: bool
    star_tracker_hard_violations: int
    star_tracker_soft_violations: bool
    star_tracker_functional_count: int
    star_tracker_status: list[bool]
    radiator_hard_violations: int
    telescope_hard_violations: int
    radiator_sun_exposure: float
    radiator_earth_exposure: float
    radiator_heat_dissipation_w: float
    science_observation_active: bool
    solar_array_drive_state: SolarArrayDriveState

    def __init__(self, config: MissionConfig, log: "DITLLog | None" = None) -> None:
        """Initialize the Attitude Control System.

        Args:
            constraint: Constraint object with ephemeris.
            config: MissionConfiguration object.
            log: Optional DITLLog for event logging. If None, prints to stdout.
        """
        assert config.constraint is not None, "Constraint must be provided to ACS"
        self.constraint = config.constraint
        self.config = config
        frame = getattr(config.spacecraft_bus, "frame", None)
        self._guidance_frame = (
            frame if isinstance(frame, SpacecraftFrame) else SpacecraftFrame()
        )
        self._guidance_telescope = (
            None
            if self._guidance_frame.is_identity
            else Telescope(mounting=self._guidance_frame.mounting)
        )
        self.fault_management = config.fault_management.new_run()
        self.log = log
        self._executor: AttitudeExecutor | None = None
        self.momentum_tracker: StoredMomentumTracker | None = None
        """The simulation's stored-momentum tracker, which capacity
        enforcement integrates into where it is on; set by the simulation
        before the run."""
        self.readmission_requests: list[Slew] = []
        self._initial_attitude: Attitude = (0.0, 0.0, 0.0)
        self._attitude_guidance_disabled = False

        # Configuration
        assert self.constraint.ephem is not None, "Ephemeris must be set in Constraint"
        self.ephem = self.constraint.ephem

        # Initial pointing derived from ephemeris (opposite Earth vector)
        self.ra = (180 + self.ephem.earth_ra_deg[0]) % 360
        self.dec = -self.ephem.earth_dec_deg[0]
        # Set up initial last_slew pointing (this would have been the
        # last slew to execute before the current DITL), so didn't
        # happen in our simulation, but defines a realistic boundary
        # condition for our simulation.
        self.last_slew = Slew(config=self.config)
        self.last_slew.endra = self.ra
        self.last_slew.enddec = self.dec

        # Current state
        self.roll = 0.0
        self._initial_roll_explicit = False
        self.obstype = ObsType.PPT
        self.acsmode = ACSMode.IDLE
        self.science_observation_active = False
        self.scheduled_safe_hold = False
        self.desaturation_active = False
        """Whether the held attitude is a thruster momentum dump's."""
        self.activity_active = False
        """Whether a scheduled activity other than a dump is being held."""
        self.in_eclipse = False  # Initialize eclipse state
        self.in_safe_mode = False  # Safe mode flag - once True, cannot be exited

        # Star tracker constraint state
        self.star_tracker_hard_violations = 0
        self.star_tracker_soft_violations = False
        self.star_tracker_functional_count = 0
        self.star_tracker_status: list[bool] = []
        self.radiator_hard_violations = 0
        self.telescope_hard_violations = 0
        self.radiator_sun_exposure = 0.0
        self.radiator_earth_exposure = 0.0
        self.radiator_heat_dissipation_w = 0.0

        # Command queue (sorted by execution_time)
        self.command_queue = []
        self.executed_commands = []

        # Current and historical state
        self.current_slew = None
        self.last_ppt = None

        self.passrequests = PassTimes(config=config)
        self.current_pass: Pass | None = None
        self.solar_panel = config.solar_panel or SolarPanelSet()
        self.solar_array_drive_state = self.solar_panel.initial_drive_state()
        self.slew_dists: list[float] = []
        self._tracked_slew: Slew | None = None
        """The science slew whose moving target the executor is following."""
        self.saa = None
        self._default_initial_pointing = True

    def _attitude_component(self, index: int) -> float:
        attitude = (
            self._executor.state.attitude if self._executor else self._initial_attitude
        )
        return attitude[index]

    def _set_initial_component(self, index: int, value: float) -> None:
        if self._executor is not None:
            raise AttitudeExecutionError(
                "Executed attitude is read-only; request a trajectory"
            )
        values = list(self._initial_attitude)
        values[index] = float(value)
        self._initial_attitude = (values[0], values[1], values[2])
        self._default_initial_pointing = False

    @property
    def ra(self) -> float:
        return self._attitude_component(0)

    @ra.setter
    def ra(self, value: float) -> None:
        self._set_initial_component(0, value)

    @property
    def dec(self) -> float:
        return self._attitude_component(1)

    @dec.setter
    def dec(self, value: float) -> None:
        self._set_initial_component(1, value)

    @property
    def roll(self) -> float:
        return self._attitude_component(2)

    @roll.setter
    def roll(self, value: float) -> None:
        self._set_initial_component(2, value)
        self._initial_roll_explicit = True

    @property
    def angular_velocity_body(self) -> Attitude:
        """Executed angular velocity in body axes, in degrees per second."""
        return (
            self._executor.state.angular_velocity_body
            if self._executor
            else (0.0, 0.0, 0.0)
        )

    def _advance_attitude(self, utime: float) -> AttitudeExecutor:
        if self._executor is None:
            if not self._initial_roll_explicit:
                ra, dec = self._initial_attitude[0], self._initial_attitude[1]
                if self._default_initial_pointing:
                    ra, dec = self._safe_default_pointing(ra, dec, utime)
                self._initial_attitude = self._default_initial_pose(ra, dec, utime)
            executor = AttitudeExecutor(utime, self._initial_attitude)
            if (
                self.config.spacecraft_bus.attitude_control.stored_momentum.capacity_enabled
                is True
            ):
                executor.momentum = MomentumBudget(
                    self.config,
                    self.ephem,
                    executor.state,
                    tracker=self.momentum_tracker,
                )
            # Failed initialization must not leave an unguarded executor behind.
            self._executor = executor
        self._executor.advance(utime)
        return self._executor

    def _default_initial_pose(self, ra: float, dec: float, utime: float) -> Attitude:
        """The attitude the run starts at for a pointing with no roll given:
        the pointing at the roll that is best for power."""
        frame = getattr(self.config.spacecraft_bus, "frame", None)
        if (
            self._default_initial_pointing
            and isinstance(frame, SpacecraftFrame)
            and not frame.is_identity
        ):
            # The default direction describes the science boresight,
            # rather than physical +X in every declared frame. Explicit
            # user-supplied initial attitudes remain body coordinates.
            roll = optimum_instrument_roll(
                ra,
                dec,
                utime,
                self.ephem,
                Telescope(mounting=frame.mounting),
                self.solar_panel,
                drive_state=self.solar_array_drive_state,
            )
            return frame.mounting.body_attitude(ra, dec, roll)
        return (
            ra,
            dec,
            optimum_body_roll(
                ra,
                dec,
                utime,
                self.ephem,
                self.solar_panel,
                self.constraint,
                science_attitude=False,
                drive_state=self.solar_array_drive_state,
            ),
        )

    def _safe_default_pointing(
        self, ra: float, dec: float, utime: float
    ) -> tuple[float, float]:
        """The pointing the run starts at where none was given: away from
        the Earth, or, where that pointing cannot be held in IDLE at
        ``utime``, the first of the idle hold candidates that can.

        A run that starts inside a keep-out has no time to slew out of it
        before the first step is checked, and goes straight to safe mode.
        The default pointing is the simulation's choice and not the
        mission's, so it is chosen to be one the mission's own constraints
        allow. A pointing given explicitly is left as it is.
        """
        scopes = self.config.attitude_constraint_scopes_for_mode(ACSMode.IDLE)
        if not scopes:
            return ra, dec
        candidates = self._idle_safe_attitude_candidates(utime)
        for index, (candidate_ra, candidate_dec) in enumerate(
            candidates[:_INITIAL_POINTING_CANDIDATES]
        ):
            pose = self._default_initial_pose(candidate_ra, candidate_dec, utime)
            if self._idle_attitude_unsafe(*pose, utime, scopes):
                continue
            if index > 0:
                self._log_or_print(
                    utime,
                    "ACS",
                    f"{unixtime2date(utime)}: The default starting pointing "
                    f"RA={ra:.2f} Dec={dec:.2f} cannot be held in IDLE; starting "
                    f"at RA={candidate_ra:.2f} Dec={candidate_dec:.2f}",
                )
                if self.last_slew is not None:
                    self.last_slew.endra = candidate_ra
                    self.last_slew.enddec = candidate_dec
            return candidate_ra, candidate_dec
        return ra, dec

    @property
    def momentum_budget(self) -> MomentumBudget | None:
        return self._executor.momentum if self._executor is not None else None

    def motion_ready_time(self, utime: float) -> float:
        """Next feasible rest-to-rest handoff, without changing executed state."""
        return self._executor.next_rest_time(utime) if self._executor else utime

    def handoff_ready_time(self, utime: float) -> float:
        """When a new slew could start if the current motion were stopped
        now: a moving science target being tracked brakes from ``utime``,
        as ending its observation brakes it; any other motion rests when it
        rests. Nothing is changed."""
        state = self.science_stop_state(utime)
        return state.utime if state is not None else self.motion_ready_time(utime)

    def science_stop_state(self, utime: float) -> AttitudeState | None:
        """Rest after ending installed moving science now, including its ingress."""
        if (
            self._tracked_slew is not None
            and self._executor is not None
            and self.science_observation_active
        ):
            state = self._executor.predict(utime)
            trajectory = AttitudeTrajectory.braking(
                state, self.config.spacecraft_bus.attitude_control
            )
            return trajectory.state(trajectory.end) if trajectory is not None else state
        return None

    def predicted_attitude(self, utime: float) -> Attitude:
        """Evaluate installed physical motion without advancing execution."""
        return (
            self._executor.predict(utime).attitude
            if self._executor
            else self._initial_attitude
        )

    def science_handoff_state(
        self, entry: "PlanEntry", utime: float
    ) -> AttitudeState | None:
        """Rest after cutting this installed moving observation at ``utime``."""
        state = self.science_tracking_state(entry, utime)
        if state is None:
            return None
        braking = AttitudeTrajectory.braking(
            state, self.config.spacecraft_bus.attitude_control
        )
        return braking.state(braking.end) if braking is not None else state

    def pass_tracking_state(self, gspass: Pass, utime: float) -> AttitudeState | None:
        """Predict this installed contact without replacing its flown profile."""
        current = self.current_pass
        if (
            current is None
            or self._executor is None
            or (current.obsid, current.station, current.begin)
            != (gspass.obsid, gspass.station, gspass.begin)
        ):
            return None
        return self._executor.predict(utime)

    def science_tracking_state(
        self, entry: "PlanEntry", utime: float
    ) -> AttitudeState | None:
        """Predict this installed science track without advancing execution."""
        slew = self._tracked_slew
        if (
            slew is None
            or self._executor is None
            or slew.at is None
            or slew.obsid != entry.obsid
            or float(slew.at.begin) != float(entry.begin)
            or utime < float(slew.slewend)
        ):
            return None
        return self._executor.predict(utime)

    def executed_attitude(self, utime: float) -> Attitude:
        """The attitude flown at ``utime``, a time up to the present, from
        the motion that was flying then."""
        if self._executor is None:
            return (self.ra, self.dec, self.roll)
        return self._executor.flown(utime).attitude

    def executed_angular_velocity(self, utime: float) -> Attitude:
        """The body's angular velocity at ``utime`` in degrees per second:
        from the motion that was flying then for a time up to the present,
        from the motion installed for a time after it."""
        if self._executor is None:
            return (0.0, 0.0, 0.0)
        if utime > self._executor.state.utime:
            return self._executor.predict(utime).angular_velocity_body
        return self._executor.flown(utime).angular_velocity_body

    def attitude_moved(self, begin: float, end: float) -> bool:
        """Whether the attitude moved at any time in ``(begin, end]``."""
        return self._executor is not None and self._executor.moved_between(begin, end)

    def _log_or_print(
        self, utime: float, event_type: DITLEventType, description: str
    ) -> None:
        """Log an event to DITLLog if available, otherwise print to stdout.

        Args:
            utime: Unix timestamp.
            event_type: Event category (ACS, SLEW, PASS, etc.).
            description: Human-readable description.
        """
        if self.log is not None:
            self.log.log_event(
                utime=utime,
                event_type=event_type,
                description=description,
                obsid=self.last_slew.obsid if self.last_slew is not None else None,
                acs_mode=self.acsmode,
            )
        else:
            # Fallback to print if no log available
            print(description)

    def enqueue_command(self, command: ACSCommand) -> None:
        """Add a command to the queue, maintaining time-sorted order.

        Commands cannot be enqueued if safe mode has been entered, except
        for SAFE slews which are part of safe mode entry.
        """
        # Allow SAFE slews to be enqueued even in safe mode (part of safe mode entry)
        is_safe_slew = (
            command.command_type == ACSCommandType.SLEW_TO_TARGET
            and command.slew is not None
            and command.slew.obstype == ObsType.SAFE
        )

        # Prevent any commands from being enqueued in safe mode (except SAFE slews)
        if self.in_safe_mode and not is_safe_slew:
            self._log_or_print(
                command.execution_time,
                "ACS",
                f"{unixtime2date(command.execution_time)}: Command {command.command_type.name} rejected - spacecraft is in SAFE MODE",
            )
            return

        if command.command_type in (
            ACSCommandType.SLEW_TO_TARGET,
            ACSCommandType.START_PASS,
        ):
            self._cancel_pending_slew_commands(command)

        self.command_queue.append(command)
        self.command_queue.sort(key=lambda cmd: cmd.execution_time)
        self._log_or_print(
            command.execution_time,
            "ACS",
            f"{unixtime2date(command.execution_time)}: Enqueued {command.command_type.name} command for execution  (queue size: {len(self.command_queue)})",
        )

    def _cancel_pending_slew_commands(self, replacement: ACSCommand) -> None:
        """Drop queued target slews superseded by a newer attitude decision."""
        pending_slews = [
            command
            for command in self.command_queue
            if command.command_type == ACSCommandType.SLEW_TO_TARGET
        ]
        if not pending_slews:
            return

        self.command_queue = [
            command
            for command in self.command_queue
            if command.command_type != ACSCommandType.SLEW_TO_TARGET
        ]
        replacement_label = self._command_label(replacement)
        for canceled in pending_slews:
            canceled_obsid = self._command_obsid(canceled)
            self._log_or_print(
                replacement.execution_time,
                "ACS",
                (
                    f"{unixtime2date(replacement.execution_time)}: Canceled pending "
                    f"SLEW_TO_TARGET command scheduled for "
                    f"{unixtime2date(canceled.execution_time)} "
                    f"(obsid={canceled_obsid}) - superseded by "
                    f"{replacement_label}"
                ),
            )

    @staticmethod
    def _command_label(command: ACSCommand) -> str:
        obsid = ACS._command_obsid(command)
        if obsid is None:
            return command.command_type.name
        return f"{command.command_type.name} obsid={obsid}"

    @staticmethod
    def _command_obsid(command: ACSCommand) -> int | None:
        if command.slew is not None:
            return command.slew.obsid
        return command.obsid

    def _process_commands(self, utime: float) -> None:
        """Process all commands scheduled for execution at or before current time."""
        executor = self._advance_attitude(utime)
        while self.command_queue and self.command_queue[0].execution_time <= utime:
            command = self.command_queue.pop(0)
            if (
                command.command_type
                in (
                    ACSCommandType.SLEW_TO_TARGET,
                    ACSCommandType.END_PASS,
                    ACSCommandType.END_BATTERY_CHARGE,
                )
                and self.motion_ready_time(utime) > utime
            ):
                command.execution_time = executor.request_stop(
                    utime, self.config.spacecraft_bus.attitude_control
                )
                self.command_queue.append(command)
                self.command_queue.sort(key=lambda item: item.execution_time)
                self._log_or_print(
                    utime,
                    "ACS",
                    f"Deferring {command.command_type.name} until physical motion stops "
                    f"at {unixtime2date(command.execution_time)}",
                )
                continue
            self._log_or_print(
                utime,
                "ACS",
                f"{unixtime2date(utime)}: Executing {command.command_type.name} command.",
            )

            # Dispatch to appropriate handler based on command type
            match command.command_type:
                case ACSCommandType.SLEW_TO_TARGET:
                    if not self._handle_slew_command(command, utime):
                        continue
                case ACSCommandType.START_PASS:
                    self._start_pass(command, utime)
                case ACSCommandType.END_PASS:
                    self._end_pass(utime)
                case ACSCommandType.START_BATTERY_CHARGE:
                    self._start_battery_charge(command, utime)
                case ACSCommandType.END_BATTERY_CHARGE:
                    self._end_battery_charge(utime)
                case ACSCommandType.ENTER_SAFE_MODE:
                    self._handle_safe_mode_command(command, utime)

            self.executed_commands.append(command)

    def _handle_slew_command(self, command: ACSCommand, utime: float) -> bool:
        """Handle SLEW_TO_TARGET command."""
        if command.slew is not None:
            started = self._start_slew(command.slew, utime)
            if started is None:
                return False
            command.slew = started
        return True

    # Handle Ground Station Pass Commands
    def _start_pass(self, command: ACSCommand, utime: float) -> None:
        """Handle START_PASS command to command the start of a groundstation pass."""
        # Fetch the current pass from pass requests
        gspass = self.passrequests.current_pass(utime)
        if gspass is None or not gspass.requires_tracking:
            self._log_or_print(
                utime, "PASS", f"{unixtime2date(utime)}: No active pass found to start."
            )
            return
        executor = self._advance_attitude(utime)
        if not gspass.at_selected_tracking_attitude(
            utime, self.ra, self.dec, self.roll
        ):
            raise AttitudeExecutionError(
                "Pass acquisition has not reached its tracking attitude"
            )
        samples = [(utime, executor.state.attitude)]
        samples.extend(
            (time, (ra, dec, roll))
            for time, ra, dec, roll in zip(
                gspass.utime,
                gspass.ra,
                gspass.dec,
                gspass.roll or [gspass.gsstartroll] * len(gspass.utime),
                strict=True,
            )
            if time > utime
        )
        if len(samples) > 1:
            executor.install(
                AttitudeTrajectory.tracking(
                    samples,
                    self.config.spacecraft_bus.attitude_control,
                    initial_state=executor.state,
                )
            )
        else:
            executor.hold(utime)
        self.current_pass = gspass
        self.acsmode = ACSMode.PASS
        self._log_or_print(
            utime,
            "PASS",
            f"{unixtime2date(utime)}: Starting pass over groundstation {self.current_pass.station}.",
        )

    def _end_pass(self, utime: float) -> None:
        """Handle the END_PASS command to command the end of a groundstation pass."""
        self._advance_attitude(utime)
        # Preserve the final tracked attitude until another command starts motion.
        # Future slew commands recalculate their start attitude when they execute.
        self._hold_idle_attitude(self.ra, self.dec, self.roll, utime)
        self.current_pass = None
        self.acsmode = ACSMode.IDLE

        last_ppt_obsid = self.last_ppt.obsid if self.last_ppt is not None else "unknown"
        self._log_or_print(
            utime,
            "PASS",
            f"{unixtime2date(utime)}: Pass over - holding final tracked attitude "
            f"(last PPT {last_ppt_obsid})",
        )

    # Handle Safe Mode Command
    def _handle_safe_mode_command(self, command: "ACSCommand", utime: float) -> None:
        """Handle ENTER_SAFE_MODE command.

        Once safe mode is entered, it cannot be exited. The spacecraft will
        point solar panels at the Sun and obey bus-level constraints.
        """
        reason_str = f" - reason: {command.reason}" if command.reason else ""
        self._log_or_print(
            utime,
            "SAFE",
            f"{unixtime2date(utime)}: Entering SAFE MODE - irreversible{reason_str}",
        )
        self.in_safe_mode = True
        self.current_pass = None  # Physical motion remains owned by the executor.
        # Clear command queue to prevent any future commands from executing
        self.command_queue.clear()
        self._log_or_print(
            utime,
            "SAFE",
            f"{unixtime2date(utime)}: Command queue cleared - no further commands will be executed",
        )

        policy = self.config.spacecraft_bus.attitude_control.safe_mode_attitude
        if policy is not None:
            # Imported locally: the planning geometry depends on ACS too.
            from ..schedulers.context import SchedulingContext
            from .safe_hold import SafeHoldUnavailableError, power_positive_attitudes

            ctx = SchedulingContext(
                self.config, dtutcfromtimestamp(utime), self.ephem.timestamp[-1]
            )
            start = ctx.ceil_step(self.handoff_ready_time(utime))
            poses = (
                [policy.fixed_pointing]
                if policy.kind == "fixed"
                else power_positive_attitudes(
                    self.config, policy, start, ctx.uend, ACSMode.SAFE
                )
            )
            for pose in poses:
                assert pose is not None
                slew = ctx.slew(
                    self.predicted_attitude(start),
                    pose,
                    start,
                    obstype=ObsType.SAFE,
                    obsid=-999,
                )
                if (
                    slew.slewend >= ctx.uend
                    or ctx.first_slew_violation(slew, ACSMode.SLEWING) is not None
                    or ctx.first_hold_violation(
                        pose, slew.slewend, ctx.uend, ACSMode.SAFE
                    )
                    is not None
                ):
                    continue
                self.enqueue_command(
                    ACSCommand(
                        command_type=ACSCommandType.SLEW_TO_TARGET,
                        execution_time=start,
                        slew=slew,
                    )
                )
                return
            raise SafeHoldUnavailableError(
                "no SAFE pose has a safe ingress and whole hold"
            )

        # Initiate slew to Sun pointing for safe mode
        # Use solar panel optimal pointing to maximize power generation
        if self.solar_panel is not None:
            if self._guidance_telescope is None:
                safe_ra, safe_dec = self.solar_panel.optimal_charging_pointing(
                    utime, self.ephem
                )
            else:
                safe_ra, safe_dec = self.solar_panel.optimal_charging_pointing(
                    utime, self.ephem, frame=self._guidance_frame
                )
        else:
            # Fallback: point directly at Sun if no solar panel config
            index = self.ephem.index(dtutcfromtimestamp(utime))
            safe_ra = self.ephem.sun_ra_deg[index]
            safe_dec = self.ephem.sun_dec_deg[index]

        self._log_or_print(
            utime,
            "SAFE",
            f"{unixtime2date(utime)}: Initiating slew to safe mode pointing at RA={safe_ra:.2f} Dec={safe_dec:.2f}",
        )
        # Enqueue slew to safe pointing with a special obsid
        if self._guidance_telescope is None:
            self._enqueue_slew(
                safe_ra, safe_dec, obsid=-999, utime=utime, obstype=ObsType.SAFE
            )
        else:
            roll = optimum_instrument_roll(
                safe_ra,
                safe_dec,
                utime,
                self.ephem,
                self._guidance_telescope,
                self.solar_panel,
                self.constraint,
                drive_state=self.solar_array_drive_state,
                science_attitude=False,
            )
            pose = self._guidance_frame.body_attitude(safe_ra, safe_dec, roll)
            self._enqueue_slew(
                pose[0],
                pose[1],
                obsid=-999,
                utime=utime,
                obstype=ObsType.SAFE,
                roll=pose[2],
            )

    def _start_slew(self, slew: Slew, utime: float) -> Slew | None:
        """Start executing a slew.

        The ACS always drives the spacecraft from its current position. When a slew
        command is executed, we set the start position to the current ACS pointing
        and recalculate the slew profile. This ensures continuous motion without
        teleportation, regardless of when commands were originally scheduled.
        """
        executor = self._advance_attitude(utime)
        if executor.next_rest_time(utime) > utime:
            raise AttitudeExecutionError(
                "A slew must wait for the current motion to stop"
            )
        # Advance the OLD trajectory before replacing it, even between samples.
        prepared = slew._momentum_trajectory if executor.momentum is not None else None
        if prepared is not None:
            angle, _ = _quaternion_delta(
                prepared.state(prepared.start).quaternion, executor.state.quaternion
            )
            if prepared.start != utime or angle > _PREPARED_ATTITUDE_TOLERANCE_DEG:
                self.readmission_requests.append(slew)
                self._log_or_print(
                    utime, "SLEW", "Delayed slew requires scheduler re-admission"
                )
                return None
            trajectory = prepared
        else:
            slew.startra = self.ra
            slew.startdec = self.dec
            slew.startroll = self.roll
            slew.slewstart = utime
            slew.calc_slewtime()
            trajectory = AttitudeTrajectory.from_slew(
                slew, slew.motion_limits, executor.state
            )
        tracking = self._tracking_after(slew, trajectory, slew.motion_limits)
        if tracking is not None:
            trajectory = AttitudeTrajectory(
                legs=(*trajectory.legs, *tracking.legs), end=tracking.end
            )
        executor.install(trajectory, momentum_end=slew._momentum_hold_end)
        self._tracked_slew = slew if tracking is not None else None

        slewdist = slew.slewdist
        self._log_or_print(
            utime,
            "SLEW",
            f"{unixtime2date(utime)}: Starting slew from RA={self.ra:.2f} Dec={self.dec:.2f} "
            f"to RA={slew.endra:.2f} Dec={slew.enddec:.2f} "
            f"(duration: {slew.slewtime:.1f}s, distance: {slewdist:.1f} deg)",
        )

        self.current_slew = slew
        self.last_slew = slew

        # Update last_ppt if this is a science pointing
        if self._is_science_pointing(slew):
            self.science_observation_active = True
            self.last_ppt = slew
        else:
            self.science_observation_active = False
        return slew

    TRACK_SAMPLE_SECONDS = TRACK_SAMPLE_SECONDS
    """How often a moving target's track is sampled for the executor."""

    def _tracking_after(
        self, slew: Slew, trajectory: AttitudeTrajectory, limits: AttitudeControlSystem
    ) -> AttitudeTrajectory | None:
        """The motion that follows the slew to a moving science target: its
        track, at the roll the slew ends at, from the slew's end to the
        observation's end, as a ground contact's profile is followed, then a
        stop. None for a fixed target, or one not observed past the slew."""
        target = slew.at
        # A test double's target has no track to speak of.
        if (
            not self._is_science_pointing(slew)
            or getattr(target, "moves", False) is not True
        ):
            return None
        assert target is not None
        end = float(getattr(target, "end", 0.0) or 0.0)
        begin = float(slew.slewend)
        if end <= begin:
            return None
        instrument_roll = (
            slew.instrument_roll if slew.instrument_roll is not None else slew.endroll
        )
        arrival = trajectory.state(begin)
        tracking = target_tracking(
            target, arrival, instrument_roll, limits, self.TRACK_SAMPLE_SECONDS
        )
        self._log_or_print(
            begin,
            "SLEW",
            f"{unixtime2date(begin)}: Tracking moving target {slew.obsid} at "
            f"{target.track_rate_deg_per_s(begin) * 3600.0:.3f} deg/h until "
            f"{unixtime2date(end)}",
        )
        return tracking

    def _is_science_pointing(self, slew: Slew) -> bool:
        """Check if slew represents a science pointing (not a pass)."""
        return slew.obstype == ObsType.PPT and isinstance(slew, Slew)

    def end_science_observation(self, utime: float | None = None) -> None:
        """Mark the current held attitude as no longer collecting science. A
        moving target being tracked is braked to rest from ``utime``, so the
        next slew need not wait for the end of its track."""
        self.science_observation_active = False
        if utime is None or self._tracked_slew is None or self._executor is None:
            return
        executor = self._advance_attitude(utime)
        if executor.next_rest_time(utime) > utime:
            executor.request_stop(utime, self.config.spacecraft_bus.attitude_control)
        self._tracked_slew = None

    def begin_safe_hold(self) -> None:
        """Enter a recoverable planned SAFE hold without latching a fault."""
        self.scheduled_safe_hold = True

    def end_safe_hold(self) -> None:
        self.scheduled_safe_hold = False

    def begin_desaturation(self) -> None:
        """A thruster momentum dump begins: the attitude held is its, and the
        mode is DESAT once any slew into it is over."""
        self.desaturation_active = True

    def end_desaturation(self) -> None:
        """The thruster momentum dump ends."""
        self.desaturation_active = False

    def begin_activity_hold(self) -> None:
        """A scheduled activity's hold begins: the mode is ACTIVITY once any
        slew into it is over."""
        self.activity_active = True

    def end_activity_hold(self) -> None:
        """The scheduled activity's hold ends."""
        self.activity_active = False

    def cancel_pending_slews(self, obsid: int) -> None:
        """Drop queued target slews for ``obsid`` that have not started yet."""
        self.command_queue = [
            command
            for command in self.command_queue
            if command.command_type != ACSCommandType.SLEW_TO_TARGET
            or self._command_obsid(command) != obsid
        ]

    def _enqueue_slew(
        self,
        ra: float,
        dec: float,
        obsid: int,
        utime: float,
        obstype: ObsType = ObsType.PPT,
        roll: float | None = None,
        target_request: "PlanEntry | None" = None,
        instrument_roll: float | None = None,
    ) -> bool:
        """Create and enqueue a slew command.

        This is a private helper method used internally by ACS for creating slew
        commands during battery charging operations.
        """
        # Create slew object
        slew = Slew(config=self.config)
        slew.ephem = self.ephem
        slew.slewrequest = utime
        slew.endra = ra
        slew.enddec = dec
        # If roll not provided, calculate optimal roll at target position
        if roll is None:
            slew.endroll = optimum_body_roll(
                ra,
                dec,
                utime,
                self.ephem,
                self.solar_panel,
                self.constraint,
                science_attitude=False,
                drive_state=self.solar_array_drive_state,
            )
        else:
            slew.endroll = roll
        slew.obstype = obstype
        slew.obsid = obsid
        slew.instrument_roll = instrument_roll
        if target_request is not None:
            slew.rate_fraction = target_request.slew_rate_fraction

        # A plan entry commanded by DITL, which ends at a set time.
        planned_entry = target_request
        not_visible_yet = False
        # For SAFE mode, skip visibility checking (emergency situation)
        if obstype == ObsType.SAFE:
            # Initialize slew positions without target
            is_first_slew = self._initialize_slew_positions(slew)
            slew.at = None  # No visibility constraint in safe mode
            execution_time = utime  # Execute immediately
        else:
            # Set up target observation request and check visibility
            if target_request is None:
                target_request = self._create_target_request(slew, roll)
            else:
                target_request.visibility()
            slew.at = target_request

            visstart = target_request.next_vis(utime)
            not_visible_yet = bool(visstart) and visstart > utime
            is_first_slew = self._initialize_slew_positions(slew)

            # Validate slew is possible
            if not self._is_slew_valid(visstart, slew.obstype, utime):
                return False

            # Calculate slew timing
            execution_time = self._calculate_slew_timing(
                slew, visstart, utime, is_first_slew
            )

        slew.slewstart = execution_time
        slew.calc_slewtime()

        # A slew to a target that is not visible yet is not flown if it would
        # arrive no earlier than the end of its plan entry: there would be
        # nothing left to observe.
        if (
            planned_entry is not None
            and not_visible_yet
            and slew.slewstart + slew.slewtime >= float(planned_entry.end)
            and self.config.spacecraft_bus.attitude_control.slew_before_visible
        ):
            self._log_or_print(
                utime,
                "SLEW",
                f"{unixtime2date(utime)}: Slew rejected - target not visible "
                "before the entry ends",
            )
            return False

        self.slew_dists.append(slew.slewdist)

        # Enqueue the slew command
        command = ACSCommand(
            command_type=ACSCommandType.SLEW_TO_TARGET,
            execution_time=slew.slewstart,
            slew=slew,
        )
        self.enqueue_command(command)

        if is_first_slew:
            self.last_slew = slew

        return True

    def _create_target_request(
        self, slew: Slew, roll: float | None = None
    ) -> "PlanEntry":
        """Create and configure a target observation request for visibility checking."""
        from ..targets import Pointing

        target = Pointing(
            config=self.config,
            ra=slew.endra,
            dec=slew.enddec,
            roll=roll if roll is not None else slew.endroll,
            obsid=slew.obsid,
            obstype=slew.obstype,
        )
        target.exptime = 1000
        target.isat = slew.obstype != ObsType.PPT

        target.visibility()
        return target

    def _initialize_slew_positions(self, slew: Slew) -> bool:
        """Initialize slew start positions from current ACS pointing.

        The ACS always drives the spacecraft from its current position
        (self.ra/dec/roll), regardless of whether a previous slew exists.
        Returns True if this is the first slew (used for accounting/logging).
        """
        slew.startra = self.ra
        slew.startdec = self.dec
        slew.startroll = self.roll
        return self.last_slew is None

    def _is_slew_valid(self, visstart: float, obstype: ObsType, utime: float) -> bool:
        """Check if the requested slew is valid (target is visible)."""
        if not visstart and obstype == ObsType.PPT:
            self._log_or_print(
                utime,
                "SLEW",
                f"{unixtime2date(utime)}: Slew rejected - target not visible",
            )
            return False
        return True

    def _calculate_slew_timing(
        self, slew: Slew, visstart: float, utime: float, is_first_slew: bool
    ) -> float:
        """Calculate when the slew should start, accounting for current slew and constraints."""
        execution_time = utime

        # Wait for current slew to finish if in progress
        if (
            not is_first_slew
            and self.last_slew is not None
            and self.last_slew.is_slewing(utime)
        ):
            execution_time = self.last_slew.slewstart + self.last_slew.slewtime
            self._log_or_print(
                utime,
                "SLEW",
                "%s: Slewing - delaying next slew until %s"
                % (
                    unixtime2date(utime),
                    unixtime2date(execution_time),
                ),
            )

        # Wait for target visibility if constrained
        if visstart > execution_time and slew.obstype == ObsType.PPT:
            start = visstart
            if self.config.spacecraft_bus.attitude_control.slew_before_visible:
                # Start early enough to arrive as the target becomes visible.
                slew.slewstart = execution_time
                slew.calc_slewtime()
                start = max(execution_time, visstart - slew.slewtime)
            if start > execution_time:
                self._log_or_print(
                    utime,
                    "SLEW",
                    "%s: Slew delayed by %.1fs"
                    % (
                        unixtime2date(utime),
                        start - execution_time,
                    ),
                )
                execution_time = start

        return execution_time

    def pointing(self, utime: float) -> tuple[float, float, float, int]:
        """
        Calculate ACS pointing for the given time.

        Advance the installed physical trajectory, process due commands, update
        mode and guidance, and check constraints on the executed attitude.
        """
        # Physical time advances before commands can replace a trajectory.
        self._advance_attitude(utime)
        # Determine if the spacecraft is currently in eclipse
        self.in_eclipse = self.constraint.in_eclipse(ra=0, dec=0, time=utime)

        # Process any commands scheduled for execution at or before current time
        try:
            self._process_commands(utime)
            self._update_mode(utime)
            self._update_dwell_guidance(utime)
            self._enforce_idle_constraint_safe_attitude(utime)
        except AttitudeExecutionError as exc:
            self._handle_execution_fault(utime, exc)
            self._update_mode(utime)

        # Check current constraints (must run after roll is updated)
        self._check_constraints(utime)

        # Return current pointing
        if self.current_pass is not None:
            return self.ra, self.dec, self.roll, self.current_pass.obsid
        if self.last_slew is not None:
            if self._is_science_pointing(self.last_slew):
                obsid = (
                    self.last_slew.obsid
                    if self.science_observation_active
                    else IDLE_OBSID
                )
                return self.ra, self.dec, self.roll, obsid
            return self.ra, self.dec, self.roll, self.last_slew.obsid
        else:
            return self.ra, self.dec, self.roll, IDLE_OBSID

    def _handle_execution_fault(
        self, utime: float, error: AttitudeExecutionError
    ) -> None:
        """Reject the task, retain physical state, and recover through FM."""
        fm = self.fault_management
        fm.report_fault(
            utime=utime,
            name="attitude_recovery" if self.in_safe_mode else "attitude_execution",
            cause=str(error),
            metadata={"acs_mode": self.acsmode.name},
            acs=self,
        )
        self._log_or_print(utime, "ERROR", f"Attitude execution rejected: {error}")
        self.command_queue.clear()
        self.current_pass = None
        self.science_observation_active = False
        self.desaturation_active = False
        self.activity_active = False
        self.current_slew = None
        executor = self._advance_attitude(utime)
        self.last_slew = Slew.idle_hold(self.config, *executor.state.attitude, utime)
        try:
            executor.request_stop(utime, self.config.spacecraft_bus.attitude_control)
        except AttitudeExecutionError as recovery_error:
            # Installing a brake is transactional: an invalid recovery leaves
            # the previously certified trajectory intact, never an instant stop.
            fm.report_fault(
                utime=utime,
                name="attitude_braking",
                cause=f"Braking failed: {recovery_error}",
                metadata={},
                acs=self,
            )
            self._attitude_guidance_disabled = True

        if self.in_safe_mode:
            # Do not retry a failing SAFE trajectory on every subsequent tick.
            self._attitude_guidance_disabled = True
        elif fm.safe_mode_requested:
            if self._attitude_guidance_disabled:
                self.in_safe_mode = True
            else:
                try:
                    self._handle_safe_mode_command(
                        ACSCommand(
                            command_type=ACSCommandType.ENTER_SAFE_MODE,
                            execution_time=utime,
                            reason=str(error),
                        ),
                        utime,
                    )
                except AttitudeExecutionError as recovery_error:
                    fm.report_fault(
                        utime=utime,
                        name="attitude_recovery",
                        cause=f"SAFE guidance failed: {recovery_error}",
                        metadata={},
                        acs=self,
                    )
                    self.command_queue.clear()
                    self._attitude_guidance_disabled = True

    def get_mode(self, utime: float) -> ACSMode:
        """Determine current spacecraft mode based on ACS state and external factors.

        This is the authoritative source for determining spacecraft operational mode,
        considering slewing state, passes, SAA region, battery charging, and safe mode.
        """
        # Safe mode takes absolute priority - once entered, cannot be exited
        if self.in_safe_mode:
            return ACSMode.SAFE

        # Check if actively slewing
        if self._is_actively_slewing(utime):
            assert self.current_slew is not None, (
                "Current slew must be set when actively slewing"
            )
            return (
                ACSMode.PASS
                if self.current_slew.obstype == ObsType.GSP
                else ACSMode.SLEWING
            )

        # Check if dwelling in charging mode (after slew to charge pointing)
        if self._is_in_charging_mode(utime):
            return ACSMode.CHARGING

        # Check if in pass dwell phase (after slew, during communication)
        if self._is_in_pass_dwell(utime):
            return ACSMode.PASS

        # A moving science target is followed at its rate while observed.
        if (
            self._tracked_slew is not None
            and self._tracked_slew is self.last_slew
            and self.science_observation_active
        ):
            return ACSMode.SCIENCE

        # Tracking can be braking after contact ends, independently of the
        # stale ingress-slew metadata. Do not report that moving tail as IDLE.
        if any(abs(rate) > REST_RATE_DEG_S for rate in self.angular_velocity_body):
            return ACSMode.SLEWING

        if self.scheduled_safe_hold:
            return ACSMode.SAFE

        # Holding for a thruster momentum dump
        if self.desaturation_active:
            return ACSMode.DESAT

        # Check if in SAA region
        if self.saa is not None and self.saa.insaa(utime):
            return ACSMode.SAA

        # Holding for a scheduled activity
        if self.activity_active:
            return ACSMode.ACTIVITY

        if self.last_slew is not None:
            if self._is_science_pointing(self.last_slew):
                return (
                    ACSMode.SCIENCE if self.science_observation_active else ACSMode.IDLE
                )
            return ACSMode.IDLE

        return ACSMode.SCIENCE if self.science_observation_active else ACSMode.IDLE

    def _is_actively_slewing(self, utime: float) -> bool:
        """Check if spacecraft is currently executing a slew."""
        return self.current_slew is not None and self.current_slew.is_slewing(utime)

    def _update_dwell_guidance(self, utime: float) -> None:
        """Request solar tracking corrections; never assign an executed attitude.

        Guidance corrections finish at rest before a new correction is accepted.
        Tracking can consequently lag its target, but cannot exceed motion limits.
        Explicit slews retain their settling dwell and queued commands take priority.
        """
        if not (self.in_safe_mode or self._is_in_charging_mode(utime)):
            return
        if self._attitude_guidance_disabled:
            return
        if (
            self.in_safe_mode
            and self.config.spacecraft_bus.attitude_control.safe_mode_attitude
            is not None
        ):
            # This pose was checked for the entire remaining hold.
            return
        if self._is_actively_slewing(utime) or any(
            command.command_type != ACSCommandType.END_BATTERY_CHARGE
            for command in self.command_queue
        ):
            return
        executor = self._advance_attitude(utime)
        if executor.next_rest_time(utime) > utime:
            return
        ra, dec, reference_roll = self._guidance_frame.canonical_attitude(
            self.ra, self.dec, self.roll
        )
        if self.in_safe_mode:
            if self.solar_panel is not None:
                if self._guidance_telescope is None:
                    ra, dec = self.solar_panel.optimal_charging_pointing(
                        utime, self.ephem
                    )
                else:
                    ra, dec = self.solar_panel.optimal_charging_pointing(
                        utime, self.ephem, frame=self._guidance_frame
                    )
            else:
                index = self.ephem.index(dtutcfromtimestamp(utime))
                ra, dec = self.ephem.sun_ra_deg[index], self.ephem.sun_dec_deg[index]
        if self._guidance_telescope is None:
            roll = optimum_body_roll(
                ra,
                dec,
                utime,
                self.ephem,
                self.solar_panel,
                self.constraint,
                reference_roll=reference_roll,
                max_roll_delta=180.0,
                science_attitude=False,
                drive_state=self.solar_array_drive_state,
            )
        else:
            roll = optimum_instrument_roll(
                ra,
                dec,
                utime,
                self.ephem,
                self._guidance_telescope,
                self.solar_panel,
                self.constraint,
                reference_roll=reference_roll,
                max_roll_delta=180.0,
                science_attitude=False,
                drive_state=self.solar_array_drive_state,
            )
        target = self._guidance_frame.body_attitude(ra, dec, roll)
        distance, _ = _quaternion_delta(
            executor.state.quaternion, attitude_to_quat(*target)
        )
        if distance > ATTITUDE_TOLERANCE_DEG:
            executor.install(
                AttitudeTrajectory.turn_from_state(
                    executor.state,
                    target,
                    self.config.spacecraft_bus.attitude_control,
                )
            )

    def _enforce_idle_constraint_safe_attitude(self, utime: float) -> None:
        """Fault unsafe execution; a scheduler should command recovery in advance."""
        if self.acsmode not in (ACSMode.IDLE, ACSMode.ACTIVITY):
            return
        if self.current_pass is not None or self.in_safe_mode:
            return

        scopes = self.config.attitude_constraint_scopes_for_mode(self.acsmode)
        if not scopes:
            return

        if not self._idle_attitude_unsafe(self.ra, self.dec, self.roll, utime, scopes):
            return

        self.report_idle_safety_fault(
            utime,
            f"Unsafe {self.acsmode.name} attitude at {unixtime2date(utime)}; "
            "a validated recovery slew did not start before the keepout was entered",
        )

    def report_idle_safety_fault(self, utime: float, cause: str) -> None:
        """Latch the failure and enter the existing SAFE command path, once."""
        faults = self.fault_management
        faults.report_fault(
            utime=utime,
            name="idle_safety",
            cause=cause,
            metadata={"ra": self.ra, "dec": self.dec, "roll": self.roll},
            acs=self,
        )
        if faults.safe_mode_requested and not self.in_safe_mode:
            self.request_safe_mode(utime, reason=cause)
            self._process_commands(utime)
            self._update_mode(utime)

    def _idle_attitude_unsafe(
        self,
        ra: float,
        dec: float,
        roll: float,
        utime: float,
        scopes: list[AttitudeConstraintScope],
    ) -> bool:
        """Runtime instrument-safety check for idle holds.

        Distinct from post-simulation planning validation (queue_ditl): this asks
        "should the ACS repoint to protect hardware?" not "did the scheduler break a
        scheduling contract?"

        The configured IDLE scopes describe the attitude constraints that must
        not be sustained while idle. An empty list skips this check.
        """
        return in_attitude_constraint_scopes(
            self.constraint,
            scopes,
            ra,
            dec,
            utime,
            target_roll=roll,
            acs_mode=ACSMode.IDLE,
        )

    @staticmethod
    def _idle_safe_roll_candidates(optimal_roll: float) -> list[float]:
        """Try the solar-optimal roll first, then nearby grid-step alternatives."""
        rolls: list[float] = []

        def add(roll: float) -> None:
            normalized = roll % 360.0
            is_new = all(
                abs(((normalized - existing + 180.0) % 360.0) - 180.0)
                > ANGLE_TOLERANCE_DEG
                for existing in rolls
            )
            if is_new:
                rolls.append(normalized)

        add(optimal_roll)
        for offset in range(
            IDLE_SAFE_ATTITUDE_GRID_STEP_DEG, 360, IDLE_SAFE_ATTITUDE_GRID_STEP_DEG
        ):
            add(optimal_roll + offset)
            add(optimal_roll - offset)
        return rolls

    def _idle_safe_attitude_candidates(self, utime: float) -> list[tuple[float, float]]:
        """Generate deterministic IDLE hold candidates, nearest current attitude first."""
        raw_candidates: list[tuple[float, float]] = []

        def add(ra: float, dec: float) -> None:
            raw_candidates.append((ra % 360.0, max(-90.0, min(90.0, dec))))

        add(self.ra, self.dec)

        if self.solar_panel is not None:
            solar_ra, solar_dec = self.solar_panel.optimal_charging_pointing(
                utime, self.ephem
            )
            add(float(solar_ra), float(solar_dec))

        index = self.ephem.index(dtutcfromtimestamp(utime))
        add(
            (180.0 + float(self.ephem.earth_ra_deg[index])) % 360.0,
            -float(self.ephem.earth_dec_deg[index]),
        )
        add(
            (180.0 + float(self.ephem.sun_ra_deg[index])) % 360.0,
            -float(self.ephem.sun_dec_deg[index]),
        )

        grid: list[tuple[float, float]] = []
        for dec in range(-90, 91, IDLE_SAFE_ATTITUDE_GRID_STEP_DEG):
            if abs(dec) == POLE_DEC_DEG:
                grid.append((0.0, float(dec)))
                continue
            for grid_ra in range(0, 360, IDLE_SAFE_ATTITUDE_GRID_STEP_DEG):
                grid.append((float(grid_ra), float(dec)))
        raw_candidates.extend(sort_by_angular_separation(grid, self.ra, self.dec))

        candidates: list[tuple[float, float]] = []
        seen: set[tuple[float, float]] = set()
        for candidate_ra, candidate_dec in raw_candidates:
            key = (round(candidate_ra, 6), round(candidate_dec, 6))
            if key in seen:
                continue
            seen.add(key)
            candidates.append((candidate_ra, candidate_dec))
        return candidates

    def _hold_idle_attitude(
        self, ra: float, dec: float, roll: float, utime: float
    ) -> None:
        """Install a zero-duration IDLE hold so future ticks keep the safe attitude."""
        executor = self._advance_attitude(utime)
        distance, _ = quaternion_attitude_delta(*executor.state.attitude, ra, dec, roll)
        if distance > ATTITUDE_TOLERANCE_DEG:
            raise AttitudeExecutionError("A hold cannot change the physical attitude")
        executor.hold(utime)
        hold = Slew.idle_hold(self.config, *executor.state.attitude, utime)

        self.current_slew = None
        self.last_slew = hold
        self.science_observation_active = False
        self.desaturation_active = False
        self.activity_active = False

    def _is_in_charging_mode(self, utime: float) -> bool:
        """Check if spacecraft is in charging mode (dwelling at charge pointing).

        Charging mode persists after slew completes until END_BATTERY_CHARGE command.
        Returns False during eclipse since charging is not useful without sunlight.
        """
        # Must have completed a CHARGE slew and not be actively slewing
        if not (
            self.last_slew is not None
            and self.last_slew.obstype == ObsType.CHARGE
            and not self._is_actively_slewing(utime)
        ):
            return False

        # Check if spacecraft is in sunlight (not in eclipse)
        if self.ephem is None:
            # No ephemeris, assume sunlight (charging possible)
            return True

        # Only charging mode if NOT in eclipse
        return not self.in_eclipse

    def _is_in_pass_dwell(self, utime: float) -> bool:
        """Check if spacecraft is tracking during an active ground contact."""
        if self.current_pass is None:
            return False
        if self.current_pass.in_pass(utime):
            return True
        return False

    def _update_mode(self, utime: float) -> None:
        """Update ACS mode based on current slew/pass state."""
        self.acsmode = self.get_mode(utime)

    def _check_constraints(self, utime: float) -> None:
        """Check and log constraint violations for current pointing."""
        if (
            self.last_slew is not None
            and self.last_slew.at is not None
            and self.last_slew.obstype == ObsType.PPT
        ):
            scopes = self.config.attitude_constraint_scopes_for_mode(self.acsmode)
            target = self.last_slew.at
            if self.acsmode == ACSMode.SCIENCE and (
                target.uses_mounted_attitude() is True
                or target.has_own_constraints() is True
            ):
                constraint_names = target.attitude_constraint_names(
                    scopes,
                    (self.ra, self.dec, self.roll),
                    utime,
                    self.acsmode,
                )
            else:
                constraint_names = attitude_constraint_names_for_scopes(
                    self.constraint,
                    scopes,
                    self.ra,
                    self.dec,
                    utime,
                    target_roll=self.roll,
                    acs_mode=self.acsmode,
                )

            if constraint_names:
                self._log_or_print(
                    utime,
                    "CONSTRAINT",
                    "%s: CONSTRAINT: RA=%s Dec=%s obsid=%s %s (%s)"
                    % (
                        unixtime2date(utime),
                        self.ra,
                        self.dec,
                        self.last_slew.obsid,
                        " ".join(constraint_names),
                        attitude_constraint_scope_label(scopes),
                    ),
                )
        # Check star tracker constraints
        self._check_star_tracker_constraints(utime)
        self._check_radiator_constraints(utime)
        self._check_telescope_constraints(utime)

    def _check_star_tracker_constraints(self, utime: float) -> None:
        """Check and log star tracker constraint violations for current pointing.

        Checks both hard constraints (which make pointing invalid) and soft constraints
        (which indicate degraded performance) for all configured star trackers.
        """

        star_trackers = self.config.spacecraft_bus.star_trackers

        # Skip if no star trackers configured
        if star_trackers.num_trackers() == 0:
            return

        # Get current pointing (RA, Dec, roll)
        current_ra = self.ra
        current_dec = self.dec
        current_roll = self.roll

        # Check hard constraints
        hard_violations = star_trackers.trackers_violating_hard_constraints(
            current_ra,
            current_dec,
            utime,
            current_roll,
            mode=self.acsmode,
        )

        # Check soft constraints
        soft_violations = star_trackers.any_tracker_violating_soft_constraints(
            current_ra,
            current_dec,
            utime,
            current_roll,
            mode=self.acsmode,
        )
        soft_violation_count = star_trackers.trackers_violating_soft_constraints(
            current_ra,
            current_dec,
            utime,
            current_roll,
            mode=self.acsmode,
        )

        # Update ACS state for Housekeeping telemetry
        self.star_tracker_hard_violations = hard_violations
        self.star_tracker_soft_violations = soft_violations
        num_trackers = star_trackers.num_trackers()
        # Functional = not in soft constraint (i.e. tracking at full science quality).
        # Hard-constraint violations are always faulted separately; a tracker
        # being burned by the Sun is still "not soft-constrained" but the hard
        # constraint system handles that separately.
        self.star_tracker_functional_count = num_trackers - soft_violation_count
        # Per-tracker status: True = functional (not in soft constraint)
        self.star_tracker_status = [
            not st.in_soft_constraint(current_ra, current_dec, utime, current_roll)
            for st in star_trackers.star_trackers
        ]

        # Log hard constraint violations
        if hard_violations > 0:
            functional_trackers = star_trackers.num_trackers() - hard_violations
            min_required = star_trackers.min_functional_trackers

            self._log_or_print(
                utime,
                "STAR_TRACKER_HARD_CONSTRAINT",
                f"STAR_TRACKER: HARD_CONSTRAINT: RA={current_ra:.3f}° Dec={current_dec:.3f}° "
                f"roll={current_roll:.3f}° violations={hard_violations} "
                f"functional={functional_trackers} min_required={min_required}",
            )

        # Log soft constraint violations (degraded performance)
        if soft_violations:
            self._log_or_print(
                utime,
                "STAR_TRACKER_SOFT_CONSTRAINT",
                f"STAR_TRACKER: SOFT_CONSTRAINT: RA={current_ra:.3f}° Dec={current_dec:.3f}° "
                f"roll={current_roll:.3f}° - Degraded star tracker performance",
            )

    def _check_radiator_constraints(self, utime: float) -> None:
        """Check radiator constraints and compute Sun/Earth exposure metrics."""
        radiators = self.config.spacecraft_bus.radiators

        if radiators.num_radiators() == 0:
            return

        current_ra = self.ra
        current_dec = self.dec
        current_roll = self.roll

        # Driven panels cannot currently be configured with static geometry, so
        # every geometry here represents an executed fixed-panel occluder.
        solar_panel_geometries = (
            {
                panel.name: panel.geometry
                for panel in self.config.solar_panel.panels
                if panel.geometry is not None
            }
            if self.config.solar_panel is not None
            else {}
        )
        metrics = radiators.exposure_metrics(
            ra_deg=current_ra,
            dec_deg=current_dec,
            utime=utime,
            ephem=self.ephem,
            roll_deg=current_roll,
            solar_panel_geometries=solar_panel_geometries or None,
        )

        per_radiator = cast(
            list[dict[str, float | str | bool]], metrics["per_radiator"]
        )
        self.radiator_hard_violations = sum(
            1 for r in per_radiator if bool(r.get("hard_violation"))
        )
        self.radiator_sun_exposure = cast(float, metrics["sun_exposure"])
        self.radiator_earth_exposure = cast(float, metrics["earth_exposure"])
        self.radiator_heat_dissipation_w = cast(float, metrics["heat_dissipation_w"])

        if self.radiator_hard_violations > 0:
            self._log_or_print(
                utime,
                "RADIATOR_HARD_CONSTRAINT",
                f"RADIATOR: HARD_CONSTRAINT: RA={current_ra:.3f}° Dec={current_dec:.3f}° "
                f"roll={current_roll:.3f}° violations={self.radiator_hard_violations}",
            )

    def _check_telescope_constraints(self, utime: float) -> None:
        """Check telescope hard constraint for current pointing."""
        if self.constraint.telescope_hard_constraint is None:
            self.telescope_hard_violations = 0
            return
        self.telescope_hard_violations = (
            1
            if self.constraint.in_telescope_hard(
                self.ra, self.dec, utime, target_roll=self.roll
            )
            else 0
        )
        if self.telescope_hard_violations > 0:
            self._log_or_print(
                utime,
                "TELESCOPE_HARD_CONSTRAINT",
                f"TELESCOPE: HARD_CONSTRAINT: RA={self.ra:.3f}° Dec={self.dec:.3f}° "
                f"roll={self.roll:.3f}°",
            )

    def request_pass(self, gspass: Pass) -> None:
        """Request a groundstation pass."""
        # Check for overlap with existing passes
        for existing_pass in self.passrequests.passes:
            if self._passes_overlap(gspass, existing_pass):
                self._log_or_print(
                    gspass.begin, "ERROR", "ERROR: Pass overlap detected: %s" % gspass
                )
                return

        self.passrequests.passes.append(gspass)
        self._log_or_print(gspass.begin, "PASS", "Pass requested: %s" % gspass)

    def _passes_overlap(self, pass1: Pass, pass2: Pass) -> bool:
        """Check if two passes have overlapping time windows."""
        # Passes overlap if one starts before the other ends
        return not (pass1.end <= pass2.begin or pass1.begin >= pass2.end)

    def request_battery_charge(
        self, utime: float, ra: float, dec: float, roll: float, obsid: int
    ) -> None:
        """Request emergency battery charging at specified pointing.

        Enqueues a START_BATTERY_CHARGE command with the given pointing parameters.
        The command will be executed at the specified time.
        """
        command = ACSCommand(
            command_type=ACSCommandType.START_BATTERY_CHARGE,
            execution_time=utime,
            ra=ra,
            dec=dec,
            roll=roll,
            obsid=obsid,
        )
        self.enqueue_command(command)
        self._log_or_print(
            utime,
            "CHARGING",
            f"Battery charge requested at RA={ra:.2f} Dec={dec:.2f} Roll={roll:.2f} obsid={obsid}",
        )

    def request_end_battery_charge(self, utime: float) -> None:
        """Request termination of emergency battery charging.

        Enqueues an END_BATTERY_CHARGE command to be executed at the specified time.
        """
        command = ACSCommand(
            command_type=ACSCommandType.END_BATTERY_CHARGE,
            execution_time=utime,
        )
        self.enqueue_command(command)
        self._log_or_print(utime, "CHARGING", "End battery charge requested")

    def request_safe_mode(self, utime: float, reason: str | None = None) -> None:
        """Request entry into safe mode.

        Enqueues an ENTER_SAFE_MODE command to be executed at the specified time.
        Once safe mode is entered, it cannot be exited. The spacecraft will point
        its solar panels at the Sun and obey bus-level constraints.

        Warning: This is an irreversible operation.
        """
        command = ACSCommand(
            command_type=ACSCommandType.ENTER_SAFE_MODE,
            execution_time=utime,
            reason=reason,
        )
        self.enqueue_command(command)
        self._log_or_print(
            utime,
            "SAFE",
            f"{unixtime2date(utime)}: Safe mode entry requested - this is irreversible",
        )

    def initiate_emergency_charging(
        self,
        utime: float,
        ephem: rust_ephem.Ephemeris,
        emergency_charging: EmergencyCharging,
        lastra: float,
        lastdec: float,
        current_ppt: "Pointing | None",
    ) -> "tuple[float, float, Pointing | None]":
        """Initiate emergency charging by creating charging PPT and enqueuing charge command.

        Delegates to EmergencyCharging module to create the optimal charging pointing,
        then automatically enqueues the battery charge command via request_battery_charge().

        Returns:
            Tuple of (new_ra, new_dec, charging_ppt) where charging_ppt is the
            created charging pointing or None if charging could not be initiated.
        """
        charging_ppt = emergency_charging.initiate_emergency_charging(
            utime,
            ephem,
            lastra,
            lastdec,
            current_ppt,
            drive_state=self.solar_array_drive_state,
            lastroll=self.roll,
        )
        if charging_ppt is not None:
            self.request_battery_charge(
                utime,
                charging_ppt.ra,
                charging_ppt.dec,
                charging_ppt.roll,
                charging_ppt.obsid,
            )
            return charging_ppt.ra, charging_ppt.dec, charging_ppt
        return lastra, lastdec, None

    def _start_battery_charge(self, command: ACSCommand, utime: float) -> None:
        """Handle START_BATTERY_CHARGE command execution.

        Initiates a slew to the optimal charging pointing.
        """
        if (
            command.ra is not None
            and command.dec is not None
            and command.obsid is not None
        ):
            self._log_or_print(
                utime,
                "CHARGING",
                f"Starting battery charge at RA={command.ra:.2f} Dec={command.dec:.2f} obsid={command.obsid}",
            )
            self._enqueue_slew(
                command.ra,
                command.dec,
                command.obsid,
                utime,
                obstype=ObsType.CHARGE,
                roll=command.roll,
            )

    def cancel_pending_battery_charge(self, utime: float) -> bool:
        """Drop a not-yet-executed START_BATTERY_CHARGE command from the queue.

        Emergency charging can be initiated and then immediately terminated within
        the same planning step (e.g. the charging pointing is itself constrained).
        In that case the START_BATTERY_CHARGE enqueued at initiation has not run
        yet — letting it execute on the next step would start a charge slew (and
        cancel any science slew queued in the meantime) for a charge session that
        was already abandoned.  Returns True if such a pending command was removed.

        QueueDITL invariant: _initiate_charging (the only enqueue site) is gated
        on charging_ppt is None, and charging_ppt is not cleared until
        _terminate_charging_ppt runs.  Therefore at most one START_BATTERY_CHARGE
        can be in the queue at any time; the assert below enforces this.
        """
        pending = [
            command
            for command in self.command_queue
            if command.command_type == ACSCommandType.START_BATTERY_CHARGE
        ]
        assert len(pending) <= 1, (
            f"Invariant violated: {len(pending)} START_BATTERY_CHARGE commands "
            "in queue; expected at most 1"
        )
        if not pending:
            return False
        self.command_queue = [
            command
            for command in self.command_queue
            if command.command_type != ACSCommandType.START_BATTERY_CHARGE
        ]
        self._log_or_print(
            utime,
            "CHARGING",
            f"{unixtime2date(utime)}: Canceled pending START_BATTERY_CHARGE - "
            "charge session abandoned before it started",
        )
        return True

    def _end_battery_charge(self, utime: float) -> None:
        """Handle END_BATTERY_CHARGE command execution."""
        self._advance_attitude(utime).hold(utime)
        self._log_or_print(utime, "CHARGING", "Ending battery charge")

        # Clear the charging slew state immediately so _is_in_charging_mode returns False
        # This prevents staying in CHARGING mode while slewing back to science
        if self.last_slew is not None and self.last_slew.obstype == ObsType.CHARGE:
            self.last_slew = None
        self.science_observation_active = False

        # Queue-driven scheduling owns the next science target. Returning to the
        # previous PPT here can resurrect a closed observation after charging.
        if self.last_ppt is not None:
            self._log_or_print(
                utime,
                "CHARGING",
                "Charge complete; awaiting next target command",
            )
