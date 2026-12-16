from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from datetime import datetime, timezone
from math import ceil, floor
from typing import Protocol, TypedDict

import numpy as np
import numpy.typing as npt
import rust_ephem
from pydantic import BaseModel, ConfigDict

from ..common import (
    ACSMode,
    DITLEventType,
    ObsType,
    angular_separation,
    dtutcfromtimestamp,
    radec2vec,
    scbodyvector,
    unixtime2date,
    whole_steps,
)
from ..common.enums import ACSCommandType, SlewAlgorithm
from ..common.ephemeris import position_vectors
from ..common.numerics import TIME_TOLERANCE_S
from ..common.vector import (
    attitude_to_quat,
    quaternion_attitude_delta,
    quaternion_to_rotation_matrix,
)
from ..config import (
    DAY_SECONDS,
    AttitudeConstraintScope,
    MissionConfig,
)
from ..config.acs import AttitudeControlSystem, scheduled_slew_time
from ..config.constraint import (
    all_attitude_constraint_name,
    attitude_constraint_name_for_scopes,
    attitude_constraint_scope_label,
)
from ..config.data_storage import DataStorage, RecorderView
from ..config.observation_timing import ObservationTiming
from ..schedulers import ActivitySchedulingError, DispatchPolicy, SchedulingContext
from ..schedulers.allocator import Allocation, LongRangeAllocator
from ..schedulers.recorder import contact_downlink_gb
from ..simulation.acs_command import ACSCommand
from ..simulation.activity_charging import can_finish_before_recharge
from ..simulation.attitude import AttitudeState, AttitudeTrajectory
from ..simulation.emergency_charging import EmergencyCharging
from ..simulation.idle_safety import IdleSafetyPlanner
from ..simulation.momentum_budget import MomentumLimitError
from ..simulation.momentum_planning import (
    IdleMomentumCertificate,
    MomentumObservationPlanner,
)
from ..simulation.passes import Pass, pass_slew_trigger_buffer
from ..simulation.roll import optimum_body_roll, optimum_instrument_roll
from ..simulation.safe_hold import holds_power_positive
from ..simulation.slew import Slew
from ..targets import (
    DESATURATION_OBSID,
    Plan,
    PlanEntry,
    Pointing,
    Queue,
    ScheduledActivity,
    TargetSlewEstimate,
    assign_obsids,
)
from ..targets.activity import uses_instrument, visit_seconds
from ..targets.merit import MeritBreakdown, MeritModel
from ..targets.plan_entry import (
    ActivityInterruption,
    ParallelActivity,
    instrument_modes_of,
    observing_constraint_of,
    snapshot_min_seconds,
)
from ..targets.sequence import ObservationSequence
from ..targets.too import TOORequest
from .ditl_log import DITLLog
from .ditl_mixin import AttitudeRateContinuityError, DITLMixin, MomentumProfile
from .ditl_stats import DITLStats
from .plan_validator import (
    PlanExecutionMismatch,
    PlanExecutionMismatchError,
    PlanExecutionValidator,
    entry_obstype,
)
from .telemetry import Housekeeping, PayloadData

RECORDER_ROOM_TOLERANCE_GB = 1e-9
_ROOM_BISECTIONS = 40
"""Halvings of the room's search: 20 Gb to a fraction of a kilobit."""
"""What dispatch keeps the recorder below its planning limit by, as the
schedulers' ledger does: the recorder's red alert fires at the threshold."""


class _ObservationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    start: float
    requested: float
    recorder_room: float | Mapping[str, float] | None


class _ScienceWindow(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    deadline: float
    requested: float
    collection_begin: float


class _PausedActivity(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: ScheduledActivity
    remaining_seconds: float


class _PendingCommandStatus(TypedDict):
    type: str
    execution_time: float
    time_formatted: str


class ACSQueueStatus(TypedDict):
    """Diagnostic snapshot of the ACS command queue, for debugging the state machine."""

    queue_size: int
    pending_commands: list[_PendingCommandStatus]
    current_slew: str | None
    acs_mode: str


class _HasTimestampMethod(Protocol):
    """An ephemeris timestamp entry exposing a datetime-like timestamp() method.

    Covers datetime and datetime-like adapter objects (e.g. astropy Time
    subclasses used in tests); real rust_ephem.Ephemeris.timestamp arrays
    yield np.datetime64 scalars instead, which have no such method.
    """

    def timestamp(self) -> float: ...


class _ScienceDeadlineInputs(BaseModel):
    """Target-independent deadline components for one scheduler fetch."""

    model_config = ConfigDict(frozen=True)

    simulation_end: float
    charge_deadline: float | None
    request_openings: list[tuple[float, float, int]] = []
    """The requests whose windows are still to open, from the queue."""


class _CommittedTOO(BaseModel):
    """An admitted replacement whose predecessor has reserved teardown."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    request: TOORequest
    target: Pointing
    prepared: Pointing
    slew: Slew
    interrupted: Pointing
    value: MeritBreakdown
    dispatch_time: float
    momentum_recovery: Slew | None = None


class _SequenceRun(BaseModel):
    """A visit of a sequence target under way, step by step."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    parent: Pointing
    """The sequence target, credited with each step's science or calibration."""
    index: int
    """The step being observed."""
    begun: float
    """When the visit began."""
    advancing: bool = False
    """Whether the step's observation is ending because the step is over,
    rather than being cut short."""
    ending: bool = False
    """Whether the visit ends with this step, whose cleanup and handoff are
    then its last."""
    rate_fraction: float = 1.0
    """The slew rate admitted for this visit, including its internal slews."""
    optimum: float | None = None
    """The power-optimal instrument roll found at the visit's last change
    of pointing, held through the steps at that pointing."""

    @property
    def sequence(self) -> ObservationSequence:
        assert self.parent.sequence is not None
        return self.parent.sequence


class QueueDITL(DITLMixin, DITLStats):
    """
    Class to run a Day In The Life (DITL) simulation based on a target
    Queue. Rather than creating a observing plan and then running it, this
    dynamically pulls a target off the Queue when the current target is done.
    Therefore this is simulating a queue scheduled telescope. However, this
    makes for a very simple DITL simulator as we don't have to create a
    separate Plan first.
    """

    # QueueDITL-specific type definitions (types defined in DITLMixin are inherited)
    ppt: Pointing | None  # Override to use Pointing instead of PlanEntry
    charging_ppt: Pointing | None
    emergency_charging: EmergencyCharging
    utime: list[float]  # Override to specify float instead of generic list
    ephem: rust_ephem.Ephemeris  # Override to make non-optional
    queue: DispatchPolicy
    too_register: list[TOORequest]  # Register of pending TOO requests

    def __init__(
        self,
        config: MissionConfig,
        ephem: rust_ephem.Ephemeris | None = None,
        begin: datetime | None = None,
        end: datetime | None = None,
        queue: DispatchPolicy | None = None,
        calculate_field_of_regard: bool = False,
        allocator: LongRangeAllocator | None = None,
        allocation_bonus: float = 0.5,
        activities: Sequence[ScheduledActivity] = (),
    ) -> None:
        """Initialize a queue-driven DITL simulation.

        Args:
            queue: Policy that selects each next target. Defaults to an empty
                :class:`~conops.targets.TargetQueue`.
            allocator: Long-range allocator over the whole run. If given, the
                queue's remaining exposure is allocated again at the start of
                each of its bins, and targets allocated to the current bin are
                worth ``allocation_bonus`` more (see
                :class:`~conops.schedulers.LongRangeAllocator`). Needs the
                queue to be a :class:`~conops.targets.TargetQueue`.
            allocation_bonus: Fraction of an allocated target's value it gains
                while it has time allocated.
        """
        # Initialize mixin
        DITLMixin.__init__(
            self,
            config=config,
            ephem=ephem,
            begin=begin,
            end=end,
            calculate_field_of_regard=calculate_field_of_regard,
        )

        # Current target (already set in mixin but repeated for clarity)
        self.ppt = None

        # Pointing history
        self.plan = Plan(ground_contacts=self._booked_ground_contacts())

        # Power and battery history
        self.panel = list()
        self.batterylevel = list()
        self.charge_state = list()
        self.power = list()
        self.panel_power = list()
        # Eclipse tracking
        self.in_eclipse = list()
        self._ephem_utime_cache: list[float] | None = None
        self._ephem_utime_cache_source: npt.NDArray[np.datetime64] | None = None
        self._ppt_optimum_roll_cache: dict[
            tuple[float, float, float, int, int, int, int, int], float
        ] = {}
        self._idle_safety: IdleSafetyPlanner | None = None
        # Subsystem power tracking
        self.power_bus = list()
        self.power_payload = list()
        # Data recorder tracking
        self.recorder_volume_gb = list()
        self.recorder_fill_fraction = list()
        self.recorder_alert = list()
        self.data_generated_gb = list()
        self.data_downlinked_gb = list()

        # Event log
        self.log = DITLLog()

        self.activities = assign_obsids(activities)
        """Fixed-time activities, in time order: the observation under way
        ends when one begins, the spacecraft holds its attitude in ACTIVITY mode for
        its length, and no observation starts before it ends."""
        self._active_activity: ScheduledActivity | None = None
        self._activities_left: list[ScheduledActivity] = list(self.activities)
        """The activities that have not begun, in time order."""
        self._activity_started: float = 0.0
        self._activity_hold_begin: float = 0.0
        self._automatic_dumps: set[int] = set()
        # When safe mode was first on during the activity under way, and
        # whether it took the spacecraft from an attitude the activity asked for.
        self._activity_safe_mode: float | None = None
        self._activity_left_pose = False
        # The last answer of _momentum_cannot_wait, asked several times a step.
        self._dump_wait_forecast: tuple[float | None, bool] = (None, False)
        """The obsids of the dumps the simulation called for itself. Such a
        dump has no start it must keep, and waits for its firing attitude."""
        self._activity_slew: Slew | None = None
        self._activity_context: SchedulingContext | None = None
        self.skipped_activities: list[ScheduledActivity] = []
        """Activities not held because the instrument each serves observed
        nothing around it (``ScheduledActivity.skip_if_unused_seconds``)."""
        self.parallel_activities: list[dict[str, object]] = []
        """The stretches of scheduled activities taken beside observations
        (``ScheduledActivity.parallel_lead_seconds``), in time order: the
        activity's name and obsid, the host observation's obsid and name,
        the stretch's begin and end, and whether it completed the activity."""
        self._parallel_done: dict[int, float] = {}
        """Seconds of each parallel activity taken so far, by its obsid."""
        self._parallel_whole: dict[int, ScheduledActivity] = {}
        """Each parallel activity as it was given, by its obsid."""
        self._parallel_slews: list[float] = []
        """When each observation's slew ended."""
        self._parallel_host: object | None = None
        self._check_parallel_activities()
        self._activity_end: float = 0.0
        self._activity_attitude: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._paused_activity: _PausedActivity | None = None
        self._activity_continuation = False
        self._charge_deferred_activities: set[int] = set()
        self._charge_waiting_activity: int | None = None
        self._activity_waiting: ScheduledActivity | None = None
        """The activity due now that waits for the slew under way to end."""
        self._desaturations = 0
        self._dump_pending = False
        """A thruster dump called for at the planning level, to begin once the
        observation under way has ended and before another starts."""
        """How many thruster dumps dispatch has called for."""
        self._sequence: _SequenceRun | None = None
        """The sequence visit under way, if the observation is one of its steps."""

        # TOO (Target of Opportunity) register - holds pending TOOs
        self.too_register: list[TOORequest] = []
        # Queue target created for each activated TOO, keyed by id(TOORequest)
        self._too_targets: dict[int, Pointing] = {}
        self._committed_too: _CommittedTOO | None = None
        self._recorder_volume_projected_gb: float | dict[str, float] | None = None
        """The recorder's volume a preview of a later admission starts from."""
        self.merit_model = MeritModel(self.config)

        # Target Queue (use provided queue or create default)
        if queue is not None:
            self.queue = queue
            if self.queue.log is None:
                self.queue.log = self.log
        else:
            self.queue = Queue(
                config=self.config,
                log=self.log,
                ephem=self.ephem,
            )
        self.queue.coverage = self.coverage

        if allocator is not None:
            if not isinstance(self.queue, Queue):
                raise TypeError("an allocator needs the queue to be a TargetQueue")
            self.queue.allocation_bonus = allocation_bonus
        self.allocator = allocator
        self.allocation: Allocation | None = None
        """The allocation in force, if there is an allocator."""
        self._next_allocation: float | None = None

        # Wire log into ACS so it can log events
        self.acs.log = self.log

        # Initialize emergency charging manager (will be fully set up after ACS is available)
        self.charging_ppt = None
        self.emergency_charging = EmergencyCharging(
            config=self.config,
            starting_obsid=999000,
            log=self.log,
        )
        self._temporary_rejected_ppts: list[tuple[Pointing, bool]] | None = None
        self._retry_ppt_fetch_requested = False
        self._momentum_recovery: Slew | None = None
        self._momentum_idle_certificate: IdleMomentumCertificate | None = None

        # Track whether the last PPT fetch attempt was unsuccessful (no target dispatched).
        # Set True when the queue is empty or all candidates are rejected; False on
        # successful dispatch; None during a pass (spacecraft is occupied).
        self._ppt_unavailable: bool | None = None
        self._planned_gsp_keys: set[tuple[str, float, float]] = set()
        self._gsp_slew_plan_entries: dict[Slew, PlanEntry] = {}
        self._synced_executed_slew_count = 0
        self._dropped_science_windows: list[tuple[float, float, int]] = []
        self._attitude_constraint_violations: list[tuple[str, str] | None] = []
        self._active_gsp_end_time: float | None = None

    def get_acs_queue_status(self) -> ACSQueueStatus:
        """
        Get the current status of the ACS command queue.

        Returns a dictionary with queue diagnostics useful for debugging
        the queue-driven state machine.
        """
        return {
            "queue_size": len(self.acs.command_queue),
            "pending_commands": [
                {
                    "type": cmd.command_type.name,
                    "execution_time": cmd.execution_time,
                    "time_formatted": unixtime2date(cmd.execution_time),
                }
                for cmd in self.acs.command_queue
            ],
            "current_slew": type(self.acs.current_slew).__name__
            if self.acs.current_slew
            else None,
            "acs_mode": self.acs.acsmode.name,
        }

    def _too_target(self, too: TOORequest) -> Pointing:
        """Return the queue target for an active TOO, adding it on first use."""
        target = self._too_targets.get(id(too))
        if target is None:
            request = too.target_for(self.config)
            assert isinstance(request, Pointing)
            target = self.queue.add_request(request)
            self._too_targets[id(too)] = target
            self.log.log_event(
                utime=max(too.submit_time, self.ustart),
                event_type="TOO",
                description=f"Queued TOO {too.name} (obsid={too.obsid}, merit={too.merit})",
                obsid=too.obsid,
                acs_mode=self.acs.acsmode,
            )
        return target

    def _current_value(self) -> float:
        """Return the frozen value of the observation in progress."""
        if self.ppt is None:
            return -np.inf
        breakdown = self.ppt.merit_breakdown
        if breakdown is not None:
            return breakdown.value
        return float(self.ppt.merit)

    def _check_too_interrupt(self, utime: float, ra: float, dec: float) -> bool:
        """Queue newly active TOOs and interrupt the current observation for one.

        Every active TOO is queued before any interruption decision, so the
        choice does not depend on registration order. A TOO is a candidate to
        interrupt the observation in progress when:

        1. It is active (``submit_time <= utime``) and not yet dispatched.
        2. It may interrupt (``interrupt``), and the current observation's
           category is ``interruptible``.
        3. Its deadline, if any, has not passed.
        4. Its target is visible now.
        5. Its value now beats the current observation's frozen value.

        The best candidate must then pass normal dispatch admission (minimum
        exposure, slew timing, deadline and constraints) before the current
        observation is terminated. If none is admissible, the current
        observation keeps running.

        Reserving payload teardown commits to the admitted replacement. Later
        priority changes do not cancel that handoff; protective operations can
        still terminate the predecessor and supersede the commitment.

        With no observation in progress nothing is interrupted; the TOO is
        already in the queue for the next selection.

        Args:
            utime: Current simulation time
            ra: Current spacecraft RA
            dec: Current spacecraft Dec

        Returns:
            True if a TOO interrupt occurred, False otherwise
        """
        active: list[tuple[TOORequest, Pointing]] = []
        for too in self.too_register:
            if too.submit_time > utime or too.executed:
                continue
            target = self._too_target(too)
            if self.ppt is target or target.collected_seconds > 0:
                too.executed = True
                continue
            active.append((too, target))
        if self._committed_too is not None:
            return self._dispatch_committed_too(utime)
        if self.ppt is None or not active:
            return False
        if self._sequence is not None:
            # Nothing is inserted inside a sequence visit; the TOOs are
            # queued for the next selection.
            return False
        if self.merit_model.groups.position(int(self.ppt.obsid)) is not None:
            # No other science goes between the observations of a
            # consecutive group; the TOOs are queued for the next selection
            # after the group.
            return False
        if not self.merit_model.category(self.ppt).interruptible:
            # The observation's category does not allow it to be cut short;
            # the TOOs are already queued for the next selection.
            return False

        current_value = self._current_value()
        delivered_shares = (
            self.merit_model.delivered_shares(self.queue.targets)
            if self.merit_model.completion_deficit_weight > 0.0
            else None
        )
        outranking: list[tuple[TOORequest, Pointing, MeritBreakdown]] = []
        for too, target in active:
            if not too.interrupt:
                continue
            if too.deadline is not None and utime > too.deadline:
                continue
            visibility_window = target.visible(utime, utime)
            if not visibility_window:
                continue
            value = self.merit_model.value_terms(
                target,
                utime,
                base=too.merit,
                visibility_window=visibility_window,
                delivered_shares=delivered_shares,
            )
            # With the most the allocation can add: the bonus is for the
            # collection admission settles on, which the recorder or a
            # deadline may cut short of a snapshot, and a shorter collection
            # gets more of it. The admitted value is compared below.
            if isinstance(self.queue, Queue):
                bound = self.queue.allocation_bound(target, value.value)
                if bound:
                    value = value.model_copy(update={"allocation": bound})
            if value.value > current_value:
                outranking.append((too, target, value))
        if not outranking:
            return False

        cleanup_end = self._too_cleanup_end(utime)
        dispatch_time = (
            utime + ceil((cleanup_end - utime) / self.step_size) * self.step_size
        )
        if dispatch_time >= self._simulation_end_deadline():
            return False

        if dispatch_time > utime:
            # Installed motion does not predict queued commands. Leave the
            # observation intact until those commands have actually executed.
            if any(
                command.execution_time <= dispatch_time
                for command in self.acs.command_queue
            ):
                return False
            candidates = outranking
            while True:
                if not candidates:
                    return False
                commitment = self._preview_too_admission(
                    dispatch_time,
                    candidates,
                    now=utime,
                    # Where _reserve_too_cleanup will stop the collection: so
                    # that the cleanup is over by the dispatch time.
                    collection_stop=utime + dispatch_time - cleanup_end,
                )
                if commitment is None:
                    return False
                if commitment.value.value > current_value:
                    break
                # Admitted, the snapshot is worth no more than the
                # observation: it stays queued for the next selection, and
                # admission goes on over the other candidates.
                candidates = [
                    item for item in candidates if item[1] is not commitment.target
                ]
            if any(
                command.execution_time <= commitment.slew.slewstart
                for command in self.acs.command_queue
            ):
                return False
            # Commit to this admitted replacement before reserving teardown.
            # No later merit comparison or queue fetch can abandon the handoff.
            self._committed_too = commitment
            self._reserve_too_cleanup(
                utime + dispatch_time - cleanup_end, decision_time=utime
            )
            return False

        # Admit a replacement before touching the current observation. Only
        # the outranking TOOs are offered: every other target, including the
        # interrupted observation, is held out of this selection.
        interrupted = self.ppt
        ppt_unavailable = self._ppt_unavailable
        sequence_before = self._sequence
        candidates = outranking
        while True:
            if not candidates:
                return False
            offered = {id(target) for _, target, _ in candidates}
            held_out = [
                target
                for target in [*self.queue.targets, interrupted]
                if not target.done and id(target) not in offered
            ]
            for target in held_out:
                target.done = True
            self.ppt = None
            try:
                # A just-issued charge/pass termination can replace tracking
                # with a braking arc. Commit that command before predicting
                # the slew; a later pass finds it already processed.
                pointing = self._process_due_acs_commands(utime)
                if pointing is not None:
                    ra, dec = pointing[:2]
                # Admitted without commanding its slew: the value admission
                # settles on decides whether the observation is cut at all.
                slew = self._fetch_new_ppt(utime, ra, dec, enqueue_slew=False)
                replacement = self.ppt
            finally:
                self.ppt = interrupted
                for target in held_out:
                    target.done = False
            if replacement is None or slew is None:
                self._sequence = sequence_before
                self._ppt_unavailable = ppt_unavailable
                return False
            taken = (
                self._sequence.parent
                if self._sequence is not None
                and self._sequence.parent is not replacement
                else replacement
            )
            too, _, offered_at = next(
                item
                for item in candidates
                if item[1] is replacement or item[1] is taken
            )
            # The value admission settled on, over the collection it admitted;
            # a queue that leaves no breakdown admitted it at the value offered.
            admitted = replacement.merit_breakdown or offered_at
            if admitted.value > current_value:
                break
            # Selection is by score, eligibility by value: a higher-scoring
            # candidate worth no more than the observation must not shut out
            # one that is worth more. Admission goes on without it.
            self._ppt_unavailable = ppt_unavailable
            self._sequence = sequence_before
            candidates = [
                item
                for item in candidates
                if item[1] is not replacement and item[1] is not taken
            ]
        self.log.log_event(
            utime=utime,
            event_type="TOO",
            description=(
                f"TOO interrupt: {too.name} (obsid={too.obsid}, "
                f"{admitted.describe()}) preempting current observation "
                f"(value={current_value:g})"
            ),
            obsid=too.obsid,
            acs_mode=self.acs.acsmode,
        )
        # Don't cut short a sequence visit admission already began.
        replacement_run = self._sequence
        self._sequence = None
        self._terminate_ppt(
            utime,
            reason=f"Preempted by TOO {too.name} (obsid={too.obsid})",
            interrupted=True,
            mark_done=False,  # Don't mark as done, it was interrupted
        )
        self.ppt = replacement
        self._sequence = replacement_run
        self._command_ppt_slew(utime, slew)
        too.executed = True
        return True

    def _recorder_volume_at(
        self, now: float, later: float, *, collection_stop: float | None = None
    ) -> float | dict[str, float]:
        """The recorder's volume projected from ``now`` to ``later``, while
        the observation under way goes on: its science until its collection
        ends, or ``collection_stop`` where a replacement will cut it there,
        and housekeeping for the whole steps between at the ``SCIENCE`` rate
        or the waiting rate, whichever is higher, as a bound on what the
        steps generate."""
        if isinstance(self.config.data_storage, DataStorage):
            return {
                name: self._store_volume_at(
                    view, now, later, collection_stop=collection_stop
                )
                for name, view in self.config.recorder_views().items()
            }
        return self._store_volume_at(
            self.config, now, later, collection_stop=collection_stop
        )

    def _store_volume_at(
        self,
        config: MissionConfig | RecorderView,
        now: float,
        later: float,
        *,
        collection_stop: float | None,
    ) -> float:
        volume = float(config.recorder.current_volume_gb)
        if later <= now:
            return volume
        step = float(self.step_size)
        span = whole_steps(later - now, step)
        volume += max(
            config.housekeeping_while_waiting(span),
            config.housekeeping_generated(span, mode=ACSMode.SCIENCE),
        )
        ppt = self.ppt
        if ppt is not None and ppt.collection_end is not None:
            until = min(float(ppt.collection_end), later)
            if collection_stop is not None:
                until = min(until, collection_stop)
            collecting = max(0.0, until - now)
            if collecting > 0.0 and getattr(ppt, "calibration", False) is not True:
                science = ppt.science_data
                modes = instrument_modes_of(ppt)
                volume += float(
                    config.science_generated(
                        collecting, science=science, instrument_modes=modes
                    )
                    - config.science_generated(
                        0.0, science=science, instrument_modes=modes
                    )
                )
        return volume

    def _preview_too_admission(
        self,
        dispatch_time: float,
        candidates: list[tuple[TOORequest, Pointing, MeritBreakdown]],
        *,
        now: float | None = None,
        collection_stop: float | None = None,
    ) -> _CommittedTOO | None:
        """Run normal admission on an isolated queue, target state and event
        log, at ``dispatch_time``, with the recorder's volume projected from
        ``now`` to then: what the observation under way generates until the
        replacement cuts its collection, at ``collection_stop``, and its
        cleanup after, is on the recorder when the replacement starts."""
        assert self.ppt is not None
        preview = copy(self)
        preview.log = DITLLog()
        preview._recorder_volume_projected_gb = self._recorder_volume_at(
            dispatch_time if now is None else now,
            dispatch_time,
            collection_stop=collection_stop,
        )
        # Config and ephemeris are read-only admission inputs and may contain
        # native objects that cannot be copied. Copy the policy's mutable state,
        # including all target metadata, caches, ordering and current time.
        memo: dict[int, object] = {
            id(self.config): self.config,
            id(self.ephem): self.ephem,
            id(self.constraint): self.constraint,
            id(
                self.spacecraft_bus.attitude_control
            ): self.spacecraft_bus.attitude_control,
            id(
                self.config.payload.observation_timing
            ): self.config.payload.observation_timing,
            id(self.log): preview.log,
        }
        for target in self.queue.targets:
            for runtime in (
                target.config,
                target.constraint,
                target.acs_config,
                target.ephem,
                target.saa,
            ):
                if runtime is not None:
                    memo[id(runtime)] = runtime
        if self.queue.log is not None:
            memo[id(self.queue.log)] = preview.log
        preview.queue = deepcopy(self.queue, memo)
        preview.queue.log = preview.log
        preview._ppt_optimum_roll_cache = self._ppt_optimum_roll_cache.copy()
        offered = {id(memo[id(target)]) for _, target, _ in candidates}
        for target in preview.queue.targets:
            if id(target) not in offered:
                target.done = True
        preview.ppt = None
        future_ra, future_dec, _ = self.acs.predicted_attitude(dispatch_time)
        slew = preview._fetch_new_ppt(
            dispatch_time, future_ra, future_dec, enqueue_slew=False
        )
        if slew is None or preview.ppt is None:
            return None
        # A sequence's first step stands for it; the candidate is its parent.
        taken = preview._sequence.parent if preview._sequence is not None else None
        too, target, value = next(
            item
            for item in candidates
            if memo[id(item[1])] is preview.ppt or memo[id(item[1])] is taken
        )
        # The value admission settled on, over the collection it admitted.
        admitted = preview.ppt.merit_breakdown or value
        return _CommittedTOO(
            request=too,
            target=target,
            prepared=preview.ppt,
            slew=slew,
            interrupted=self.ppt,
            value=admitted,
            dispatch_time=dispatch_time,
            momentum_recovery=preview._momentum_recovery,
        )

    def _dispatch_committed_too(self, utime: float) -> bool:
        """Dispatch the admitted replacement once its reserved teardown is over."""
        commitment = self._committed_too
        assert commitment is not None
        if self.ppt is not commitment.interrupted or utime > commitment.dispatch_time:
            # Protective operations can supersede a science observation. Never
            # revive a handoff after its predecessor or dispatch tick is gone.
            self._committed_too = None
            return False
        if utime < commitment.dispatch_time:
            return False
        self._committed_too = None
        target = commitment.target
        prepared = commitment.prepared
        if isinstance(getattr(target, "sequence", None), ObservationSequence):
            # The admitted observation is the sequence's first step.
            target = self._begin_sequence(target, utime)
        for name in (
            "begin",
            "end",
            "slewtime",
            "slewdist",
            "slewpath",
            "roll",
            "spacecraft_attitude",
            "instrument_name",
            "slew_rate_fraction",
            "collection_begin",
            "collection_end",
            "merit",
        ):
            setattr(target, name, getattr(prepared, name))
        target.merit_breakdown = prepared.merit_breakdown
        commitment.slew.at = target
        self.log.log_event(
            utime=utime,
            event_type="TOO",
            description=(
                f"TOO interrupt: {commitment.request.name} "
                f"(obsid={target.obsid}, {commitment.value.describe()}) "
                "dispatching after reserved cleanup/handoff"
            ),
            obsid=target.obsid,
            acs_mode=self.acs.acsmode,
        )
        # Don't cut the replacement's sequence visit when the old one ends.
        replacement_run = self._sequence
        self._sequence = None
        self._terminate_ppt(
            utime,
            reason=f"Preempted by TOO {commitment.request.name} (obsid={target.obsid})",
            interrupted=True,
            mark_done=False,
        )
        self.ppt = target
        self._momentum_recovery = commitment.momentum_recovery
        self._sequence = replacement_run
        self.acs.slew_dists.append(commitment.slew.slewdist)
        self.acs.enqueue_command(
            ACSCommand(
                command_type=ACSCommandType.SLEW_TO_TARGET,
                execution_time=commitment.slew.slewstart,
                slew=commitment.slew,
            )
        )
        self._ppt_unavailable = False
        commitment.request.executed = True
        return True

    def _too_cleanup_end(self, utime: float) -> float:
        """Return the earliest task end if collection stops for a TOO now."""
        ppt = self.ppt
        post_collection = (
            self._ppt_timing(ppt).post_collection_seconds if ppt is not None else 0.0
        )
        if (
            ppt is None
            or ppt.collection_begin is None
            or ppt.collection_end is None
            or post_collection <= 0
            or utime <= ppt.collection_begin
            or utime >= ppt.end
        ):
            return utime
        return min(ppt.end, utime + post_collection)

    def _reserve_too_cleanup(self, utime: float, *, decision_time: float) -> None:
        """Stop future collection after a replacement passed delayed admission."""
        self._reserve_cleanup(
            utime,
            decision_time=decision_time,
            event_type="TOO",
            before="TOO",
            waiting="preemption",
        )

    def _reserve_cleanup(
        self,
        stop: float,
        *,
        decision_time: float,
        event_type: DITLEventType,
        before: str,
        waiting: str,
    ) -> None:
        """Stop the observation under way collecting at ``stop`` and end it
        when its cleanup and handoff budget is paid, so that what is
        ``waiting`` for it can begin then. Nothing changes where collection
        was to stop by ``stop`` anyway."""
        ppt = self.ppt
        assert ppt is not None and ppt.collection_end is not None
        if ppt.collection_begin is not None:
            stop = max(stop, ppt.collection_begin)
        if stop >= ppt.collection_end:
            return
        # Collection from earlier steps is already accounted for. Shorten
        # only the future window, then keep its full teardown budget.
        post = self._ppt_timing(ppt).post_collection_seconds
        ppt.collection_end = stop
        ppt.end = min(ppt.end, stop + post)
        if self.plan and self.plan[-1].begin == ppt.begin:
            self.plan[-1].collection_end = ppt.collection_end
            self.plan[-1].end = ppt.end
        self.log.log_event(
            utime=decision_time,
            event_type=event_type,
            description=(
                f"Reserved {before} cleanup for obsid {ppt.obsid}; collection "
                f"stops at {unixtime2date(stop)}, {waiting} "
                f"waits for cleanup/handoff until {unixtime2date(ppt.end)}"
            ),
            obsid=ppt.obsid,
            acs_mode=self.acs.acsmode,
        )

    def calc(self) -> bool:
        """Run the simulation; an unexecutable momentum state fails diagnostically."""
        try:
            return self._calc()
        except MomentumLimitError as exc:
            self._report_momentum_failure(exc)
            return False

    def _calc(self) -> bool:
        """
        Run the DITL (Day In The Life) simulation.

        This simulation uses a queue-driven ACS (Attitude Control System) where
        spacecraft state transitions (slews, passes, etc.) are managed through
        a command queue, providing explicit, traceable control flow.

        An attitude fault returns False while retaining diagnostic outputs.
        With the default fault policy, the simulation completes in safehold.
        """
        # Reset per-run state so re-runs on the same instance start clean
        self._attitude_constraint_violations = []
        self._active_gsp_end_time = None
        self._committed_too = None
        if self._run_started:
            self.plan = Plan(ground_contacts=self._booked_ground_contacts())
            self.charging_ppt = None
            self.emergency_charging.current_charging_ppt = None
            self._planned_gsp_keys.clear()
            self._gsp_slew_plan_entries.clear()
            self._synced_executed_slew_count = 0
            self._ppt_unavailable = None
        self._ppt_optimum_roll_cache.clear()
        self._momentum_recovery = None
        self._momentum_idle_certificate = None

        # If begin/end datetimes are naive, assume UTC by making them timezone-aware
        if self.begin.tzinfo is None:
            self.begin = self.begin.replace(tzinfo=timezone.utc)
        if self.end.tzinfo is None:
            self.end = self.end.replace(tzinfo=timezone.utc)

        self._begin_fault_run()
        self.acs.solar_array_drive_state = self.config.solar_panel.initial_drive_state()

        # Check that ephemeris is set
        assert self.ephem is not None, "Ephemeris must be set before running DITL"

        # Set step_size from ephem
        self.step_size = self.ephem.step_size
        self._reset_stored_momentum_tracker()

        # Set ACS ephemeris if not already set
        if self.acs.ephem is None:
            self.acs.ephem = self.ephem

        # Set up timing and schedule passes
        if not self._setup_simulation_timing():
            return False
        self._idle_safety = IdleSafetyPlanner(self.config, self.uend)

        # Schedule groundstation passes (these will be queued in ACS)
        self._schedule_groundstation_passes()

        # Set up simulation length from begin/end datetimes
        simlen = int((self.end - self.begin).total_seconds() / self.step_size)
        self._dropped_science_windows.clear()
        self._next_allocation = None

        # DITL loop
        for i in range(simlen):
            utime = self.ustart + i * self.step_size
            self._allocate_if_due(utime)

            # Track PPT in timeline
            self._track_ppt_in_timeline()

            # Get current pointing and mode from ACS
            ra, dec, roll, obsid = self._pointing(utime)
            self._sync_acs_slew_metadata()
            mode = self.acs.get_mode(utime)

            # Check pass timing and manage passes
            pass_command_due = self._check_and_manage_passes(utime, ra, dec, roll)
            if pass_command_due:
                ra, dec, roll, obsid = self._pointing(utime)
                self._sync_acs_slew_metadata()
                mode = self.acs.get_mode(utime)

            # Take a step of a parallel activity beside the observation
            self._take_activities_in_parallel(utime, mode)

            # Begin or end a scheduled activity due now
            if self._manage_activities(utime, ra, dec, roll):
                ra, dec, roll, obsid = self.acs.pointing(utime)
                self._sync_acs_slew_metadata()
                mode = self.acs.get_mode(utime)

            # Handle spacecraft operations based on current mode
            self._handle_mode_operations(mode, utime, ra, dec)

            same_tick_pointing = self._process_due_acs_commands(utime)
            if same_tick_pointing is not None:
                ra, dec, roll, obsid = same_tick_pointing

            # Close PPT timeline segment if no active observation
            self._close_ppt_timeline_if_needed(utime)

            # Re-query attitude after operations when they changed mode or queued
            # an immediate command. This keeps IDLE telemetry from inheriting the
            # stale science attitude after an observation terminates.
            ra, dec, roll, obsid, mode = self._refresh_pointing_after_operations(
                mode, utime, ra, dec, roll, obsid
            )

            # Record pointing and mode
            self._record_pointing_data(ra, dec, roll, obsid, mode)

            # Calculate and record power data
            self._record_power_data(
                i, utime, ra, dec, roll, mode, in_eclipse=self.acs.in_eclipse
            )

            self._reserve_pending_charge_cleanup(utime)

            # Handle data generation and downlink
            self._handle_data_management(utime, mode)

            # Create housekeeping snapshot from current timestep state
            hk = self._create_housekeeping_record(utime, ra, dec, roll, mode)
            self.telemetry.housekeeping.append(hk)
            self._momentum_at_capacity(utime, obsid if self.ppt is not None else None)

            # Fault management checks (e.g., battery level thresholds)
            self._handle_fault_management(utime, hk)

        # Make sure an active PPT ends at the simulation boundary.
        if (
            self.config.spacecraft_bus.attitude_control.stored_momentum.capacity_enabled
            is True
        ):
            # Include the last interval, even when no housekeeping tick lands
            # on the simulation end. No optimistic unvalidated tail.
            self.acs._advance_attitude(self.uend)
        if self.plan and self.ppt is not None:
            self._close_last_plan_entry(self.uend)
        if self._active_activity is not None:
            self._end_activity(self.uend)

        attitude_fault = any(
            event.name
            in (
                "idle_safety",
                "attitude_execution",
                "attitude_braking",
                "attitude_recovery",
            )
            and event.event_type == "operational_fault"
            for event in self.fault_management.events
        )
        for validate in (
            self._assert_attitude_rate_continuity,
            self._assert_plan_matches_execution,
        ):
            try:
                validate()
            except (AttitudeRateContinuityError, PlanExecutionMismatchError) as exc:
                if not attitude_fault:
                    raise
                # A diagnosed operational failure is not a valid science plan.
                # Preserve both audits, without turning safehold into a crash.
                self.fault_management.report_fault(
                    utime=self.uend,
                    name=type(exc).__name__,
                    cause=str(exc),
                    metadata={},
                    acs=self.acs,
                )
        self._attach_execution_timeseries_to_plan()

        if attitude_fault:
            self.log.log_event(
                utime=self.uend,
                event_type="ERROR",
                description="Run completed with an attitude fault; not a valid science plan. See fault_management.events.",
                acs_mode=self.acs.acsmode,
            )
        return not attitude_fault

    # ── Scheduled activities ──────────────────────────────────────────────

    def _instrument_unused(self, instrument: str, utime: float) -> tuple[float, float]:
        """The stretch around ``utime`` in which ``instrument`` is known to
        observe nothing: from its last observation in this run, or the run's
        start where it has made none, to the end of a consecutive group
        under way that does not use it, or ``utime`` where there is none."""
        since = self.ustart
        for entry in reversed(self.plan.entries):
            if entry_obstype(entry) != ObsType.AT or not uses_instrument(
                entry, instrument
            ):
                continue
            # An observation under way ends later than now: in use now.
            since = min(float(entry.end), utime) if entry.end else utime
            break
        until = utime
        under_way = getattr(self.queue, "groups_under_way", None)
        for _, members in under_way() if callable(under_way) else []:
            if any(uses_instrument(member, instrument) for member in members):
                continue
            until = max(until, utime + sum(visit_seconds(m) for m in members))
        return since, until

    def _skip_unused_activities(self, utime: float) -> None:
        """Skip each activity whose instrument is known to observe nothing
        for long enough around it (``skip_if_unused_seconds``). A skipped
        activity is not held and reserves no time."""
        for activity in list(self._activities_left):
            if not activity.skippable or activity.for_instrument is None:
                continue
            since, until = self._instrument_unused(activity.for_instrument, utime)
            if not activity.skipped_in(since, until):
                continue
            self._activities_left = [
                a for a in self._activities_left if a is not activity
            ]
            self.skipped_activities.append(activity)
            self.log.log_event(
                utime=utime,
                event_type="ACTIVITY",
                description=(
                    f"Scheduled activity {activity.name} skipped: "
                    f"{activity.for_instrument} observes nothing from "
                    f"{unixtime2date(since)} to {unixtime2date(until)}"
                ),
                obsid=activity.obsid,
                acs_mode=self.acs.acsmode,
            )

    def _check_parallel_activities(self) -> None:
        """Raise unless each parallel activity puts its instrument in one of
        that instrument's internal modes."""
        for activity in self.activities:
            if not activity.parallel:
                continue
            name = activity.for_instrument
            assert name is not None
            instrument = next(
                (i for i in self.config.payload.instruments if i.name == name), None
            )
            own = (
                instrument.mode(activity.instrument_modes[name])
                if instrument is not None
                else None
            )
            if own is None or not own.internal:
                raise ValueError(
                    f"parallel activity {activity.name!r} needs "
                    f"{activity.instrument_modes[name]!r} to be an internal mode "
                    f"of {name!r} (InstrumentMode.internal)"
                )
            if activity.obsid is not None:
                self._parallel_whole[activity.obsid] = activity

    def _replace_activity(
        self, old: ScheduledActivity, new: ScheduledActivity | None
    ) -> None:
        """Put ``new`` where ``old`` waits to be held, or take it away."""
        kept: list[ScheduledActivity] = []
        for waiting in self._activities_left:
            if waiting is not old:
                kept.append(waiting)
            elif new is not None:
                kept.append(new)
        self._activities_left = kept
        if self._activity_waiting is old:
            self._activity_waiting = new

    def _settled_for(self, activity: ScheduledActivity, utime: float) -> bool:
        """Whether the spacecraft has been at rest long enough for
        ``activity`` since the last slew that counts for it."""
        if activity.settled_seconds <= 0.0:
            return True
        stopped = self._parallel_slews[-1] if self._parallel_slews else self.ustart
        return utime - stopped >= activity.settled_seconds

    def _parallel_host_at(self, utime: float, mode: ACSMode) -> Pointing | None:
        """The observation collecting at ``utime``, beside which an activity
        may be taken; None while slewing, settling, in a setup or cleanup
        step, in an activity, charging or in safe mode."""
        ppt = self.ppt
        if (
            ppt is None
            or mode != ACSMode.SCIENCE
            or self._active_activity is not None
            or ppt == self.charging_ppt
            or self.acs.in_safe_mode
            or ppt.collection_begin is None
            or ppt.collection_end is None
            or not float(ppt.collection_begin) <= utime < float(ppt.collection_end)
        ):
            return None
        return ppt

    def _take_activities_in_parallel(self, utime: float, mode: ACSMode) -> None:
        """Take a step of the first parallel activity that can be taken beside
        the observation collecting now (``ScheduledActivity.
        parallel_lead_seconds``): its instrument, in a non-observing mode in
        the observation, is put in the activity's mode for the step, the
        activity's data for the step is stored, and the block the activity
        would hold is shortened by the step, or dropped once nothing is left
        of it."""
        if not self._parallel_whole:
            return
        ppt = self.ppt
        if ppt is not None and ppt is not self._parallel_host:
            self._parallel_host = ppt
            if float(ppt.slewtime or 0.0) > 0.0:
                self._parallel_slews.append(float(ppt.begin) + float(ppt.slewtime))
        host = self._parallel_host_at(utime, mode)
        if host is None:
            return
        host_modes = host.instrument_modes_at(utime)
        payload = self.config.payload
        for activity in self._activities_left:
            if activity.parallel_from > utime:
                break
            name = activity.for_instrument
            if not activity.parallel or name is None or activity.obsid is None:
                continue
            host_mode = host_modes.get(name)
            if host_mode is not None and payload.observes_in(name, host_mode):
                continue
            if not self._settled_for(activity, utime):
                continue
            if activity.skippable:
                since, until = self._instrument_unused(name, utime)
                if activity.model_copy(update={"begin": utime}).skipped_in(
                    since, until
                ):
                    continue
            self._take_parallel_step(activity, host, utime)
            return

    def _take_parallel_step(
        self, activity: ScheduledActivity, host: Pointing, utime: float
    ) -> None:
        assert activity.obsid is not None and host.collection_end is not None
        whole = self._parallel_whole.get(activity.obsid, activity)
        left = float(activity.duration_seconds)
        taken = min(float(self.step_size), left, float(host.collection_end) - utime)
        if taken <= 0.0:
            return
        data_gb = float(activity.data_gb) * taken / left
        if data_gb > 0.0:
            piece = activity.model_copy(update={"data_gb": data_gb})
            self._add_activity_data(
                data_gb,
                piece.plan_entry(
                    self.config,
                    (float(self.acs.ra), float(self.acs.dec), float(self.acs.roll)),
                    begin=utime,
                ),
            )
        end = utime + taken
        stretches = host.parallel_activities
        last = stretches[-1] if stretches else None
        record = self.parallel_activities[-1] if self.parallel_activities else None
        if (
            last is not None
            and record is not None
            and last.obsid == activity.obsid
            and last.end == utime
            and record["host_obsid"] == host.obsid
            and record["end"] == utime
        ):
            stretches[-1] = last.model_copy(
                update={"end": end, "data_gb": last.data_gb + data_gb}
            )
            record["end"] = end
        else:
            stretches.append(
                ParallelActivity(
                    name=activity.name,
                    obsid=activity.obsid,
                    begin=utime,
                    end=end,
                    instrument_modes=activity.parallel_mode,
                    data_gb=data_gb,
                )
            )
            record = {
                "name": activity.name,
                "obsid": activity.obsid,
                "host_obsid": host.obsid,
                "host_name": host.name,
                "begin": utime,
                "end": end,
                "completed": False,
            }
            self.parallel_activities.append(record)
            self.log.log_event(
                utime=utime,
                event_type="ACTIVITY",
                description=(
                    f"Scheduled activity {activity.name} taken beside "
                    f"{host.name} (obsid={host.obsid}), "
                    f"{whole.duration_seconds - left:.0f}s of "
                    f"{whole.duration_seconds:.0f}s done before"
                ),
                obsid=activity.obsid,
                acs_mode=self.acs.acsmode,
            )
        done = self._parallel_done.get(activity.obsid, 0.0) + taken
        self._parallel_done[activity.obsid] = done
        if left <= taken:
            record["completed"] = True
            self._replace_activity(activity, None)
            self.log.log_event(
                utime=end,
                event_type="ACTIVITY",
                description=(
                    f"Scheduled activity {activity.name} completed beside "
                    "observations: no block is held for it"
                ),
                obsid=activity.obsid,
                acs_mode=self.acs.acsmode,
            )
            return
        self._replace_activity(
            activity,
            activity.model_copy(
                update={
                    "duration_seconds": left - taken,
                    "data_gb": float(activity.data_gb) - data_gb,
                }
            ),
        )

    def _manage_activities(
        self, utime: float, ra: float, dec: float, roll: float
    ) -> bool:
        """End the activity under way once it is over, and begin the one due
        now. An activity due while a slew is under way waits for the slew to
        end and then runs its full length, unless it is ``fixed``, when it
        begins at its start and the slew finishes inside it. One due while
        another activity is under way begins when that one ends, for its
        full length. Returns whether the spacecraft's state changed."""
        changed = False
        self._skip_unused_activities(utime)
        active = self._active_activity
        fault_safe = self.acs.in_safe_mode
        if active is not None and fault_safe:
            self._activity_meets_safe_mode(utime, (ra, dec, roll))
        if active is not None and utime >= self._activity_end:
            self._end_activity(utime)
            changed = True
        elif (
            active is not None
            and active.safe_hold
            and utime >= self._activity_hold_begin
        ):
            self.acs.begin_safe_hold()
        elif (
            active is not None
            and active.desaturation
            and active.attitude.fixed_pointing is not None
            and utime >= self._activity_hold_begin
        ):
            self.acs.begin_desaturation()
        elif (
            active is not None
            and not active.desaturation
            and utime >= self._activity_hold_begin
        ):
            self.acs.begin_activity_hold()
        if self._active_activity is None:
            if self._paused_activity is not None:
                waiting_for_recharge = not fault_safe and (
                    self.charging_ppt is not None or self.battery.battery_alert
                )
                if (
                    waiting_for_recharge
                    or self._slew_under_way(utime)
                    or self._gsp_activity_in_progress(utime)
                ):
                    return changed
                paused = self._paused_activity
                self._paused_activity = None
                source = paused.source.model_copy(
                    update={
                        "begin": utime,
                        "duration_seconds": paused.remaining_seconds,
                        "fixed": False,
                        "slide_seconds": 0.0,
                        "data_gb": 0.0,
                    }
                )
                self._begin_activity(source, utime, (ra, dec, roll), continuation=True)
                return True
            self._call_for_desaturation(utime)
            due = next(
                (
                    a
                    for a in self._activities_left
                    if a.begin <= utime and not self._dump_held_back(a, utime)
                ),
                None,
            )
            if due is None:
                due = self._activity_needing_ingress(utime)
            if due is not None:
                pending_source = due
                if not fault_safe and self.charging_ppt is not None:
                    self._defer_activity_for_charging(due, utime)
                    return changed
                if due.obsid in self._charge_deferred_activities:
                    if (
                        not fault_safe and self.battery.battery_alert
                    ) or self._gsp_activity_in_progress(utime):
                        return changed
                    due = due.model_copy(
                        update={"begin": utime, "fixed": False, "slide_seconds": 0.0}
                    )
                waits_for = self._activity_waits_for(due, utime)
                if waits_for is not None:
                    if self._activity_waiting is not due:
                        self._activity_waiting = due
                        self.log.log_event(
                            utime=utime,
                            event_type="ACTIVITY",
                            description=(
                                f"Scheduled activity {due.name} waits for {waits_for}"
                            ),
                            obsid=due.obsid,
                            acs_mode=self.acs.acsmode,
                        )
                    return changed
                if self._reserve_activity_cleanup(due, utime):
                    return changed
                if self._should_initiate_charging(
                    utime
                ) and not self._battery_fault_due(utime):
                    # Before starting a block, decide whether its whole hold
                    # can wait out the alert. Do not begin a zero-length
                    # calibration or generate its data just to cancel it.
                    ingress = None
                    pose = (ra, dec, roll)
                    begin = max(utime, due.begin)
                    explicit = due.attitude.kind != "inherited"
                    if explicit:
                        ingress = self._activity_ingress(due, utime)
                    if ingress is not None:
                        pose = (ingress.endra, ingress.enddec, ingress.endroll)
                        begin = max(
                            begin, self._activity_model().ceil_step(ingress.slewend)
                        )
                    end = begin + due.duration_seconds
                    assumed = due.hold_start_for_run(self.ustart)
                    if utime == self.ustart and assumed < self.ustart:
                        end = assumed + due.duration_seconds
                    # Without an ingress to its own attitude there is no hold
                    # to weigh against the recharge: admission decides.
                    if (
                        not explicit or ingress is not None
                    ) and not self._activity_fits_before_recharge(
                        due, utime, begin, end, pose, ingress
                    ):
                        self._initiate_charging(utime, ra, dec)
                        if self.charging_ppt is not None:
                            self._defer_activity_for_charging(due, utime)
                            return True
                self._begin_activity(due, utime, (ra, dec, roll))
                assert due.obsid is not None
                self._charge_deferred_activities.discard(due.obsid)
                self._activities_left = [
                    a for a in self._activities_left if a is not pending_source
                ]
                changed = True
        return changed

    def _activity_meets_safe_mode(
        self, utime: float, attitude: tuple[float, float, float]
    ) -> None:
        """Safe mode is on during the activity under way. It takes the
        spacecraft to its own attitude, so an activity that asked for one is
        no longer recorded as holding it: it runs on as one that holds the
        attitude it finds, recorded where safe mode has the spacecraft by
        the activity's end. A dump does not fire in safe mode, and is ended
        there (see :meth:`_end_activity`)."""
        active = self._active_activity
        assert active is not None
        if self._activity_safe_mode is None:
            self._activity_safe_mode = utime
        if self._activity_slew is not None:
            self._activity_slew = None
            self._activity_left_pose = True
            self.log.log_event(
                utime=utime,
                event_type="ACTIVITY",
                description=(
                    f"Safe mode began during scheduled activity {active.name}: "
                    "its requested attitude is not held, and it holds the "
                    "attitude safe mode has"
                ),
                obsid=active.obsid,
                acs_mode=self.acs.acsmode,
            )
        if self._activity_left_pose:
            self._activity_attitude = attitude

    def _defer_activity_for_charging(
        self, activity: ScheduledActivity, utime: float
    ) -> None:
        assert activity.obsid is not None
        if activity.obsid not in self._charge_deferred_activities:
            self._charge_deferred_activities.add(activity.obsid)
            self.log.log_event(
                utime=utime,
                event_type="ACTIVITY",
                obsid=activity.obsid,
                description=f"Scheduled activity {activity.name} deferred until emergency charging ends; full duration retained",
                acs_mode=self.acs.acsmode,
            )

    def _activity_fits_before_recharge(
        self,
        activity: ScheduledActivity,
        now: float,
        begin: float,
        end: float,
        attitude: tuple[float, float, float],
        ingress: Slew | None,
    ) -> bool:
        current = self.acs.current_slew
        if ingress is None and current is not None and current.is_slewing(now):
            ingress = current
            attitude = (current.endra, current.enddec, current.endroll)
        return can_finish_before_recharge(
            self.config,
            self._activity_model(),
            now=now,
            hold_begin=begin,
            hold_end=end,
            attitude=attitude,
            ingress=ingress,
            mode=activity.hold_mode,
            instrument_modes=activity.instrument_modes,
            charge_wh=float(self.battery.charge_level),
            drive_state=self.acs.solar_array_drive_state,
        )

    def _activity_model(self) -> SchedulingContext:
        """Geometry shared with the planners, for explicit activity ingress."""
        ctx = self._activity_context
        if ctx is None or ctx.begin != self.begin or ctx.end != self.end:
            ctx = self._activity_context = SchedulingContext(
                self.config, self.begin, self.end, step_size=self.step_size
            )
        return ctx

    def _activity_ingress(
        self,
        activity: ScheduledActivity,
        utime: float,
        *,
        hold_start: float | None = None,
        resumed: bool = False,
    ) -> Slew | None:
        """Find an ingress from the current handoff to the requested hold.

        During lookahead a fixed pose needs only a travel-time estimate.
        A power-positive request can choose among poses, so its estimate
        uses a reachable one. At admission both kinds require a clear
        slew, any IDLE wait, and the complete remaining hold.
        """
        assert activity.obsid is not None
        ctx = self._activity_model()
        start = ctx.ceil_step(self.acs.handoff_ready_time(utime))
        origin = self.acs.predicted_attitude(start)
        earliest = activity.begin if hold_start is None else hold_start
        begin = max(earliest, start)
        bounded = activity.fixed or activity.slides
        if (
            activity.attitude.kind == "power_positive"
            and bounded
            and not resumed
            and begin > activity.latest_start
        ):
            return None
        last_start = earliest if resumed else max(activity.latest_start, begin)
        end = min(last_start + activity.duration_seconds, self.uend)
        try:
            for pose in ctx.activity_attitudes(activity, begin, end):
                ingress = ctx.slew(
                    origin, pose, start, obstype=ObsType.IDLE, obsid=activity.obsid
                )
                if hold_start is None and activity.attitude.kind == "fixed":
                    return ingress
                arrival = ctx.ceil_step(float(ingress.slewend))
                hold_begin = max(earliest, arrival)
                if resumed:
                    if arrival > utime:
                        continue
                    hold_end = earliest + activity.duration_seconds
                else:
                    if bounded and hold_begin > activity.latest_start:
                        continue
                    hold_end = hold_begin + activity.duration_seconds
                held_end = min(hold_end, self.uend)
                # The poses are power-qualified up to ``end``. A request with
                # no latest start it must keep begins at the ingress's
                # arrival, which may hold it past ``end``.
                if (
                    activity.attitude.kind == "power_positive"
                    and held_end > end
                    and not holds_power_positive(
                        self.config,
                        activity.attitude,
                        pose,
                        hold_begin,
                        held_end,
                        activity.hold_mode,
                        activity.instrument_modes,
                    )
                ):
                    continue
                if self._activity_path_allowed(activity, ingress, hold_begin, held_end):
                    return ingress
        except ValueError as exc:
            raise ActivitySchedulingError(activity, str(exc)) from exc
        return None

    def _activity_path_allowed(
        self, activity: ScheduledActivity, ingress: Slew, hold_begin: float, end: float
    ) -> bool:
        ctx = self._activity_model()
        pose = (float(ingress.endra), float(ingress.enddec), float(ingress.endroll))
        return (
            ctx.first_slew_violation(ingress, ACSMode.SLEWING) is None
            and ctx.first_hold_violation(
                pose, ingress.slewend, hold_begin, ACSMode.IDLE
            )
            is None
            and ctx.first_hold_violation(pose, hold_begin, end, activity.hold_mode)
            is None
        )

    def _dump_held_back(self, activity: ScheduledActivity, utime: float) -> bool:
        """Whether ``activity`` is a dump the simulation called for that
        cannot begin yet. Such a dump has no start it must keep. Its fixed
        firing attitude can be blocked for part of every orbit, so it waits
        for the slew and the whole firing to be allowed, and gives way to a
        scheduled activity it would make late, unless the wheels would reach
        their capacity meanwhile. Until then it is not due, so the other
        activities are begun and prepared as usual. One still held back when
        the run ends is left to the next plan."""
        fixed = activity.attitude.fixed_pointing
        if (
            activity.obsid not in self._automatic_dumps
            or fixed is None
            or self.acs.in_safe_mode
        ):
            return False
        ingress = self._activity_ingress(activity, utime)
        assert ingress is not None  # fixed firing attitude
        arrival = self._activity_model().ceil_step(float(ingress.slewend))
        firing_begin = max(activity.begin, utime, arrival)
        firing_end = firing_begin + activity.duration_seconds
        if not self._activity_path_allowed(
            activity, ingress, firing_begin, min(firing_end, self.uend)
        ):
            return True
        # A scheduled activity that begins as the firing ends, holding the
        # attitude it finds, holds the firing attitude: so does each such
        # activity that follows at once. The attitude has to be allowed for
        # as long, or the spacecraft is kept at one it has to leave.
        kept = firing_end
        for a in self._activities_left:
            if (
                a.obsid in self._automatic_dumps
                or a.begin + a.duration_seconds <= utime
            ):
                continue
            if a.attitude.kind != "inherited" or a.begin > kept:
                break
            kept += a.duration_seconds
        ctx = self._activity_model()
        if (
            kept > firing_end
            and ctx.first_hold_violation(
                fixed, firing_end, min(kept, self.uend), ACSMode.IDLE
            )
            is not None
        ):
            return True
        late = self._activity_a_dump_delays(utime, firing_end, fixed)
        return late is not None and not self._momentum_cannot_wait(
            utime, firing_end - utime, fixed
        )

    def _activity_a_dump_delays(
        self, started: float, firing_end: float, fixed: tuple[float, float, float]
    ) -> ScheduledActivity | None:
        """The scheduled activity that could not begin by its latest start
        after a dump whose firing at ``fixed`` ends at ``firing_end``: the
        turn from the firing attitude to the activity's own has to fit
        between them, and an activity that holds the attitude it finds needs
        none. An activity that may slide is late only past its latest start.
        One that has run from its start by ``started``, when the turn to the
        firing attitude begins, is over."""
        ctx = self._activity_model()
        for a in self._activities_left:
            if (
                a.obsid in self._automatic_dumps
                or a.begin + a.duration_seconds <= started
            ):
                continue
            own = a.attitude.fixed_pointing
            turn = (
                ctx.ceil_step(
                    float(
                        ctx.slew(fixed, own, firing_end, obstype=ObsType.IDLE).slewend
                    )
                )
                - firing_end
                if own is not None
                else 0.0
            )
            if firing_end + turn > a.latest_start:
                return a
        return None

    def _momentum_cannot_wait(
        self, utime: float, length: float, fixed: tuple[float, float, float]
    ) -> bool:
        """Whether the wheels would reach their capacity if a dump that takes
        ``length`` from its turn to the end of its firing at ``fixed`` gave
        way to the scheduled activities: the stored momentum is forecast at
        the attitude held now, until the first time the dump could have
        fired without making an activity late."""
        capacity = self.config.spacecraft_bus.attitude_control.stored_momentum.total_capacity_n_m_s
        if self._stored_momentum_tracker is None or capacity is None:
            return False
        if self._dump_wait_forecast[0] == utime:
            return self._dump_wait_forecast[1]
        ctx = self._activity_model()
        opening = utime
        while opening + length < self.uend:
            late = self._activity_a_dump_delays(opening, opening + length, fixed)
            if late is None:
                break
            opening = ctx.ceil_step(
                max(opening + self.step_size, late.begin + late.duration_seconds)
            )
        attitude = (float(self.acs.ra), float(self.acs.dec), float(self.acs.roll))
        _, norms, _, _ = self._forecast_momentum(
            self._momentum_forecast_begin(utime),
            min(self.uend, opening + length),
            lambda _at: attitude,
            start_eci_n_m_s=self._momentum_forecast_state(attitude),
        )
        cannot = bool(len(norms) and norms.max() >= capacity)
        self._dump_wait_forecast = (utime, cannot)
        return cannot

    def _activity_needing_ingress(self, utime: float) -> ScheduledActivity | None:
        """Prepare a future explicit hold before its latest start is missed."""
        if self.acs.in_safe_mode:
            # Safe mode takes no turn but its own.
            return None
        for activity in self._activities_left:
            if (
                activity.attitude.kind == "inherited"
                or activity.begin <= utime
                or self._dump_held_back(activity, utime)
            ):
                continue
            release = self._activity_release_time(utime, anticipate_collection=True)
            slew = self._activity_ingress(activity, release)
            if slew is None:
                # Cancelling before collection can still leave time for ingress.
                release_now = self._activity_release_time(utime)
                if (
                    release_now < release
                    and self._activity_ingress(activity, release_now) is not None
                ):
                    return activity
                continue
            if slew.slewend + self.step_size >= activity.latest_start:
                return activity
        return None

    def _activity_release_time(
        self, utime: float, *, anticipate_collection: bool = False
    ) -> float:
        """Earliest release after stopping future collection and paying teardown."""
        ppt = self.ppt
        if (
            ppt is None
            or ppt is self.charging_ppt
            or ppt.collection_begin is None
            or ppt.collection_end is None
        ):
            return utime
        if utime <= ppt.collection_begin and not anticipate_collection:
            return utime
        post = self._ppt_timing(ppt).post_collection_seconds
        return self._activity_model().ceil_step(
            max(utime, min(ppt.end, max(utime, ppt.collection_begin) + post))
        )

    def _reserve_activity_cleanup(
        self, activity: ScheduledActivity, utime: float
    ) -> bool:
        """Cut only future collection, then wait for its reserved teardown."""
        release = self._activity_release_time(utime)
        if release <= utime:
            return False
        self._reserve_cleanup(
            utime,
            decision_time=utime,
            event_type="ACTIVITY",
            before=f"scheduled activity {activity.name}",
            waiting="the activity ingress",
        )
        return True

    def _activity_waits_for(
        self, activity: ScheduledActivity, utime: float
    ) -> str | None:
        """What a due activity waits for before it begins, if anything: a
        slew under way, unless the activity is fixed; or, within its slide
        window, the observation under way."""
        if not activity.fixed and self._slew_under_way(utime):
            return "the slew under way"
        if (
            activity.desaturation
            and activity.attitude.kind != "inherited"
            and self._sequence is not None
        ):
            return "the indivisible visit under way"
        ppt = self.ppt
        if (
            ppt is not None
            and ppt is not self.charging_ppt
            and utime < activity.latest_start
        ):
            if activity.attitude.kind != "inherited" and not self.acs.in_safe_mode:
                ingress = self._activity_ingress(
                    activity,
                    self._activity_release_time(utime, anticipate_collection=True),
                )
                if (
                    ingress is None
                    or ingress.slewend + self.step_size >= activity.latest_start
                ):
                    return None
            return (
                f"observation {ppt.obsid} under way, until "
                f"{unixtime2date(activity.latest_start)} at the latest"
            )
        return None

    def _call_for_desaturation(self, utime: float) -> None:
        """Call for a thruster dump where the stored momentum asks for one.
        At the planning level of the capacity a dump is pending: it begins
        between observations, once the one under way has ended and before
        another starts, holding the attitude the spacecraft has for the
        dump's length. At the capacity itself the dump is an emergency,
        recorded in fault management: it begins now, interrupting the
        observation under way once its cleanup and handoff budget is paid.
        One at a time: none is called for while one waits for a slew or is
        still to begin."""
        level = self._dump_level_n_m_s()
        tracker = self._stored_momentum_tracker
        if level is None or tracker is None:
            return
        if any(a.desaturation for a in self._activities_left):
            return
        if self.acs.in_safe_mode:
            # The thrusters do not fire in safe mode.
            return
        stored = tracker.stored_momentum_load_n_m_s
        capacity = self.config.spacecraft_bus.attitude_control.stored_momentum.total_capacity_n_m_s
        assert capacity is not None
        observing = self.ppt is not None and self.ppt is not self.charging_ppt
        obsid = self.ppt.obsid if observing and self.ppt is not None else None
        if self._momentum_at_capacity(utime, obsid):
            demand = self._momentum_demand_n_m_s(tracker)
            reached = (
                f"Fullest wheel at {demand / capacity:.1%} of its capacity "
                f"(stored momentum {tracker.stored_momentum_norm_n_m_s:.3f} N m s)"
                if tracker.limit_by_wheels
                else (
                    f"{'Actuator' if self._slew_momentum_enabled() else 'Stored'} "
                    f"momentum {demand:.3f} N m s has reached the "
                    f"{capacity} N m s capacity"
                )
            )
            self.log.log_event(
                utime=utime,
                event_type="MOMENTUM",
                description=(
                    f"{reached}: emergency thruster dump"
                    + (f" interrupts observation {obsid}" if obsid is not None else "")
                ),
                obsid=obsid,
                acs_mode=self.acs.acsmode,
            )
            self._dump_pending = False
            self._add_dump(self._dump_begin(utime))
            return
        if stored >= level and not self._dump_pending:
            self._dump_pending = True
            reached = (
                f"Fullest wheel at {stored / capacity:.1%} of its capacity "
                f"has reached the planning level {level / capacity:.1%} "
                f"(stored momentum {tracker.stored_momentum_norm_n_m_s:.3f} N m s)"
                if tracker.limit_by_wheels
                else (
                    f"Stored momentum {stored:.3f} N m s has reached the planning "
                    f"level {level:.3f} of the {capacity} N m s capacity"
                )
            )
            self.log.log_event(
                utime=utime,
                event_type="MOMENTUM",
                description=(
                    f"{reached}: thruster dump"
                    + (f" after observation {obsid}" if obsid is not None else "")
                ),
                obsid=obsid,
                acs_mode=self.acs.acsmode,
            )
        if self._dump_pending and self.ppt is None:
            self._dump_pending = False
            self._add_dump(utime)

    def _add_dump(self, begin: float) -> None:
        """Add a thruster dump due at ``begin`` to the activities, unless
        one the simulation called for is still to fire."""
        if self._dump_called_for() is not None:
            return
        dump = self.config.spacecraft_bus.attitude_control.stored_momentum.thruster_dump
        assert dump is not None
        obsid = DESATURATION_OBSID + self._desaturations
        fixed = dump.attitude.fixed_pointing
        if fixed is not None and not self.acs.in_safe_mode:
            # A fixed firing attitude can be blocked when the dump is called
            # for, by the Earth's limb once an orbit for one. The firing
            # begins at the first time the attitude can be held through it,
            # counted from when the slew to it would arrive.
            ctx = self._activity_model()
            start = ctx.ceil_step(self.acs.handoff_ready_time(begin))
            slew = ctx.slew(
                self.acs.predicted_attitude(start),
                fixed,
                start,
                obstype=ObsType.IDLE,
                obsid=obsid,
            )
            arrival = ctx.ceil_step(float(slew.slewend))
            # Whether it then gives way to a scheduled activity is decided
            # when it is due (see _dump_held_back), with the wheels as they
            # are by then.
            legal = ctx.first_legal_hold(
                fixed,
                arrival,
                dump.duration_seconds,
                ACSMode.DESAT,
                self.uend - dump.duration_seconds,
            )
            if legal is not None and legal > arrival:
                self.log.log_event(
                    utime=begin,
                    event_type="MOMENTUM",
                    description=(
                        "The dump's firing attitude cannot be held from "
                        f"{unixtime2date(arrival)}; the firing begins at "
                        f"{unixtime2date(legal)}"
                    ),
                    obsid=obsid,
                    acs_mode=self.acs.acsmode,
                )
                begin = legal
        activity = ScheduledActivity(
            name="Desaturation",
            begin=begin,
            duration_seconds=dump.duration_seconds,
            desaturation=True,
            obsid=obsid,
            attitude=dump.attitude,
        )
        self._desaturations += 1
        self._automatic_dumps.add(obsid)
        self.activities = sorted([*self.activities, activity], key=lambda a: a.begin)
        self._activities_left = sorted(
            [*self._activities_left, activity], key=lambda a: a.begin
        )
        # The dump answers any dump called for while an observation ran.
        self._dump_pending = False

    def _dump_called_for(self) -> ScheduledActivity | None:
        """The dump the simulation called for that has not begun, if any. One
        with a fixed firing attitude can wait some time for that attitude."""
        return next(
            (a for a in self._activities_left if a.obsid in self._automatic_dumps),
            None,
        )

    def _within_momentum(self, utime: float, ra: float, dec: float, slew: Slew) -> bool:
        """Whether the observation just selected begins as bounded, given
        the stored momentum forecast over it from the wheels as they are.

        It does where momentum is not tracked, where the forecast stays
        under the planning level, and where it reaches the level during
        the observation but not the capacity: the dump then follows the
        observation. Where the level is reached before the observation
        collects, the wheels are emptied first. Where the capacity would be
        reached, a plain observation ends where the level is reached, so
        the dump follows it and the rest is revisited, unless that leaves
        too little science, when the wheels are emptied first. A visit is
        indivisible: the wheels are emptied first where it fits from empty,
        and it is rejected where it does not. Returns False where the
        observation does not begin now."""
        tracker = self._stored_momentum_tracker
        level = self._dump_level_n_m_s()
        capacity = self.config.spacecraft_bus.attitude_control.stored_momentum.total_capacity_n_m_s
        ppt = self.ppt
        assert ppt is not None
        if tracker is None or level is None or capacity is None:
            return True
        slew_end = float(slew.slewstart) + float(slew.slewtime)
        if self._sequence is not None:
            # The observation is the visit's first step: the forecast runs
            # over the whole visit, which is taken whole or not at all.
            end, attitude_at, motions = self._visit_forecast(ppt, slew)
        else:
            end = float(ppt.end)
            attitude_at = self._observation_attitude(slew, [])
            motions = [slew]

        # The tracker holds the momentum at its last sample, a step ago.
        begin = self._momentum_forecast_begin(utime)
        times, norms, _, _ = self._forecast_momentum(
            begin,
            end,
            attitude_at,
            start_eci_n_m_s=self._momentum_forecast_state(attitude_at(begin)),
            slew=motions,
        )
        if len(norms) == 0 or norms.max() < level:
            return True
        if self._dump_called_for() is not None:
            # A dump is waiting for its firing attitude. The observation ends
            # by the dump's start, or, where that start has passed and the
            # dump is still held back, is ended when the dump can begin.
            # Science goes on until then within the capacity; past it, the
            # observation is passed over, and no second dump is called for.
            if norms.max() < capacity:
                return True
            self._retry_fetch_without_current_ppt(utime, ra, dec)
            return False
        visit = self._sequence is not None
        name = (
            f"the visit of {self._sequence.parent.obsid}"
            if self._sequence is not None
            else f"observation {ppt.obsid}"
        )
        at_level = float(times[int(np.argmax(norms >= level))])
        collects = (
            float(ppt.collection_begin)
            if ppt.collection_begin is not None
            else slew_end
        )
        if at_level <= collects:
            reached = (
                f"Fullest wheel at {norms[0] / capacity:.1%} of its capacity "
                f"reaches the planning level {level / capacity:.1%}"
                if tracker.limit_by_wheels
                else (
                    f"Stored momentum {norms[0]:.3f} N m s reaches the planning level "
                    f"{level:.3f}"
                )
            )
            reason = f"{reached} before {name} collects: thruster dump first"
        elif norms.max() < capacity:
            return True
        elif not visit:
            # The observation ends where the level is reached, with its minimum
            # snapshot collected: past the level, within the capacity, where
            # the level comes first. Too little within the capacity: from
            # empty wheels if that gives the minimum, else not at all.
            timing = self._ppt_timing(ppt)
            was_end = ppt.end
            floor_cut = (
                utime + floor((at_level - utime) / self.step_size) * self.step_size
            )
            ppt.end = floor_cut
            ppt.set_collection_window(timing)
            if ppt.exposure < snapshot_min_seconds(ppt):
                assert ppt.collection_begin is not None
                least = ppt.collection_begin + snapshot_min_seconds(ppt)
                least += timing.post_collection_seconds
                ppt.end = (
                    utime + ceil((least - utime) / self.step_size) * self.step_size
                )
                ppt.set_collection_window(timing)
            cut = float(ppt.end)
            within = cut <= was_end and bool(norms[times <= cut].max() < capacity)
            if within:
                self.log.log_event(
                    utime=utime,
                    event_type="MOMENTUM",
                    description=(
                        f"Observation {ppt.obsid} ends at {unixtime2date(cut)}, "
                        + (
                            "where the stored momentum reaches the planning level"
                            if cut == floor_cut
                            else "with its minimum snapshot, past the planning level"
                        )
                        + "; the thruster dump follows it"
                    ),
                    obsid=ppt.obsid,
                    acs_mode=self.acs.acsmode,
                )
                return True
            ppt.end = was_end
            ppt.set_collection_window(timing)
            from_empty = self._forecast_momentum(
                begin, cut, attitude_at, start_eci_n_m_s=None, slew=motions
            ).norms
            if cut > was_end or (len(from_empty) and from_empty.max() >= capacity):
                self.log.log_event(
                    utime=utime,
                    event_type="MOMENTUM",
                    description=(
                        f"Observation {ppt.obsid} held out: its minimum snapshot "
                        f"stores more than the {capacity} N m s capacity from empty "
                        "wheels now"
                    ),
                    obsid=ppt.obsid,
                    acs_mode=self.acs.acsmode,
                )
                # Held out of this selection: the torque varies around the
                # orbit, so the minimum may fit later.
                self._retry_fetch_without_current_ppt(utime, ra, dec)
                return False
            reason = (
                f"Stored momentum would reach the {capacity} N m s capacity before "
                f"{name} collects its minimum snapshot: thruster dump first"
            )
        else:
            from_empty = self._forecast_momentum(
                begin, end, attitude_at, start_eci_n_m_s=None, slew=motions
            ).norms
            if len(from_empty) and from_empty.max() >= capacity:
                assert self._sequence is not None
                parent = self._request_of(self._sequence.parent)
                self.log.log_event(
                    utime=utime,
                    event_type="MOMENTUM",
                    description=(
                        f"Visit of {parent.obsid} rejected: its loading of "
                        f"{from_empty.max():.3f} N m s from empty wheels exceeds "
                        f"the {capacity} N m s capacity"
                    ),
                    obsid=parent.obsid,
                    acs_mode=self.acs.acsmode,
                )
                parent.done = True
                self._retry_fetch_without_current_ppt(utime, ra, dec)
                return False
            reason = (
                f"Stored momentum would reach the {capacity} N m s capacity during "
                f"{name}: thruster dump first"
            )
        self.log.log_event(
            utime=utime,
            event_type="MOMENTUM",
            description=reason,
            obsid=ppt.obsid,
            acs_mode=self.acs.acsmode,
        )
        self._sequence = None
        self.ppt = None
        self._ppt_unavailable = True
        # Activities are managed before the fetch at each step: due at the next.
        self._add_dump(utime + self.step_size)
        return False

    def _momentum_forecast_begin(self, utime: float) -> float:
        """Where a forecast from the wheels as they are starts: the tracker's
        last sample, a step ago, or now before the first."""
        previous = getattr(self, "_momentum_previous_utime", None)
        return min(utime, previous) if previous is not None else utime

    def _momentum_forecast_state(
        self, attitude: tuple[float, float, float]
    ) -> npt.NDArray[np.float64]:
        """The live momentum, including the configured load before its first sample."""
        tracker = self._stored_momentum_tracker
        assert tracker is not None
        current = tracker.momentum_eci_n_m_s
        if current is not None:
            return current
        initial = self.config.spacecraft_bus.attitude_control.stored_momentum.initial_momentum_body_n_m_s
        rotation = quaternion_to_rotation_matrix(attitude_to_quat(*attitude))
        return rotation.T @ np.asarray(initial, dtype=np.float64)

    def _cap_slew_momentum(
        self, utime: float, ra: float, dec: float, slew: Slew
    ) -> bool:
        """Where the momentum of slews counts against the capacity, fly the
        slew into the observation just selected at the first configured
        rate fraction at which what the wheels hold, the stored momentum
        less the body's own, stays within the capacity over the slew, from
        the wheels as they are; a fraction the entry carries already is
        the first tried. Returns False where no fraction fits and the
        observation does not begin now: the wheels are emptied first where
        the slowest fits from empty, and the observation is held out and
        marked done where it does not, since a slew's momentum does not
        vary with the orbit. For a visit, admission includes every remaining
        step's slew and hold at the trial fraction; execution retains that
        fraction for later steps and checks them again from the live state."""
        tracker = self._stored_momentum_tracker
        momentum_config = self.config.spacecraft_bus.attitude_control.stored_momentum
        capacity = momentum_config.total_capacity_n_m_s
        if (
            tracker is None
            or capacity is None
            or not momentum_config.slew_momentum_enabled
        ):
            return True
        ppt = self.ppt
        assert ppt is not None
        begin = self._momentum_forecast_begin(utime)

        def forecast(start: npt.ArrayLike | None) -> MomentumProfile:
            if self._sequence is not None:
                end, attitude_at, motions = self._visit_forecast(ppt, slew)
                motion: Slew | Sequence[Slew] = motions
            else:
                end = float(slew.slewend)
                attitude_at = self._observation_attitude(slew, [])
                motion = slew
            return self._forecast_momentum(
                begin, end, attitude_at, start_eci_n_m_s=start, slew=motion
            )

        fractions = momentum_config.slew_rate_fractions
        first = (
            fractions.index(slew.rate_fraction)
            if slew.rate_fraction in fractions
            else 0
        )
        for fraction in fractions[first:]:
            slew.rate_fraction = fraction
            slew.calc_slewtime()
            demands = forecast(
                self._momentum_forecast_state(
                    (slew.startra, slew.startdec, slew.startroll)
                )
            ).demands
            if len(demands) == 0 or demands.max() < capacity:
                if fraction != fractions[first]:
                    self.log.log_event(
                        utime=utime,
                        event_type="MOMENTUM",
                        description=(
                            f"Slew to {ppt.obsid} flown at {fraction:g} of the slew "
                            f"rate: the wheels hold {demands.max():.3f} N m s over it "
                            f"within the {capacity} N m s capacity, more than that "
                            "at full rate"
                        ),
                        obsid=ppt.obsid,
                        acs_mode=self.acs.acsmode,
                    )
                if self._sequence is not None:
                    self._sequence.rate_fraction = fraction
                return True
        name = (
            f"the visit of {self._sequence.parent.obsid}"
            if self._sequence is not None
            else f"observation {ppt.obsid}"
        )
        from_empty = forecast(None).demands
        if len(from_empty) and from_empty.max() >= capacity:
            self.log.log_event(
                utime=utime,
                event_type="MOMENTUM",
                description=(
                    f"{name[0].upper()}{name[1:]} held out: its slew's momentum of "
                    f"{from_empty.max():.3f} N m s at {fractions[-1]:g} of the slew "
                    f"rate exceeds the {capacity} N m s capacity from empty wheels"
                ),
                obsid=ppt.obsid,
                acs_mode=self.acs.acsmode,
            )
            (self._sequence.parent if self._sequence is not None else ppt).done = True
            self._retry_fetch_without_current_ppt(utime, ra, dec)
            return False
        if momentum_config.thruster_dump is None:
            self.log.log_event(
                utime=utime,
                event_type="MOMENTUM",
                description=(
                    f"Stored momentum leaves the slew to {name} no room within the "
                    f"{capacity} N m s capacity at {fractions[-1]:g} of the slew "
                    "rate; no thrusters to empty the wheels"
                ),
                obsid=ppt.obsid,
                acs_mode=self.acs.acsmode,
            )
            self._retry_fetch_without_current_ppt(utime, ra, dec)
            return False
        self.log.log_event(
            utime=utime,
            event_type="MOMENTUM",
            description=(
                f"Stored momentum leaves the slew to {name} no room within the "
                f"{capacity} N m s capacity at {fractions[-1]:g} of the slew rate: "
                "thruster dump first"
            ),
            obsid=ppt.obsid,
            acs_mode=self.acs.acsmode,
        )
        self._sequence = None
        self.ppt = None
        self._ppt_unavailable = True
        self._add_dump(utime + self.step_size)
        return False

    @staticmethod
    def _observation_attitude(
        slew: Slew, held: Sequence[tuple[float, tuple[float, float, float]]]
    ) -> Callable[[float], tuple[float, float, float]]:
        """The attitude through an observation reached by ``slew``: the
        slew's start attitude before it, its path along it, and the
        attitude it ends at after, until each of ``held`` begins, in order,
        when that attitude is held."""
        slew_end = float(slew.slewstart) + float(slew.slewtime)
        ends_at = (float(slew.endra), float(slew.enddec), float(slew.endroll))

        def attitude_at(at: float) -> tuple[float, float, float]:
            if at < float(slew.slewstart):
                return (
                    float(slew.startra),
                    float(slew.startdec),
                    float(slew.startroll),
                )
            if at < slew_end:
                sampled = slew.attitude(at)
                return (float(sampled[0]), float(sampled[1]), float(sampled[2]))
            attitude = ends_at
            for begins, holds in held:
                if at < begins:
                    break
                attitude = holds
            return attitude

        return attitude_at

    def _visit_forecast(
        self, ppt: Pointing, slew: Slew
    ) -> tuple[float, Callable[[float], tuple[float, float, float]], list[Slew]]:
        """Forecast the remaining visit with actual slew paths and body rates.

        All internal slews use the fraction being tried for admission. Their
        roll and tick-aligned starts are calculated as in step execution.
        """
        run = self._sequence
        assert run is not None
        sequence = run.sequence
        timing = self._timing_for(run.parent)
        motions = [slew]
        collects = max(
            float(ppt.collection_begin or 0.0),
            float(slew.slewend) + sequence.step_timing(timing, run.index).setup_seconds,
        )
        end = collects + sequence.steps[run.index].duration_seconds
        end += sequence.step_timing(timing, run.index).post_collection_seconds
        optimum = self._power_optimal_roll(ppt, float(slew.slewstart))
        for index in range(run.index + 1, len(sequence.steps)):
            execution_time = (
                self.ustart
                + ceil((end - self.ustart) / self.step_size) * self.step_size
            )
            target = run.parent.step_pointing(index)
            previous = motions[-1]
            if sequence.pointing_of(
                index, run.parent.ra, run.parent.dec
            ) != sequence.pointing_of(index - 1, run.parent.ra, run.parent.dec):
                optimum = self._power_optimal_roll(target, execution_time)
            motion = self._new_ppt_slew(target, execution_time)
            motion.slewstart = execution_time
            motion.startra, motion.startdec, motion.startroll = (
                previous.endra,
                previous.enddec,
                previous.endroll,
            )
            motion.endra, motion.enddec, motion.endroll = self._target_body_attitude(
                target, self._ppt_optimum_roll(target, execution_time, optimum)
            )
            motion.rate_fraction = slew.rate_fraction
            motion.calc_slewtime()
            motions.append(motion)
            end = float(motion.slewend) + sequence.steps[index].duration_seconds
            end += sequence.step_timing(timing, index).total_seconds

        def attitude_at(at: float) -> tuple[float, float, float]:
            for motion in reversed(motions):
                if at >= motion.slewstart:
                    if at < motion.slewend:
                        ra, dec, roll = motion.attitude(at)
                        return float(ra), float(dec), float(roll)
                    return motion.endra, motion.enddec, motion.endroll
            return slew.startra, slew.startdec, slew.startroll

        return end, attitude_at, motions

    def _dump_begin(self, utime: float) -> float:
        """When a dump called for at ``utime`` begins: now, unless the
        observation under way is collecting or in its cleanup. Collection
        already executed cannot be relabelled as cleanup, so the dump then
        begins at the first step by which the observation's cleanup and
        handoff budget is paid, and the observation's collection stops a
        budget before it. The planning level leaves the capacity the margin
        for the wait."""
        ppt = self.ppt
        if (
            ppt is None
            or ppt is self.charging_ppt
            or ppt.collection_begin is None
            or ppt.collection_end is None
            or utime >= ppt.end
        ):
            return utime
        post = self._ppt_timing(ppt).post_collection_seconds
        if post <= 0.0:
            return utime
        stop = max(utime, ppt.collection_begin)
        cleanup_end = min(ppt.end, stop + post)
        begin = utime + ceil((cleanup_end - utime) / self.step_size) * self.step_size
        self._reserve_cleanup(
            begin - post,
            decision_time=utime,
            event_type="MOMENTUM",
            before="thruster dump",
            waiting="the dump",
        )
        return begin

    def _slew_under_way(self, utime: float) -> bool:
        """Whether the ACS is flying a slew at ``utime``."""
        slew = self.acs.last_slew
        return slew is not None and slew.is_slewing(utime)

    def _begin_activity(
        self,
        activity: ScheduledActivity,
        utime: float,
        attitude: tuple[float, float, float],
        *,
        continuation: bool = False,
    ) -> None:
        self._activity_continuation = continuation
        self._charge_waiting_activity = None
        # Delayed by a slew, an observation or the activity that was under
        # way at its start, the activity keeps its length from when it begins.
        delayed = (
            self._activity_waiting is activity or activity.begin < self._activity_end
        )
        assumed_start = activity.hold_start_for_run(self.ustart)
        resumed = utime == self.ustart and assumed_start < self.ustart
        if resumed:
            hold_start = assumed_start
        elif delayed or activity.begin < self.ustart:
            hold_start = utime
        else:
            hold_start = activity.begin
        if (
            activity.safe_hold
            and activity.attitude.kind == "inherited"
            and not self.acs.in_safe_mode
        ):
            ctx = self._activity_model()
            end = min(hold_start + activity.duration_seconds, self.uend)
            if (
                self.acs.handoff_ready_time(utime) > utime
                or ctx.first_hold_violation(
                    attitude, max(utime, hold_start), end, ACSMode.SAFE
                )
                is not None
            ):
                raise ActivitySchedulingError(
                    activity,
                    "its inherited attitude cannot be held safely for the full hold",
                )
        if self.ppt is not None:
            if self.ppt == self.charging_ppt:
                self._terminate_charging_ppt(utime)
            else:
                self._terminate_ppt(
                    utime,
                    reason=f"Scheduled activity {activity.name} begins, ending observation",
                    interrupted=True,
                )
        self.acs.end_science_observation(utime)
        self._activities_left = [a for a in self._activities_left if a is not activity]
        self._active_activity = activity
        assert activity.obsid is not None
        self._activity_started = utime
        self._activity_attitude = attitude
        self._activity_waiting = None
        self._activity_hold_begin = hold_start
        self._activity_slew = None
        self._activity_safe_mode = utime if self.acs.in_safe_mode else None
        self._activity_left_pose = False
        explicit = activity.attitude.kind != "inherited"
        if explicit and self.acs.in_safe_mode:
            # Safe mode keeps the attitude it has: the ACS refuses any turn
            # but its own. The activity is held there, as one that holds the
            # attitude it finds, and is not recorded as flown at an attitude
            # the spacecraft never took.
            self._activity_left_pose = True
            self.log.log_event(
                utime=utime,
                event_type="ACTIVITY",
                description=(
                    f"Scheduled activity {activity.name} begins in safe mode: "
                    "its requested attitude is not flown, and it holds the "
                    "attitude safe mode has"
                ),
                obsid=activity.obsid,
                acs_mode=self.acs.acsmode,
            )
        elif explicit:
            ctx = self._activity_model()
            ingress = self._activity_ingress(
                activity, utime, hold_start=hold_start, resumed=resumed
            )
            if ingress is None:
                raise ActivitySchedulingError(
                    activity,
                    "no safe ingress reaches the requested attitude in its start window for the full hold",
                )
            fixed = (
                float(ingress.endra),
                float(ingress.enddec),
                float(ingress.endroll),
            )
            if not resumed:
                self._activity_hold_begin = max(
                    hold_start, ctx.ceil_step(float(ingress.slewend))
                )
            self._activity_attitude = fixed
            self._activity_slew = ingress
            if ingress.slewtime > 0:
                self.acs.enqueue_command(
                    ACSCommand(
                        command_type=ACSCommandType.SLEW_TO_TARGET,
                        execution_time=float(ingress.slewstart),
                        slew=ingress,
                    )
                )
        self._activity_end = self._activity_hold_begin + activity.duration_seconds
        if utime >= self._activity_hold_begin:
            if activity.safe_hold:
                self.acs.begin_safe_hold()
            elif activity.desaturation:
                self.acs.begin_desaturation()
            else:
                self.acs.begin_activity_hold()
        if not resumed and not continuation:
            self._add_activity_data(float(activity.data_gb), activity)
        description = f"Scheduled activity {activity.name} {'resumes' if resumed or continuation else 'begins'}"
        if delayed and not resumed:
            description += f", {utime - activity.begin:.0f}s after its start"
        self.log.log_event(
            utime=utime,
            event_type="ACTIVITY",
            description=description,
            obsid=activity.obsid,
            acs_mode=self.acs.acsmode,
        )

    def _end_activity(
        self, utime: float, interruption: ActivityInterruption | None = None
    ) -> None:
        activity = self._active_activity
        assert activity is not None
        if self.acs.in_safe_mode or self.fault_management.safe_mode_requested:
            # Also where safe mode began, or was asked for, after the step's
            # activities were managed, as on the run's last step.
            self._activity_meets_safe_mode(
                utime, (float(self.acs.ra), float(self.acs.dec), float(self.acs.roll))
            )
        entry = activity.plan_entry(
            self.config, self._activity_attitude, begin=self._activity_started
        )
        entry.end = min(utime, self._activity_end)
        interrupted = activity.desaturation and self._activity_safe_mode is not None
        if interrupted:
            # The thrusters do not fire in safe mode: the dump stops where
            # safe mode began, and unloads nothing.
            assert self._activity_safe_mode is not None
            entry.end = min(
                entry.end, max(self._activity_safe_mode, self._activity_started)
            )
        entry.activity_resumed = self._activity_continuation
        if self._activity_continuation:
            entry.activity_requires_stationary = True
        entry.activity_interruption = interruption
        entry.activity_hold_begin = self._activity_hold_begin
        entry.activity_hold_end = self._activity_end
        if self._activity_slew is not None:
            self._apply_slew_metadata(entry, self._activity_slew)
            entry.begin = self._activity_started
            entry.slewtime = int(
                ceil(float(self._activity_slew.slewend) - self._activity_started)
            )
            entry.activity_requires_stationary = True
        if (
            self._activity_hold_begin < self._activity_started
            or self._activity_continuation
        ):
            entry.fixed_data_gb = 0.0
        # Record executed time in begin order once the activity has stopped.
        if float(entry.end) > float(entry.begin):
            entries = self.plan.entries
            index = len(entries)
            while index > 0 and float(entries[index - 1].begin) > float(entry.begin):
                index -= 1
            entries.insert(index, entry)
        self.log.log_event(
            utime=utime,
            event_type="ACTIVITY",
            description=(
                f"Scheduled activity {activity.name} "
                f"{'ends' if entry.activity_finishes else 'stops before completion'}"
            ),
            obsid=activity.obsid,
            acs_mode=self.acs.acsmode,
        )
        self._active_activity = None
        if activity.safe_hold:
            self.acs.end_safe_hold()
        self.acs.end_activity_hold()
        if activity.desaturation:
            self.acs.end_desaturation()
            if entry.activity_finishes and not interrupted:
                self._unload_stored_momentum(utime, activity.obsid)
                # The wheels are empty: nothing called for before the dump stands.
                self._dump_pending = False

    def _ppt_deadline(self, target: Pointing | None = None) -> float | None:
        """The latest time the observation may begin collecting: its visit
        window's deadline for a visit, else the target's deadline, and no
        later than its group's."""
        ppt = self.ppt if target is None else target
        if ppt is None:
            return None
        deadline = self._own_deadline(ppt)
        group = self.merit_model.group(ppt)
        if group is not None and group.window_deadline is not None:
            deadline = (
                group.window_deadline
                if deadline is None
                else min(deadline, group.window_deadline)
            )
        return deadline

    def _own_deadline(self, ppt: Pointing) -> float | None:
        """:meth:`_ppt_deadline` without the target's group."""
        if (
            self._sequence is not None
            and self._sequence.index == 0
            and ppt.obsid == self._sequence.parent.obsid
        ):
            # The first step must still meet the visit's latest collection start.
            return self._sequence.parent.current_deadline
        current = getattr(ppt, "current_deadline", None)
        if isinstance(current, (int, float)):
            return float(current)
        deadline = getattr(ppt, "deadline", None)
        return float(deadline) if isinstance(deadline, (int, float)) else None

    def _next_activity_begin(
        self, after: float, *, protected_visit: bool = False
    ) -> float | None:
        """When the next scheduled activity begins after ``after``: its
        latest start where it may slide, since an observation may run until
        then."""
        return next(
            (
                a.latest_start
                for a in self._activities_left
                if a.latest_start > after
                and not (
                    protected_visit
                    and a.desaturation
                    and a.attitude.fixed_pointing is not None
                    and not a.fixed
                    and not a.slides
                )
            ),
            None,
        )

    def _activity_pending(self, utime: float) -> ScheduledActivity | None:
        """An activity due now that has not begun: one that slides is
        waiting for the observation under way, and nothing starts before it."""
        return next(
            (a for a in self._activities_left if a.begin <= utime < a.latest_start),
            None,
        )

    # ── Sequence visits ───────────────────────────────────────────────────

    def _ppt_timing(self, ppt: PlanEntry) -> ObservationTiming:
        """The budgets the observation pays: a step's own within a visit."""
        timing = getattr(ppt, "step_timing", None)
        if isinstance(timing, ObservationTiming):
            return timing
        return self._timing_for(ppt)

    def _sequence_fits_window(self, slew: Slew) -> bool:
        """Check the whole protected visit with grid-timed, physical step slews."""
        run = self._sequence
        ppt = self.ppt
        if run is None or ppt is None:
            return True
        context = SchedulingContext(
            self.config, self.begin, self.end, step_size=self.step_size
        )
        parent = run.parent
        sequence = run.sequence
        if (
            ppt.collection_begin is None
            or ppt.collection_end is None
            or ppt.collection_end - ppt.collection_begin
            < sequence.steps[0].duration_seconds - TIME_TOLERANCE_S
        ):
            return False
        cursor = (
            float(ppt.collection_begin)
            + sequence.steps[0].duration_seconds
            + self._ppt_timing(ppt).post_collection_seconds
        )
        previous = (slew.endra, slew.enddec, slew.endroll)
        optimum = self._power_optimal_roll(ppt, float(slew.slewstart))
        limit = self.config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg
        for index, step in enumerate(sequence.steps[1:], start=1):
            start = context.ceil_step(cursor)
            if start >= context.uend:
                return False
            pointing = parent.step_pointing(index)
            if sequence.pointing_of(
                index, parent.ra, parent.dec
            ) != sequence.pointing_of(index - 1, parent.ra, parent.dec):
                optimum = self._power_optimal_roll(pointing, start)
            roll = pointing.requested_roll(optimum, limit)
            if roll is None:
                return False
            pose = pointing.target_body_attitude(float(roll), at=start)
            following = context.slew(previous, pose, start, obsid=int(parent.obsid))
            cursor = (
                float(following.slewend)
                + self._ppt_timing(pointing).total_seconds
                + step.duration_seconds
            )
            if cursor > context.uend:
                return False
            previous = pose
        visit_end = context.ceil_step(cursor)
        activity_begin = self._next_activity_begin(
            float(slew.slewstart), protected_visit=True
        )
        if activity_begin is not None and visit_end > activity_begin:
            return False
        return (
            parent.forbids_eclipse() is not True
            or parent.eclipse_violation(float(slew.slewend), visit_end) is None
        )

    def _begin_sequence(self, parent: Pointing, utime: float) -> Pointing:
        """Start a visit of ``parent``: its first step is the observation,
        admitted as any other; the visit's beginning is logged once it is."""
        self._sequence = _SequenceRun(parent=parent, index=0, begun=utime)
        return parent.step_pointing(0)

    def _advance_sequence(self, utime: float) -> None:
        """The current step's time is up: go on to the next, or finish the visit."""
        run = self._sequence
        assert run is not None and self.ppt is not None
        step = run.sequence.steps[run.index]
        complete = self.ppt.collected_seconds >= step.duration_seconds - self.step_size
        run.advancing = True
        try:
            self._terminate_ppt(
                utime,
                reason=(
                    f"Step {step.name} complete"
                    if complete
                    else f"Step {step.name} cut short, ending visit"
                ),
            )
        finally:
            run.advancing = False
        last = run.index + 1 == len(run.sequence.steps)
        if not complete or (run.ending and not last):
            self._cut_sequence(utime)
            return
        if run.index + 1 < len(run.sequence.steps):
            run.index += 1
            self._start_sequence_step(utime)
            return
        parent = run.parent
        self._sequence = None
        if (
            parent.exptime is not None
            and parent.exptime < run.sequence.science_seconds - 1e-6
        ):
            # Not enough exposure left for another whole visit.
            parent.done = True
        self.log.log_event(
            utime=utime,
            event_type="OBSERVATION",
            description=f"Sequence visit of {parent.name} complete",
            obsid=parent.obsid,
            acs_mode=self.acs.acsmode,
        )

    def _cut_sequence(self, utime: float) -> None:
        """End the visit under way short: the target is revisited for the rest."""
        run = self._sequence
        if run is None:
            return
        self._sequence = None
        run.parent.record_interruption(utime)
        self.log.log_event(
            utime=utime,
            event_type="OBSERVATION",
            description=f"Sequence visit of {run.parent.name} cut short",
            obsid=run.parent.obsid,
            acs_mode=self.acs.acsmode,
        )

    def _start_sequence_step(self, utime: float) -> None:
        """Observe the visit's next step straight after the last: slew to it
        where it points elsewhere, with no setup unless the step asks, and
        cleanup only after the last step. A step that cannot be observed
        (not visible, constrained, or over a pass) cuts the visit."""
        run = self._sequence
        assert run is not None
        step = run.sequence.steps[run.index]
        ppt = run.parent.step_pointing(run.index)
        timing = self._ppt_timing(ppt)
        slew = self._new_ppt_slew(ppt, utime)
        execution_time = self._ppt_slew_execution_time(utime)
        execution_time = (
            utime + ceil((execution_time - utime) / self.step_size) * self.step_size
        )
        # A step at the pointing of the step before keeps the power-optimal
        # roll found there, as the planners do: its own roll offset is then a
        # roll-only slew, and the same offset leaves the attitude where it
        # is. A step elsewhere finds the optimum afresh.
        parent = run.parent
        same_pointing = run.index > 0 and run.sequence.pointing_of(
            run.index, parent.ra, parent.dec
        ) == run.sequence.pointing_of(run.index - 1, parent.ra, parent.dec)
        if run.optimum is None or not same_pointing:
            run.optimum = self._power_optimal_roll(ppt, execution_time)
        self._complete_ppt_slew(slew, ppt, utime, execution_time, optimum=run.optimum)
        # The checks below read the observation under way.
        self.ppt = ppt
        slew.rate_fraction = run.rate_fraction
        slew.calc_slewtime()
        if not self._cap_slew_momentum(utime, self.acs.ra, self.acs.dec, slew):
            return
        slew_end = execution_time + slew.slewtime
        end = slew_end + timing.total_seconds + step.duration_seconds
        reason: str | None = None
        if end > self.uend:
            reason = "the run ends first"
        elif not self._roll_allowed(ppt, execution_time):
            reason = "its roll is beyond the ACS limit from the power-optimal roll now"
        elif not ppt.visible(slew_end, end):
            reason = "the step's pointing is not visible throughout"
        elif self._slew_attitude_constraint_violation(slew, ACSMode.SLEWING):
            reason = "the slew path is constrained"
        elif self._check_locked_roll_window(
            slew_end, end, (slew.endra, slew.enddec, slew.endroll)
        ):
            reason = "the step's attitude is constrained"
        elif self._pass_within(execution_time, slew_end, end):
            reason = "a ground pass falls in the step"
        if reason is not None:
            self.ppt = None
            self.log.log_event(
                utime=utime,
                event_type="OBSERVATION",
                description=f"Step {step.name} of {run.parent.name} not observed: {reason}",
                obsid=run.parent.obsid,
                acs_mode=self.acs.acsmode,
            )
            self._cut_sequence(utime)
            return
        self._apply_slew_metadata(ppt, slew, update_end=True)
        ppt.end = end
        ppt.set_collection_window(timing)
        self.acs.slew_dists.append(slew.slewdist)
        self.log.log_event(
            utime=utime,
            event_type="QUEUE",
            description=f"Next step: {ppt}",
            obsid=ppt.obsid,
            acs_mode=self.acs.acsmode,
        )
        self.acs.enqueue_command(
            ACSCommand(
                command_type=ACSCommandType.SLEW_TO_TARGET,
                execution_time=slew.slewstart,
                slew=slew,
            )
        )
        self._ppt_unavailable = False

    def _pass_within(self, execution_time: float, slew_end: float, end: float) -> bool:
        """Whether a ground pass is under way at the slew's start or end, or
        begins before ``end``."""
        passes = self.acs.passrequests
        if passes.current_pass(execution_time) is not None:
            return True
        if passes.current_pass(slew_end) is not None:
            return True
        upcoming = passes.next_pass(slew_end)
        return upcoming is not None and float(upcoming.begin) < end

    def _handle_data_management(self, utime: float, mode: ACSMode) -> None:
        """Handle data generation during observations and downlink during passes."""
        collection_start, collection_stop = self._collection_interval_for_step(
            utime, mode
        )
        collection_seconds = collection_stop - collection_start
        if collection_seconds > 0 and self.ppt is not None:
            # Credit the visit at the end of what was collected, not the tick
            # start, so cadence scoring sees how recently the target was observed.
            visit = self.ppt.visit
            self.ppt.record_collection(
                collection_stop, collection_seconds, visit=visit, step=self.step_size
            )
            if self._sequence is not None and self.ppt.step is not None:
                parent = self._sequence.parent
                if self.ppt.calibration:
                    parent.record_calibration(collection_stop, collection_seconds)
                else:
                    parent.record_collection(
                        collection_stop,
                        collection_seconds,
                        visit=visit,
                        step=self.step_size,
                    )
        # Use the mixin method to process data generation and downlink
        data_generated, data_downlinked = self._process_data_management(
            utime, mode, self.step_size, collection_seconds=collection_seconds
        )

        # Record data telemetry (cumulative values)
        prev_generated = self.data_generated_gb[-1] if self.data_generated_gb else 0.0
        prev_downlinked = (
            self.data_downlinked_gb[-1] if self.data_downlinked_gb else 0.0
        )

        self.recorder_volume_gb.append(self.recorder.current_volume_gb)
        self.recorder_fill_fraction.append(self.recorder.get_fill_fraction())
        self.recorder_alert.append(self.recorder.get_alert_level())
        self.data_generated_gb.append(prev_generated + data_generated)
        self.data_downlinked_gb.append(prev_downlinked + data_downlinked)

        # Create payload data record if data was generated
        if data_generated > 0:
            pd = PayloadData(
                timestamp=datetime.fromtimestamp(utime, tz=timezone.utc),
                data_size_gb=data_generated,
            )
            self.telemetry.data.append(pd)

    def _reserve_pending_charge_cleanup(self, utime: float) -> None:
        """Reserve teardown before a recharge requested by this step's power update.

        Power has already been integrated through the next tick, but collection
        has not. This lets us stop collection before charging without delaying
        the charge command or retroactively subtracting generated data.
        """
        if self.ppt is None or self.ppt.collection_end is None:
            return
        timing = self._ppt_timing(self.ppt)
        deadline = self._next_charge_science_deadline(utime + self.step_size)
        if deadline is None:
            return
        if (
            self._observation_cleanup_under_way(utime)
            or self._below_battery_floor()
            or self._visit_abandoned(self.ppt)
        ):
            # Waited for, or cut short at the next step: see _initiate_charging.
            return
        teardown = self._visit_teardown(self.ppt, utime)
        post = (teardown or timing).post_collection_seconds
        collecting = (
            self.ppt.collection_begin is not None and utime > self.ppt.collection_begin
        )
        if teardown is not None or (collecting and deadline - post < utime):
            # Not before the teardown can be paid, and only if it can begin then.
            steps = ceil(max(0.0, post - (deadline - utime)) / self.step_size)
            begin = deadline + steps * self.step_size
            if begin < self.ppt.end or teardown is not None:
                self._defer_charging(utime, begin)
            return
        if deadline >= self.ppt.end or (
            collecting and not self._charging_possible(deadline)
        ):
            return
        if deadline - post < utime:
            # Nothing is collected yet: charging cuts the observation.
            return
        previous_collection_begin = self.ppt.collection_begin
        previous_collection_end = self.ppt.collection_end
        self.ppt.end = deadline
        self.ppt.set_collection_window(timing)
        assert self.ppt.collection_end is not None
        self.ppt.collection_end = min(self.ppt.collection_end, previous_collection_end)
        if previous_collection_begin is not None:
            assert self.ppt.collection_begin is not None
            self.ppt.collection_begin = min(
                self.ppt.collection_end,
                max(self.ppt.collection_begin, previous_collection_begin),
            )
        if self.plan and self.plan[-1].begin == self.ppt.begin:
            self.plan[-1].end = deadline
            self.plan[-1].collection_begin = self.ppt.collection_begin
            self.plan[-1].collection_end = self.ppt.collection_end

    def _handle_fault_management(
        self, utime: float, hk: Housekeeping | None = None
    ) -> None:
        """Handle fault management checks and safe mode requests."""
        # Get the most recent housekeeping record
        if hk is None:
            if not self.telemetry.housekeeping:
                return
            hk = self.telemetry.housekeeping[-1]

        self.fault_management.check(
            housekeeping=hk,
            acs=self.acs,
        )
        # Check if safe mode has been requested by fault management
        if self.fault_management.safe_mode_requested and not self.acs.in_safe_mode:
            reason = None
            trigger_event = next(
                (
                    e
                    for e in reversed(self.fault_management.events)
                    if e.event_type == "safe_mode_trigger"
                ),
                None,
            )
            if trigger_event is not None:
                reason = trigger_event.cause
            command = ACSCommand(
                command_type=ACSCommandType.ENTER_SAFE_MODE,
                execution_time=utime,
                reason=reason,
            )
            self.acs.enqueue_command(command)

    def _science_collection_time(
        self, entry: PlanEntry, end_time: float | None = None
    ) -> float | None:
        """Calculate the effective science collection time for a given plan
        entry."""
        if entry.obstype != ObsType.AT:
            return None
        end = end_time if end_time is not None else float(entry.end)
        if entry.collection_begin is not None:
            return entry.collection_seconds_between(entry.begin, end) - max(
                0.0, float(entry.insaa)
            )
        return (
            end
            - entry.begin
            - max(0.0, float(entry.slewtime))
            - max(0.0, float(entry.insaa))
        )

    def _entry_obstype(self, entry: PlanEntry) -> ObsType | None:
        """Return the entry's obstype as an ObsType, or None if it cannot be coerced."""
        return entry_obstype(entry)

    def _plan_validator(self) -> PlanExecutionValidator:
        """Build a validator over this run's plan and executed telemetry."""
        return PlanExecutionValidator(
            config=self.config,
            plan=self.plan,
            utime=self.utime,
            ra=self.ra,
            dec=self.dec,
            roll=self.roll,
            obsid=self.obsid,
            mode=self.mode,
            end_time=self.uend or self.ustart,
            housekeeping=self.telemetry.housekeeping,
            step_size=self.step_size,
            passes=self.acs.passrequests.passes,
            attitude_violation_at=self._attitude_violation_at,
            rate_mismatches=[
                PlanExecutionMismatch(
                    utime=violation.utime,
                    message=str(violation),
                    obsid=violation.obsid,
                )
                for violation in self._attitude_rate_violations()
            ],
            dropped_science_windows=self._dropped_science_windows,
        )

    def _attitude_violation_at(
        self, index: int, mode: ACSMode
    ) -> tuple[str, str] | None:
        """Return the attitude constraint violated by telemetry sample ``index``.

        Uses the per-step result recorded during the run when it covers every
        sample, and re-evaluates the constraint otherwise.
        """
        if len(self._attitude_constraint_violations) == len(self.utime):
            return self._attitude_constraint_violations[index]
        return self._attitude_constraint_name_for_sample(index, mode)

    def _attitude_constraint_name_for_attitude(
        self,
        ra: float,
        dec: float,
        roll: float,
        utime: float,
        mode: ACSMode,
        *,
        target: PlanEntry | None = None,
    ) -> tuple[str, str] | None:
        """Return the violated constraint name and scope label for one attitude."""
        scopes = self.config.attitude_constraint_scopes_for_mode(mode)
        science_target = target if target is not None else self.ppt
        if (
            mode == ACSMode.SCIENCE
            and science_target is not None
            and science_target.forbids_eclipse() is True
            and self.constraint.in_eclipse(0, 0, utime)
        ):
            return "science_eclipse", "observing policy"
        # A target on a mounted instrument, or one observed under constraints
        # of its own, is checked through the target.
        own_check = (
            mode == ACSMode.SCIENCE
            and science_target is not None
            and (
                science_target.uses_mounted_attitude() is True
                or science_target.has_own_constraints() is True
            )
        )
        if own_check:
            assert science_target is not None
            names = science_target.attitude_constraint_names(
                scopes,
                (ra, dec, roll),
                utime,
                mode,
            )
            name = names[0] if names else None
        else:
            name = attitude_constraint_name_for_scopes(
                self.constraint,
                scopes,
                ra,
                dec,
                utime,
                target_roll=roll,
                acs_mode=mode,
            )
        if name is not None:
            return name, attitude_constraint_scope_label(scopes)
        return None

    def _attitude_constraint_name_for_sample(
        self, index: int, mode: ACSMode
    ) -> tuple[str, str] | None:
        """Return the violated constraint name and scope label for one sample."""
        return self._attitude_constraint_name_for_attitude(
            float(self.ra[index]),
            float(self.dec[index]),
            float(self.roll[index]),
            self.utime[index],
            mode,
        )

    def validate_attitude_constraints(self) -> list[PlanExecutionMismatch]:
        """Check post-simulation attitude constraint compliance.

        Reports telemetry samples where the commanded attitude violated a constraint
        the planner was expected to enforce. The check is gated by each mode's
        configured attitude constraint scopes. An empty scope list disables
        validation for that mode.
        """
        return self._plan_validator().attitude_constraint_mismatches()

    def _validate_execution_is_planned(self) -> list[PlanExecutionMismatch]:
        """Check that every executed science/pass telemetry sample is covered by an exported plan entry."""
        return self._plan_validator().unplanned_execution_mismatches()

    def validate_plan_matches_execution(self) -> list[PlanExecutionMismatch]:
        """Return plan/ACS mismatches over exported science and contact intervals."""
        return self._plan_validator().validate()

    def _assert_plan_matches_execution(self) -> None:
        """Raise if the exported plan doesn't match executed telemetry, logging the first mismatch."""
        mismatches = self.validate_plan_matches_execution()
        if not mismatches:
            return

        examples = "; ".join(str(mismatch) for mismatch in mismatches[:5])
        message = (
            f"Plan execution validation failed with {len(mismatches)} mismatch(es): "
            f"{examples}"
        )
        first = mismatches[0]
        self.log.log_event(
            utime=first.utime,
            event_type="ERROR",
            description=message,
            obsid=first.obsid,
            acs_mode=self.acs.acsmode,
        )
        raise PlanExecutionMismatchError(message)

    def _close_last_plan_entry(
        self, end_time: float, *, pay_cleanup: bool = True
    ) -> None:
        """Close the last plan entry and keep any science that was collected.

        Without ``pay_cleanup`` the observation ends at ``end_time`` with its
        cleanup and handoff unpaid, or paid in part.
        """
        if len(self.plan) == 0:
            return
        entry = self.plan[-1]
        entry_begin = float(entry.begin)
        entry_end = float(entry.end)
        # An entry's end is finalized the moment its activity actually stops.
        # Later close calls — the end-of-simulation sweep, an emergency-charge
        # teardown, etc. — must never push that end *later* over the idle/slew
        # gap that followed, or the plan would claim science/activity that never
        # executed.  Closing a still-open entry (placeholder end ~ begin + a day)
        # or trimming a finalized one earlier (e.g. to free room for a ground
        # station pass) is still allowed.
        is_open = entry_end >= entry_begin + DAY_SECONDS
        timed = entry.collection_end is not None
        if not is_open and end_time >= entry_end:
            if not timed:
                return
            end_time = entry_end
        if timed:
            assert entry.collection_begin is not None
            assert entry.collection_end is not None
            cutoff = max(
                entry.collection_begin,
                end_time
                - (
                    self._ppt_timing(entry).post_collection_seconds
                    if pay_cleanup
                    else 0.0
                ),
            )
            # Future collection can be cancelled, but already executed collection
            # cannot be relabelled as cleanup to make an interruption fit.
            if min(end_time, entry.collection_end) > cutoff:
                raise ValueError(
                    f"Observation {entry.obsid} interrupted before reserved cleanup/"
                    "handoff finished; refusing to export an executable task with "
                    "unaccounted collection time"
                )
            entry.collection_begin = min(entry.collection_begin, end_time)
            entry.collection_end = max(
                entry.collection_begin, min(entry.collection_end, cutoff, end_time)
            )
        entry.end = end_time
        collection_time = self._science_collection_time(entry)
        if collection_time is None:
            return
        minimum = max(0.0, snapshot_min_seconds(entry))
        if collection_time >= minimum:
            return
        collected = max(0.0, collection_time)
        action = "Keeping" if collected > 0 else "Dropping"
        self.log.log_event(
            utime=end_time,
            event_type="QUEUE",
            description=(
                f"{action} under-collected science entry {entry.obsid} - "
                f"collected {collected:.0f}s of required {minimum:.0f}s"
            ),
            obsid=entry.obsid,
            acs_mode=self.acs.acsmode,
        )
        if collected == 0.0:
            self._dropped_science_windows.append(
                (float(entry.begin), float(entry.end), int(entry.obsid))
            )
            self.plan.pop()

    def _create_housekeeping_record(
        self, utime: float, ra: float, dec: float, roll: float, mode: ACSMode
    ) -> Housekeeping:
        """Create a housekeeping telemetry record from current timestep state."""
        panel_illumination = self.panel[-1] if self.panel else None
        total_power = self.power[-1] if self.power else None
        bus_power = self.power_bus[-1] if self.power_bus else None
        payload_power = self.power_payload[-1] if self.power_payload else None

        mounted_science = (
            mode == ACSMode.SCIENCE
            and self.ppt is not None
            and self.ppt.uses_mounted_attitude() is True
        )
        if mounted_science or (
            mode == ACSMode.SCIENCE
            and self.ppt is not None
            and self.ppt.has_own_constraints() is True
        ):
            assert self.ppt is not None
            all_names = self.ppt.attitude_constraint_names(
                list(AttitudeConstraintScope),
                (ra, dec, roll),
                utime,
                mode,
            )
            in_constraint_name = all_names[0] if all_names else None
        else:
            violated = self.constraint.in_constraint(
                ra, dec, utime, target_roll=roll, acs_mode=mode
            )
            in_constraint_name = (
                self._get_constraint_name(ra, dec, utime, roll=roll, mode=mode)
                if violated
                else None
            )

        # Pre-compute scope-scoped attitude constraint violations for
        # post-simulation validation.
        scopes = self.config.attitude_constraint_scopes_for_mode(mode)
        scope_violation = self._attitude_constraint_name_for_attitude(
            ra, dec, roll, utime, mode
        )
        scope_constraint_name = (
            scope_violation[0] if scope_violation is not None else None
        )
        scope_label = attitude_constraint_scope_label(scopes)
        _constraint_violation = (
            (scope_constraint_name, scope_label)
            if scope_constraint_name is not None
            else None
        )
        self._attitude_constraint_violations.append(_constraint_violation)

        ei = self.ephem.index(dtutcfromtimestamp(utime))
        _sun_bv = scbodyvector(
            np.radians(ra),
            np.radians(dec),
            np.radians(roll),
            radec2vec(
                np.radians(float(self.ephem.sun_ra_deg[ei])),
                np.radians(float(self.ephem.sun_dec_deg[ei])),
            ),
        )
        sun_body_vector: list[float] = [
            float(_sun_bv[0]),
            float(_sun_bv[1]),
            float(_sun_bv[2]),
        ]
        _pos = np.asarray(position_vectors(self.ephem, "gcrs")[ei], dtype=np.float64)
        earth_body_vector: list[float] = [
            float(value)
            for value in scbodyvector(
                np.radians(ra),
                np.radians(dec),
                np.radians(roll),
                -_pos / np.linalg.norm(_pos),
            )
        ]

        if mounted_science:
            assert self.ppt is not None
            telescope = self.ppt.science_telescope()
            assert telescope is not None
            instrument_roll = (
                self.acs.last_slew.instrument_roll
                if self.acs.last_slew is not None
                and self.acs.last_slew.instrument_roll is not None
                else self.ppt.roll
            )
            nominal_roll = optimum_instrument_roll(
                self.ppt.ra,
                self.ppt.dec,
                utime,
                self.ephem,
                telescope,
                self.config.solar_panel,
                observing_constraint_of(self.ppt, self.constraint),
                drive_state=self.acs.solar_array_drive_state,
            )
            roll_offset_deg = (instrument_roll - nominal_roll + 180.0) % 360.0 - 180.0
        else:
            nominal_roll = optimum_body_roll(
                ra,
                dec,
                utime,
                self.ephem,
                self.config.solar_panel,
                drive_state=self.acs.solar_array_drive_state,
            )
            roll_offset_deg = (roll - nominal_roll + 180.0) % 360.0 - 180.0

        _q = attitude_to_quat(ra, dec, roll)
        momentum_sample = self._update_stored_momentum(utime, _pos, _q, index=ei)
        drive_angles = self._solar_array_drive_telemetry()
        return Housekeeping(
            timestamp=datetime.fromtimestamp(utime, tz=timezone.utc),
            ra=ra,
            dec=dec,
            roll=roll,
            roll_offset_deg=roll_offset_deg,
            acs_mode=mode,
            collection_seconds=self._collection_seconds_for_step(utime, mode),
            calibration=self.ppt is not None and self.ppt.calibration is True,
            panel_illumination=panel_illumination,
            solar_array_drive_angles=drive_angles,
            instrument_modes=self._instrument_modes_telemetry(mode, utime),
            power_usage=total_power,
            power_bus=bus_power,
            power_payload=payload_power,
            battery_level=self.battery.battery_level,
            charge_state=int(self.battery.charge_state),
            battery_alert=self.battery.battery_alert,
            obsid=self.obsid[-1] if self.obsid else None,
            recorders=self._recorder_telemetry(),
            recorder_volume_gb=self.recorder.current_volume_gb,
            recorder_fill_fraction=self.recorder.get_fill_fraction(),
            recorder_alert=self.recorder.get_alert_level(),
            sun_angle_deg=self._compute_sun_angle(utime, ra, dec, ephem_index=ei),
            earth_angle_deg=self._compute_earth_angle(utime, ra, dec, ephem_index=ei),
            moon_angle_deg=self._compute_moon_angle(utime, ra, dec, ephem_index=ei),
            for_solid_angle_sr=(
                self.constraint.instantaneous_field_of_regard(utime=utime)
                if self.calculate_field_of_regard
                else None
            ),
            in_eclipse=self.acs.in_eclipse,
            star_tracker_hard_violations=self.acs.star_tracker_hard_violations,
            star_tracker_soft_violations=self.acs.star_tracker_soft_violations,
            star_tracker_functional_count=self.acs.star_tracker_functional_count,
            star_tracker_status=self.acs.star_tracker_status,
            in_constraint=in_constraint_name,
            attitude_constraint=scope_constraint_name,
            attitude_constraint_scope=scope_label
            if scope_constraint_name is not None
            else None,
            ppt_unavailable=self._ppt_unavailable,
            radiator_hard_violations=self.acs.radiator_hard_violations,
            telescope_hard_violations=self.acs.telescope_hard_violations,
            radiator_sun_exposure=self.acs.radiator_sun_exposure,
            radiator_earth_exposure=self.acs.radiator_earth_exposure,
            radiator_heat_dissipation_w=self.acs.radiator_heat_dissipation_w,
            sun_body_vector=sun_body_vector,
            earth_body_vector=earth_body_vector,
            quat_w=float(_q[0]),
            quat_x=float(_q[1]),
            quat_y=float(_q[2]),
            quat_z=float(_q[3]),
            gravity_gradient_torque_body_n_m=(
                list(momentum_sample.gravity_gradient_torque_body_n_m)
                if momentum_sample is not None
                else None
            ),
            stored_momentum_body_n_m_s=(
                list(momentum_sample.stored_momentum_body_n_m_s)
                if momentum_sample is not None
                else None
            ),
            stored_momentum_norm_n_m_s=(
                momentum_sample.stored_momentum_norm_n_m_s
                if momentum_sample is not None
                else None
            ),
            actuator_momentum_body_n_m_s=(
                list(momentum_sample.actuator_momentum_body_n_m_s)
                if momentum_sample is not None
                and momentum_sample.actuator_momentum_body_n_m_s is not None
                else None
            ),
            actuator_momentum_norm_n_m_s=(
                momentum_sample.actuator_momentum_norm_n_m_s
                if momentum_sample is not None
                else None
            ),
            wheel_momentum_n_m_s=(
                list(momentum_sample.wheel_momentum_n_m_s)
                if momentum_sample is not None
                and momentum_sample.wheel_momentum_n_m_s is not None
                else None
            ),
            disturbance_torques_body_n_m=(
                {
                    name: list(torque)
                    for name, torque in momentum_sample.torques_body_n_m.items()
                }
                if momentum_sample is not None
                else None
            ),
            disturbance_torque_body_n_m=(
                list(momentum_sample.torque_body_n_m)
                if momentum_sample is not None
                else None
            ),
            geomagnetic_field_body_t=(
                list(momentum_sample.geomagnetic_field_body_t)
                if momentum_sample is not None
                and momentum_sample.geomagnetic_field_body_t is not None
                else None
            ),
            atmosphere_density_kg_m3=(
                momentum_sample.atmosphere_density_kg_m3
                if momentum_sample is not None
                else None
            ),
        )

    def _track_ppt_in_timeline(self) -> None:
        """Track the start of a new PPT in the plan timeline."""
        if self.ppt is not None and (
            len(self.plan) == 0 or self.ppt.begin != self.plan[-1].begin
        ):
            # Before adding new PPT, close the previous one if it has placeholder end time
            if len(self.plan) > 0:
                last_entry = self.plan[-1]
                # Check if end time looks like a placeholder (>= one day from begin).
                # Charging PPTs use exactly one day, science obs use larger values.
                if last_entry.end >= last_entry.begin + DAY_SECONDS:
                    # Set end to the begin time of new PPT (no gap between entries)
                    self._close_last_plan_entry(self.ppt.begin)

            entry = self.ppt.model_copy()
            # As planned schedules do, record the value it was selected with.
            if isinstance(entry, Pointing) and entry.merit_breakdown is not None:
                entry.merit = entry.merit_breakdown.value
            self.plan.append(entry)

    def _process_due_acs_commands(
        self, utime: float
    ) -> tuple[float, float, float, int] | None:
        """Process ACS commands queued for the current tick.

        QueueDITL may enqueue a command after the tick's first ACS update.  If
        that command is due now, re-enter ACS at the same timestamp so exported
        plan entries start when the simulator actually commanded the slew.
        """
        if not self.acs.command_queue:
            return None

        if self.acs.command_queue[0].execution_time > utime:
            return None

        pointing = self._pointing(utime)
        self._sync_acs_slew_metadata()
        self._clear_canceled_ppt(utime)
        self._track_ppt_in_timeline()
        return pointing

    @staticmethod
    def _slew_matches_obsid(slew: Slew | None, obsid: int) -> bool:
        """Return whether a slew exists and targets the given obsid."""
        return slew is not None and int(slew.obsid) == obsid

    def _ppt_has_pending_or_active_slew(self, obsid: int) -> bool:
        """Return whether a slew for this obsid is active, just completed, or still queued."""
        if self._slew_matches_obsid(self.acs.current_slew, obsid):
            return True
        if self._slew_matches_obsid(self.acs.last_slew, obsid):
            return True
        return any(
            command.command_type == ACSCommandType.SLEW_TO_TARGET
            and self._slew_matches_obsid(command.slew, obsid)
            for command in self.acs.command_queue
        )

    def _clear_canceled_ppt(self, utime: float) -> None:
        """Clear a just-selected science PPT whose ACS slew was canceled."""
        if self.ppt is None or self.ppt is self.charging_ppt:
            return
        obstype = self._entry_obstype(self.ppt)
        if obstype not in (ObsType.AT, ObsType.TOO):
            return

        obsid = int(self.ppt.obsid)
        if self._ppt_has_pending_or_active_slew(obsid):
            return

        self.log.log_event(
            utime=utime,
            event_type="QUEUE",
            description=f"Clearing PPT {obsid} - ACS slew was canceled before execution",
            obsid=obsid,
            acs_mode=self.acs.acsmode,
        )
        self.ppt = None

    def _close_ppt_timeline_if_needed(self, utime: float) -> None:
        """Close the last PPT segment in timeline if no active observation.

        This is a safety net to ensure plan timeline is closed if ppt becomes None
        and the end time hasn't been set yet (e.g., has placeholder value).
        """
        if self.ppt is None and len(self.plan) > 0:
            last_entry = self.plan[-1]
            # Check if end time looks like a placeholder (>= one day from begin).
            # Charging PPTs use exactly one day, science obs use larger values.
            if last_entry.end >= last_entry.begin + DAY_SECONDS:
                self._close_last_plan_entry(utime)

    @staticmethod
    def _apply_slew_metadata(
        entry: PlanEntry,
        slew: Slew,
        *,
        update_end: bool = False,
        preserve_collection_window: bool = False,
        preserve_begin: bool = False,
    ) -> None:
        """Copy slew timing and physical attitude onto a plan entry."""
        collection_begin, collection_end = entry.collection_begin, entry.collection_end
        if preserve_begin:
            entry.slewtime = ceil(float(slew.slewend) - float(entry.begin))
        else:
            entry.begin = int(slew.slewstart)
            entry.slewtime = int(round(slew.slewtime))
        entry.slew_rate_fraction = slew.rate_fraction
        entry.slewdist = float(slew.slewdist)
        entry.great_circle_deg = float(slew.great_circle_deg)
        entry.slewpath = slew.slewpath
        if entry.uses_mounted_attitude():
            entry.spacecraft_attitude = (
                float(slew.endra),
                float(slew.enddec),
                float(slew.endroll),
            )
        if slew.instrument_roll is None:
            entry.roll = float(slew.endroll)
        else:
            entry.roll = float(slew.instrument_roll)
            entry.instrument_name = slew.instrument_name
        if update_end:
            if entry.collection_end is None:
                entry.end = int(slew.slewstart + slew.slewtime + entry.ss_max)
        if entry.config is not None:
            timing = entry.step_timing or entry.observation_timing
            entry.set_collection_window(timing)
            if slew._momentum_collection_begin is not None:
                assert (
                    entry.collection_begin is not None
                    and entry.collection_end is not None
                )
                entry.collection_begin = max(
                    entry.collection_begin,
                    min(entry.collection_end, slew._momentum_collection_begin),
                )
            if slew._momentum_collection_end is not None:
                assert (
                    entry.collection_end is not None
                    and entry.collection_begin is not None
                )
                entry.collection_end = max(
                    entry.collection_begin,
                    min(entry.collection_end, slew._momentum_collection_end),
                )
            if (
                preserve_collection_window
                and collection_begin is not None
                and collection_end is not None
            ):
                assert entry.collection_begin is not None
                assert entry.collection_end is not None
                entry.collection_begin = max(entry.collection_begin, collection_begin)
                entry.collection_end = max(
                    entry.collection_begin, min(entry.collection_end, collection_end)
                )

    @staticmethod
    def _entry_matches_science_slew(entry: PlanEntry, slew: Slew) -> bool:
        """Return whether a plan entry corresponds to the given executed science slew."""
        if entry.obstype != ObsType.AT or entry.obsid != slew.obsid:
            return False

        entry_begin = float(entry.begin)
        entry_end = float(entry.end)
        slew_start = float(slew.slewstart)
        has_placeholder_end = entry_end >= entry_begin + DAY_SECONDS
        if has_placeholder_end:
            return True

        # The executed slew is recomputed when it actually runs: `_start_slew`
        # resets `slewstart` to the current step and recalculates `slewtime` from
        # the real attitude.  That actual start almost never equals the predicted
        # start recorded on the entry at enqueue time (the command is processed at
        # least one step later, and may be delayed further for visibility/chaining).
        # Re-sync whenever the slew actually begins within the window the entry
        # already occupies, so stale predicted timing is corrected.
        #
        # Safety: a retry of the same obsid cannot start inside the closed window.
        # An entry is closed at the simulation step that interrupts/ends it
        # (entry.end = t_close).  Any subsequent slew for the same obsid is
        # scheduled at utime >= t_close, so slew_start >= entry_end, which makes
        # the condition below false.  Simulation time is strictly monotonic and
        # _fetch_new_ppt only schedules slews at utime or later, so this boundary
        # holds by construction.
        if entry_begin <= slew_start < entry_end:
            return True

        return abs(entry_begin - slew_start) <= TIME_TOLERANCE_S

    def _sync_gsp_slew_metadata(self, slew: Slew) -> None:
        """Update the GSP plan entry's timing/roll from its associated executed slew."""
        entry = self._gsp_slew_plan_entries.get(slew)
        if entry is not None:
            entry.begin = int(slew.slewstart)
            entry.slewtime = int(round(slew.slewtime))
            entry.slewdist = float(slew.slewdist)
            entry.great_circle_deg = float(slew.great_circle_deg)
            entry.roll = float(slew.endroll)

    def _sync_slew_metadata(self, slew: Slew) -> None:
        """Sync executed contact, science or charging slew metadata."""
        if slew.obstype == ObsType.GSP or slew in self._gsp_slew_plan_entries:
            self._sync_gsp_slew_metadata(slew)
            return

        if slew.obstype == ObsType.CHARGE:
            # Charging takes control at its command time. Its physical slew
            # can start later while the previous motion safely brakes.
            if self.charging_ppt is not None and self.charging_ppt.obsid == slew.obsid:
                self._apply_slew_metadata(self.charging_ppt, slew, preserve_begin=True)
            for entry in reversed(list(self.plan)):
                if (
                    entry.obstype == ObsType.CHARGE
                    and entry.obsid == slew.obsid
                    and float(entry.begin) <= float(slew.slewstart) < float(entry.end)
                ):
                    self._apply_slew_metadata(entry, slew, preserve_begin=True)
                    break
            return

        if slew.obstype != ObsType.PPT:
            return

        if self.ppt is not None and self._entry_matches_science_slew(self.ppt, slew):
            self._apply_slew_metadata(
                self.ppt, slew, update_end=True, preserve_collection_window=True
            )

        for entry in reversed(list(self.plan)):
            if self._entry_matches_science_slew(entry, slew):
                update_end = entry.end >= entry.begin + DAY_SECONDS
                self._apply_slew_metadata(
                    entry, slew, update_end=update_end, preserve_collection_window=True
                )
                return

    def _sync_acs_slew_metadata(self) -> None:
        """Copy executed ACS slew metadata onto exported plan entries."""
        new_commands = self.acs.executed_commands[self._synced_executed_slew_count :]
        for command in new_commands:
            if command.command_type == ACSCommandType.SLEW_TO_TARGET:
                slew = command.slew
                if slew is not None:
                    self._sync_slew_metadata(slew)
        self._synced_executed_slew_count = len(self.acs.executed_commands)

        if self.acs.current_slew is not None:
            self._sync_slew_metadata(self.acs.current_slew)

    def _expected_slew_start_attitude(
        self, utime: float, execution_time: float
    ) -> tuple[float, float, float]:
        """Predict the physical start, including tracking as well as target slews."""
        state = self.acs.science_stop_state(utime)
        if isinstance(state, AttitudeState) and state.utime <= execution_time:
            return state.attitude
        return self.acs.predicted_attitude(execution_time)

    def _handle_mode_operations(
        self, mode: ACSMode, utime: float, ra: float, dec: float
    ) -> None:
        """Handle spacecraft operations based on current mode."""
        if mode == ACSMode.PASS:
            self._handle_pass_mode(utime)
        elif mode == ACSMode.CHARGING:
            self._handle_charging_mode(utime)
        else:
            # Science or SAA modes: handle observations and battery management
            self._handle_science_mode(utime, ra, dec, mode)

    def _refresh_pointing_after_operations(
        self,
        previous_mode: ACSMode,
        utime: float,
        ra: float,
        dec: float,
        roll: float,
        obsid: int,
    ) -> tuple[float, float, float, int, ACSMode]:
        """Re-query ACS pointing and mode if the mode changed or a command is now due."""
        mode = self.acs.get_mode(utime)
        if mode == previous_mode and not self._has_due_acs_command(utime):
            return ra, dec, roll, obsid, mode

        ra, dec, roll, obsid = self._pointing(utime)
        self._sync_acs_slew_metadata()
        return ra, dec, roll, obsid, self.acs.get_mode(utime)

    def _has_due_acs_command(self, utime: float) -> bool:
        """Return whether the ACS command queue has a command due at or before utime."""
        return (
            bool(self.acs.command_queue)
            and self.acs.command_queue[0].execution_time <= utime
        )

    def _handle_science_mode(
        self, utime: float, ra: float, dec: float, mode: ACSMode
    ) -> None:
        """Handle science mode operations: charging, observations, and target acquisition."""
        recoverable_safe_hold = (
            self._active_activity is not None
            and self._active_activity.safe_hold
            and not self.acs.in_safe_mode
        )
        if mode == ACSMode.SAFE and not recoverable_safe_hold:
            if self.ppt is not None:
                self._terminate_ppt(
                    utime, "Observation interrupted by safehold", interrupted=True
                )
            return
        # Finish protective motion before considering discretionary preemption.
        if (
            self.acs.current_slew is not None
            and self.acs.current_slew.obstype == ObsType.IDLE
            and self.acs.current_slew.is_slewing(utime)
        ):
            return
        # Check for battery alert and initiate emergency charging if needed
        if self._should_initiate_charging(utime) and (
            not self._observation_cleanup_under_way(utime)
            or self._below_battery_floor()
        ):
            self._initiate_charging(utime, ra, dec)
            if self.charging_ppt is not None:
                return

        if self._active_activity is not None or self._paused_activity is not None:
            return

        # Check for TOO interrupts (before managing PPT lifecycle)
        # This allows TOOs to preempt ongoing observations
        if self._check_too_interrupt(utime, ra, dec):
            return  # TOO took over, skip normal PPT handling

        # Manage current science PPT lifecycle
        self._manage_ppt_lifecycle(utime, mode)

        # Fetch new PPT if none is active
        if (
            self.ppt is None
            and self._active_activity is None
            and not self._dump_pending
            and self._activity_pending(utime) is None
        ):
            if self._gsp_activity_in_progress(utime):
                self._ppt_unavailable = None
                return
            self._fetch_new_ppt(utime, ra, dec)
            if self.ppt is None:
                self._schedule_idle_recovery(utime)

    def _pointing(self, utime: float) -> tuple[float, float, float, int]:
        """Complete command dispatch before handling scheduler decisions."""
        result = self.acs.pointing(utime)
        if self.acs.readmission_requests:
            self._resolve_momentum_readmissions(utime)
            result = self.acs.pointing(utime)
        return result

    def _resolve_momentum_readmissions(self, utime: float) -> None:
        requests, self.acs.readmission_requests = self.acs.readmission_requests, []
        for slew in requests:
            replacement = self._readmit_momentum_slew(slew, utime)
            if replacement is not None:
                self.acs.enqueue_command(
                    ACSCommand(
                        command_type=ACSCommandType.SLEW_TO_TARGET,
                        execution_time=replacement.slewstart,
                        slew=replacement,
                    )
                )

    def _readmit_momentum_slew(self, slew: Slew, utime: float) -> Slew | None:
        """Re-run admission after an intervening maneuver or delayed command."""
        planner = MomentumObservationPlanner(self)
        if slew.obstype != ObsType.PPT:
            return planner.idle_recovery(utime)
        target = self.ppt
        if target is None or slew.at is not target:
            return None
        # Dispatch queues this request only after reaching rest. The interrupted
        # slew's nominal end no longer describes the physical readiness time.
        admitted = planner.observation(target, utime, ready_time=utime)
        pending = next(
            (
                entry
                for entry in reversed(self.plan.entries)
                if entry.obsid == target.obsid and entry.begin == slew.slewstart
            ),
            None,
        )
        self._momentum_recovery = None
        if admitted is None:
            self._terminate_ppt(
                utime, "Delayed slew no longer admissible, cancelling observation"
            )
            if pending is not None:
                self.plan.entries[:] = [
                    entry for entry in self.plan if entry is not pending
                ]
            self._ppt_unavailable = None
            return None
        target.end = admitted.end
        self._apply_slew_metadata(target, admitted.slew)
        if pending is not None:
            pending.end = admitted.end
            self._apply_slew_metadata(pending, admitted.slew)
        self._momentum_recovery = admitted.recovery
        return admitted.slew

    def _idle_slew_fits_pass(self, slew: Slew) -> bool:
        """Check current pass deadlines, including for a retained escape proof."""
        destination = (slew.endra, slew.enddec, slew.endroll)
        next_pass = self.acs.passrequests.next_pass(slew.slewstart)
        if next_pass is not None and any(
            slew.slewend >= deadline
            for _, deadline in next_pass.tracking_profile_slew_deadlines(
                slew.slewstart, *destination, for_admission=True
            )
        ):
            return False
        return True

    def _validate_idle_slew(self, slew: Slew, hold_end: float) -> bool:
        """The same pass, motion and hold geometry for every idle recovery."""
        destination = (slew.endra, slew.enddec, slew.endroll)
        return (
            self._idle_slew_fits_pass(slew)
            and self._slew_attitude_constraint_violation(slew, ACSMode.SLEWING) is None
            and self._check_attitude_hold_window(
                slew.slewend, hold_end, destination, ACSMode.IDLE
            )
            is None
        )

    def _schedule_idle_recovery(self, utime: float) -> None:
        """Reserve and command a safe inertial hold before the current one expires."""
        if (
            self.config.spacecraft_bus.attitude_control.stored_momentum.capacity_enabled
            is True
        ):
            if self.acs.get_mode(utime) not in (
                ACSMode.IDLE,
                ACSMode.ACTIVITY,
                ACSMode.SAA,
            ):
                return
            recovery = self._momentum_recovery
            self._momentum_recovery = None
            if recovery is None or recovery.slewstart != utime:
                recovery = MomentumObservationPlanner(self).idle_recovery(utime)
            if recovery is not None:
                self.acs.enqueue_command(
                    ACSCommand(
                        command_type=ACSCommandType.SLEW_TO_TARGET,
                        execution_time=utime,
                        slew=recovery,
                    )
                )
            return
        planner = self._idle_safety
        if planner is None or self.acs.get_mode(utime) not in (
            ACSMode.IDLE,
            ACSMode.ACTIVITY,
            ACSMode.SAA,
        ):
            return
        attitude = (self.acs.ra, self.acs.dec, self.acs.roll)
        if utime + self.step_size < planner.departure_deadline(attitude, utime):
            return
        if planner.first_violation(attitude, utime) <= utime:
            self.acs.report_idle_safety_fault(
                utime, "Cannot plan an idle escape from an already unsafe attitude"
            )
            return
        for ra, dec in self.acs._idle_safe_attitude_candidates(utime):
            preferred_roll = optimum_body_roll(
                ra,
                dec,
                utime,
                self.ephem,
                self.config.solar_panel,
                self.constraint,
                science_attitude=False,
                drive_state=self.acs.solar_array_drive_state,
            )
            for roll in self.acs._idle_safe_roll_candidates(preferred_roll):
                slew = Slew(
                    config=self.config,
                    slewrequest=utime,
                    slewstart=utime,
                    startra=attitude[0],
                    startdec=attitude[1],
                    startroll=attitude[2],
                    endra=ra,
                    enddec=dec,
                    endroll=roll,
                    obstype=ObsType.IDLE,
                    obsid=0,
                )
                slew.calc_slewtime()
                if (
                    slew.slewtime <= 0
                    or slew.slewend >= self._simulation_end_deadline()
                ):
                    continue
                hold_end = min(
                    self._simulation_end_deadline(),
                    slew.slewend
                    + planner.reserve
                    + self.config.spacecraft_bus.attitude_control.idle_min_hold_s
                    + self.step_size,
                )
                if not self._validate_idle_slew(slew, hold_end):
                    continue
                self.acs.enqueue_command(
                    ACSCommand(
                        command_type=ACSCommandType.SLEW_TO_TARGET,
                        execution_time=utime,
                        slew=slew,
                    )
                )
                self.log.log_event(
                    utime=utime,
                    event_type="ACS",
                    acs_mode=ACSMode.IDLE,
                    description="Scheduled rate-limited safe-IDLE recovery slew",
                )
                return
        self.acs.report_idle_safety_fault(
            utime, "No path-validated safe-IDLE recovery found before hold expiry"
        )

    def _battery_fault_due(self, utime: float) -> bool:
        """Whether this tick's battery sample already calls for fault safe mode."""
        faults = self.fault_management
        if faults.safe_mode_requested:
            return True
        if not faults.safe_mode_on_red:
            return False
        state = faults.states.get("battery_level")
        red_seconds = (
            state.continuous_red_seconds + self.step_size
            if state is not None and state.current == "red"
            else 0.0
        )
        return any(
            threshold.name == "battery_level"
            and threshold.triggers_safe_mode
            and threshold.safe_mode_delay_seconds <= red_seconds
            and threshold.classify(self.battery.battery_level) == "red"
            and (
                threshold.acs_modes is None
                or self.acs.get_mode(utime) in threshold.acs_modes
            )
            for threshold in faults.thresholds
        )

    def _should_initiate_charging(self, utime: float) -> bool:
        """Check if emergency charging should be initiated.

        Not while a ground contact is under way, from its ingress slew to its
        end: the contact takes precedence, and charging would slew away from the
        tracking attitude the contact needs.
        """
        eligible = (
            not self.acs.in_safe_mode
            and self.charging_ppt is None
            and not self._gsp_activity_in_progress(utime)
            and self.emergency_charging.should_initiate_charging(
                utime, self.ephem, self.battery.battery_alert
            )
        )
        activity = self._active_activity
        if not eligible or activity is None:
            return eligible
        if self._battery_fault_due(utime):
            return False
        can_finish = self._activity_fits_before_recharge(
            activity,
            utime,
            self._activity_hold_begin,
            self._activity_end,
            self._activity_attitude,
            self._activity_slew,
        )
        if can_finish and self._charge_waiting_activity != activity.obsid:
            self._charge_waiting_activity = activity.obsid
            self.log.log_event(
                utime=utime,
                event_type="CHARGING",
                obsid=activity.obsid,
                description=f"Emergency charging waits for {activity.name}; remaining hold and charge ingress stay above the discharge floor",
                acs_mode=self.acs.acsmode,
            )
        return not can_finish

    def _pause_activity_for_charging(self, utime: float) -> None:
        activity = self._active_activity
        if activity is None:
            return
        remaining = max(0.0, self._activity_end - max(utime, self._activity_hold_begin))
        if activity.desaturation:
            remaining = activity.duration_seconds
        self._paused_activity = _PausedActivity(
            source=activity, remaining_seconds=remaining
        )
        interruption = ActivityInterruption(
            time=utime,
            remaining_seconds=remaining,
            disposition="restart" if activity.desaturation else "resume",
        )
        assert activity.obsid is not None
        self.acs.cancel_pending_slews(activity.obsid)
        self._end_activity(utime, interruption)
        self.log.log_event(
            utime=utime,
            event_type="ACTIVITY",
            obsid=activity.obsid,
            description=f"Emergency charging interrupted {activity.name}; {remaining:g}s retained to {interruption.disposition} after recharge",
            acs_mode=self.acs.acsmode,
        )

    def _observation_cleanup_under_way(self, utime: float) -> bool:
        """Whether the observation has stopped collecting and is paying its
        cleanup and handoff budget, which emergency charging waits for."""
        ppt = self.ppt
        return (
            ppt is not None
            and ppt.collection_begin is not None
            and ppt.collection_end is not None
            and ppt.collection_begin < utime
            and ppt.collection_end <= utime < ppt.end
            and self._ppt_timing(ppt).post_collection_seconds > 0.0
        )

    def _initiate_charging(self, utime: float, ra: float, dec: float) -> None:
        """Initiate emergency charging by creating charging PPT and sending command to ACS.

        An observation that has collected science keeps it: collection stops,
        and charging begins at the first step by which the observation's
        cleanup and handoff budget is paid. One still slewing or setting up
        is cut now, unless an earlier step of its visit has collected. So is
        any observation while the battery is below its depth-of-discharge
        floor, its cleanup unpaid.
        """
        if not self._below_battery_floor():
            begin = self._charging_begin(utime)
            if begin > utime:
                self._defer_charging(utime, begin)
                return
        charging_ppt = self.emergency_charging.create_charging_pointing(
            utime,
            self.ephem,
            ra,
            dec,
            drive_state=self.acs.solar_array_drive_state,
            lastroll=self.acs.roll,
        )
        if charging_ppt is None:
            return

        violation = self._charging_slew_violation(charging_ppt, utime, ra, dec)
        if violation is not None:
            violation_time, constraint_name, scope_label = violation
            self.log.log_event(
                utime=utime,
                event_type="CHARGING",
                description=(
                    f"Skipping emergency charge slew - path violates "
                    f"{constraint_name} ({scope_label}) at "
                    f"{unixtime2date(violation_time)}"
                ),
                obsid=charging_ppt.obsid,
                acs_mode=self.acs.acsmode,
            )
            self.emergency_charging.current_charging_ppt = None
            return

        if self.ppt is not None and utime >= self.ppt.end:
            # Finished, not interrupted.
            if self._sequence is not None and self.ppt.step is not None:
                self._sequence.ending = True
                self._advance_sequence(utime)
            else:
                self._terminate_ppt(
                    utime, reason="Time window elapsed, ending observation"
                )
        self._pause_activity_for_charging(utime)
        interrupted_ppt = self.ppt
        self.charging_ppt = charging_ppt
        if interrupted_ppt is not None and not interrupted_ppt.done:
            self.log.log_event(
                utime=utime,
                event_type="CHARGING",
                description=(
                    "Battery below recharge threshold; interrupting science observation "
                    "for charging"
                ),
                obsid=interrupted_ppt.obsid,
                acs_mode=self.acs.acsmode,
            )
            # End this visit, not the target's remaining integration budget.
            interrupted_ppt.end = utime

        if interrupted_ppt is not None:
            if (
                len(self.plan) > 0
                and self._entry_obstype(self.plan[-1]) == ObsType.AT
                and int(self.plan[-1].obsid) == int(interrupted_ppt.obsid)
            ):
                self._close_last_plan_entry(
                    utime, pay_cleanup=not self._below_battery_floor()
                )
            self.acs.end_science_observation(utime)
            self._cut_sequence(utime)

        command = ACSCommand(
            command_type=ACSCommandType.START_BATTERY_CHARGE,
            execution_time=utime,
            ra=self.charging_ppt.ra,
            dec=self.charging_ppt.dec,
            roll=self.charging_ppt.roll,
            obsid=self.charging_ppt.obsid,
        )
        self.acs.enqueue_command(command)
        self.ppt = self.charging_ppt

    def _below_battery_floor(self) -> bool:
        """Whether the battery is below its depth-of-discharge floor."""
        return self.battery.below_minimum_charge_level is True

    def _charging_slew_violation(
        self, charging_ppt: Pointing, utime: float, ra: float, dec: float
    ) -> tuple[float, str, str] | None:
        """The first violation on the slew to a charging pointing, if any."""
        slew = Slew(config=self.config)
        slew.ephem = self.acs.ephem
        slew.slewrequest = utime
        slew.slewstart = utime
        slew.startra = ra
        slew.startdec = dec
        slew.startroll = self.acs.roll
        slew.endra = charging_ppt.ra
        slew.enddec = charging_ppt.dec
        slew.endroll = charging_ppt.roll
        slew.obstype = ObsType.CHARGE
        slew.obsid = charging_ppt.obsid
        slew.at = charging_ppt
        slew.calc_slewtime()
        return self._slew_attitude_constraint_violation(slew, ACSMode.SLEWING)

    def _charging_possible(self, begin: float) -> bool:
        """Whether charging could begin at ``begin``, from the attitude held now."""
        if begin >= self._simulation_end_deadline():
            return False
        ra, dec = self.acs.ra, self.acs.dec
        pointing = self.emergency_charging.create_charging_pointing(
            begin,
            self.ephem,
            ra,
            dec,
            drive_state=self.acs.solar_array_drive_state,
            lastroll=self.acs.roll,
            preview=True,
        )
        return (
            pointing is not None
            and self._charging_slew_violation(pointing, begin, ra, dec) is None
        )

    def _visit_teardown(self, ppt: Pointing, utime: float) -> ObservationTiming | None:
        """The budgets of the step the visit would be ended with.

        They are owed once any step has collected, so also while slewing to a
        later step or setting up for it. None where the observation pays its
        own cleanup and handoff, or the visit has collected nothing.
        """
        run = self._sequence
        if (
            run is None
            or ppt.step is None
            or run.ending
            or ppt.collection_begin is None
            or ppt.collection_end is None
        ):
            return None
        last = run.index + 1 >= len(run.sequence.steps)
        collecting = utime > ppt.collection_begin
        if (collecting and last) or (not collecting and run.index == 0):
            return None
        own = self._ppt_timing(ppt)
        base = self._timing_for(run.parent)
        teardown = own.model_copy(
            update={
                "cleanup_steps": list(base.cleanup_steps),
                "cleanup_seconds": base.cleanup_seconds,
                "handoff_seconds": base.handoff_seconds,
            }
        )
        if not collecting and teardown.post_collection_seconds <= 0.0:
            # Nothing to pay on arrival, so no reason to finish the slew.
            return None
        return teardown

    def _visit_abandoned(self, ppt: Pointing) -> bool:
        """Whether the visit is ending at a step that collects nothing."""
        return (
            self._sequence is not None
            and self._sequence.ending
            and ppt.step is not None
            and ppt.collection_begin is not None
            and ppt.collection_begin == ppt.collection_end
        )

    def _charging_begin(self, utime: float) -> float:
        """The first step at which the observation's teardown can be paid."""
        ppt = self.ppt
        end = self._too_cleanup_end(utime)
        if ppt is not None:
            if self._visit_abandoned(ppt):
                end = ppt.end
            teardown = self._visit_teardown(ppt, utime)
            if teardown is not None and ppt.collection_end is not None:
                assert ppt.collection_begin is not None
                stop = max(ppt.collection_begin, min(utime, ppt.collection_end))
                end = stop + teardown.post_collection_seconds
        return utime + ceil(max(0.0, end - utime) / self.step_size) * self.step_size

    def _defer_charging(self, utime: float, begin: float) -> None:
        """Stop collecting so that charging can begin at ``begin``, if it can.

        Science is only given up for charging that is expected to happen: the
        spacecraft must be in sunlight then, with a charging attitude and a
        safe slew to it. Otherwise the observation goes on, and the alert is
        considered again at the next step.
        """
        ppt = self.ppt
        assert ppt is not None
        if not self._charging_possible(begin):
            return
        teardown = self._visit_teardown(ppt, utime)
        if teardown is not None:
            assert self._sequence is not None and ppt.collection_end is not None
            assert ppt.collection_begin is not None
            self._sequence.ending = True
            ppt._step_timing = teardown
            abandoned = utime <= ppt.collection_begin
            if abandoned:
                # Between steps: this one collects nothing, and the teardown
                # owed to the earlier ones is paid on arrival, as a plan entry
                # has no place for it during a slew.
                ppt.collection_end = ppt.collection_begin
            ppt.end = ppt.collection_end + teardown.post_collection_seconds
            if self.plan and self.plan[-1].begin == ppt.begin:
                self.plan[-1]._step_timing = teardown
                self.plan[-1].collection_begin = ppt.collection_begin
                self.plan[-1].collection_end = ppt.collection_end
                self.plan[-1].end = ppt.end
            if abandoned:
                self.log.log_event(
                    utime=utime,
                    event_type="CHARGING",
                    description=(
                        f"Ending visit between steps for emergency charging; "
                        f"cleanup/handoff until {unixtime2date(ppt.end)}"
                    ),
                    obsid=ppt.obsid,
                    acs_mode=self.acs.acsmode,
                )
                return
        post = self._ppt_timing(ppt).post_collection_seconds
        self._reserve_cleanup(
            max(utime, begin - post),
            decision_time=utime,
            event_type="CHARGING",
            before="emergency charging",
            waiting="charging",
        )

    def _setup_simulation_timing(self) -> bool:
        """Set up timing aspect of simulation."""
        self.ustart = self.begin.timestamp()
        self._activities_left = [
            a
            for a in self._activities_left
            if a.latest_start + a.duration_seconds > self.ustart
            and a.begin < self.end.timestamp()
        ]
        self.uend = self.end.timestamp()
        # Check that the start/end times fall within the ephemeris
        # Ephemeris uses timestamp attribute which is a list of datetime objects
        if (
            self.begin not in self.ephem.timestamp
            or self.end not in self.ephem.timestamp
        ):
            raise ValueError("ERROR: Ephemeris does not cover simulation date range")

        self.utime = (
            np.arange(self.ustart, self.uend, self.step_size).astype(float).tolist()
        )
        return True

    def _schedule_groundstation_passes(self) -> None:
        """Populate groundstation passes for the simulation window."""
        if self.coverage is not None:
            # PassTimes already booked these contacts before execution.
            # ACS pass requests contain only spacecraft tracking activities.
            self.passes = self.coverage.pass_times
            return
        self.passes = self.acs.passrequests
        if (
            self.acs.passrequests.passes is None
            or len(self.acs.passrequests.passes) == 0
        ):
            self.log.log_event(
                utime=self.ustart,
                event_type="INFO",
                description="Scheduling groundstation passes...",
            )
            # Extract year and day-of-year from begin datetime
            year = self.begin.year
            day = self.begin.timetuple().tm_yday
            # Calculate length in days from begin/end: every day the run
            # touches, so a run shorter than a day still gets its passes.
            length = max(1, int(-(-(self.end - self.begin).total_seconds() // 86400)))
            self.acs.passrequests.get(year, day, length)
            for p in self.acs.passrequests.passes:
                self.log.log_event(
                    utime=self.ustart,
                    event_type="PASS",
                    description=f"Scheduled pass: {p}",
                )

            for dropped, selected in self.acs.passrequests.dropped_overlapping_passes:
                self.log.log_event(
                    utime=self.ustart,
                    event_type="PASS",
                    description=(
                        f"Skipped overlapping pass opportunity: {dropped} "
                        f"overlaps selected pass {selected}"
                    ),
                )

            for dropped in self.acs.passrequests.dropped_constraint_passes:
                self.log.log_event(
                    utime=self.ustart,
                    event_type="PASS",
                    description=f"Skipped constraint-unsafe pass opportunity: {dropped}",
                )

            if not self.acs.passrequests.passes:
                self.log.log_event(
                    utime=self.ustart,
                    event_type="INFO",
                    description="No groundstation passes scheduled.",
                )

    def _ground_pass_key(self, gspass: Pass) -> tuple[str, float, float]:
        """Return the (station, begin, end) identity key for a pass."""
        return gspass.station, gspass.begin, gspass.end

    def _overlaps_planned_gsp(self, gspass: Pass) -> bool:
        """Return whether a pass overlaps an already-planned GSP entry."""
        return any(
            entry.obstype == ObsType.GSP
            and gspass.begin < entry.end
            and gspass.end > entry.begin
            for entry in self.plan
        )

    def _allocate_if_due(self, utime: float) -> None:
        """Allocate the remaining exposure again when a new bin begins."""
        if self.allocator is None or not isinstance(self.queue, Queue):
            return
        if self._next_allocation is not None and utime < self._next_allocation:
            return
        if self.coverage is not None:
            self.allocator.ctx.coverage = self.coverage
        allocation = self.allocator.allocate(
            self.queue.targets,
            utime,
            unplanned={int(t.obsid) for t in self._too_targets.values()},
            start_volume_gb=(
                {
                    name: float(view.recorder.current_volume_gb)
                    for name, view in self.config.recorder_views().items()
                }
                if isinstance(self.config.data_storage, DataStorage)
                else float(self.recorder.current_volume_gb)
            ),
        )
        bin_end = next(
            (b1 for b0, b1 in allocation.bins if b0 <= utime < b1), self.uend
        )
        self.allocation = allocation
        self._next_allocation = bin_end
        # What each request has collected when the bin begins: the bonus is
        # for the seconds the bin allocates beyond that, so once a request
        # has collected its allocation the rest competes at its merit.
        targets = {int(t.obsid): t for t in self.queue.targets}
        collected_before = {
            obsid: float(target.collected_seconds) for obsid, target in targets.items()
        }
        current = allocation.bins_overlapping(utime, bin_end)

        def remaining(obsid: int) -> float | None:
            per_bin = allocation.seconds.get(obsid)
            if per_bin is None:
                # Never considered, as a Target of Opportunity submitted
                # since: allocated without limit.
                return None
            target = targets.get(obsid)
            collected = (
                float(target.collected_seconds) - collected_before.get(obsid, 0.0)
                if target is not None
                else 0.0
            )
            return sum(per_bin.get(k, 0.0) for k in current) - collected

        self.queue.prefer = remaining

    def _gsp_activity_in_progress(self, utime: float) -> bool:
        """Return whether a ground station contact is still active at utime."""
        return (
            self._active_gsp_end_time is not None and utime < self._active_gsp_end_time
        )

    def _terminate_active_ppt_for_gsp(self, utime: float) -> None:
        """Terminate whichever PPT (charging or science) is active ahead of a ground station pass."""
        if self.ppt is None:
            return
        if self.ppt == self.charging_ppt:
            self._terminate_charging_ppt(utime)
        else:
            self._terminate_science_ppt_for_pass(utime)

    def _gsp_plan_entry_allowed(self, gspass: Pass, reserved_begin: float) -> bool:
        """Check whether this pass should be represented in the exported plan."""
        key = self._ground_pass_key(gspass)
        if key in self._planned_gsp_keys:
            return True

        if self._overlaps_planned_gsp(gspass):
            self.log.log_event(
                utime=reserved_begin,
                event_type="PASS",
                description=f"Skipping overlapping pass opportunity for {gspass.station}",
                obsid=gspass.obsid,
                acs_mode=self.acs.acsmode,
            )
            return False

        return True

    def _record_gsp_plan_entry(
        self, gspass: Pass, reserved_begin: float, slew: Slew | None = None
    ) -> bool:
        """Record an accepted ground-station pass command in the exported plan."""
        key = self._ground_pass_key(gspass)
        if key in self._planned_gsp_keys:
            return True

        station, pass_begin, pass_end = key

        self._terminate_active_ppt_for_gsp(reserved_begin)

        if len(self.plan) > 0:
            last_entry = self.plan[-1]
            if last_entry.obstype != ObsType.GSP and last_entry.end > reserved_begin:
                self._close_last_plan_entry(reserved_begin)

        entry = PlanEntry(config=self.config)
        entry.name = f"{station}_PASS"
        entry.ra = gspass.gsstartra
        entry.dec = gspass.gsstartdec
        entry.roll = gspass.gsstartroll
        entry.begin = reserved_begin
        entry.end = pass_end
        entry.slewtime = (
            int(round(slew.slewtime))
            if slew is not None
            else max(0, int(round(pass_begin - reserved_begin)))
        )
        if slew is not None:
            entry.slewdist = float(slew.slewdist)
            entry.great_circle_deg = float(slew.great_circle_deg)
            if slew.obstype == ObsType.IDLE:
                entry.contact_ingress = "reposition"
        entry.obsid = gspass.obsid
        entry.obstype = ObsType.GSP
        entry.ss_min = 0
        contact_duration = max(0, int(round(pass_end - max(pass_begin, entry.begin))))
        entry.ss_max = contact_duration
        entry.exptime = contact_duration
        entry.station = station
        station_location = self._gsp_station_location(station)
        if station_location is not None:
            entry.station_lat_deg, entry.station_lon_deg, entry.station_alt_m = (
                station_location
            )
        entry.contact_begin = pass_begin
        entry.contact_end = pass_end
        entry.track_start_ra = gspass.gsstartra
        entry.track_start_dec = gspass.gsstartdec
        entry.track_start_roll = gspass.gsstartroll
        entry.track_end_ra = gspass.gsendra
        entry.track_end_dec = gspass.gsenddec
        entry.track_end_roll = gspass.gsendroll

        self.plan.append(entry)
        self._active_gsp_end_time = pass_end
        if slew is not None:
            self._gsp_slew_plan_entries[slew] = entry
        self._planned_gsp_keys.add(key)
        self.log.log_event(
            utime=reserved_begin,
            event_type="PASS",
            description=(
                f"Added GSP plan entry for {station} pass from "
                f"{unixtime2date(reserved_begin)} to {unixtime2date(pass_end)}"
            ),
            obsid=entry.obsid,
            acs_mode=self.acs.acsmode,
        )
        return True

    def _gsp_station_location(self, station: str) -> tuple[float, float, float] | None:
        """Look up a ground station's lat/lon/elevation for plan export, if available."""
        try:
            ground_station = self.config.ground_stations.get(station)
        except (AttributeError, KeyError):
            return None

        try:
            return (
                float(ground_station.latitude_deg),
                float(ground_station.longitude_deg),
                float(ground_station.elevation_m),
            )
        except (AttributeError, TypeError, ValueError):
            return None

    def _planned_gsp_entry(self, gspass: Pass) -> PlanEntry | None:
        """Find the exported plan entry matching a scheduled pass."""
        station, pass_begin, pass_end = self._ground_pass_key(gspass)
        for entry in reversed(self.plan):
            if self._entry_obstype(entry) != ObsType.GSP:
                continue
            contact_begin = entry.contact_begin
            contact_end = entry.contact_end
            if (
                entry.station == station
                and contact_begin is not None
                and contact_end is not None
                and abs(float(contact_begin) - pass_begin) <= TIME_TOLERANCE_S
                and abs(float(contact_end) - pass_end) <= TIME_TOLERANCE_S
            ):
                return entry
        return None

    def _gsp_slew_for_profile(
        self,
        gspass: Pass,
        profile: list[tuple[float, float, float]],
        utime: float,
        ra: float,
        dec: float,
        roll: float,
    ) -> Slew | None:
        """Build the incoming slew for one tracking-profile candidate."""
        if utime >= gspass.begin:
            target = gspass.attitude_for_profile_at(profile, utime)
        else:
            target = profile[0] if profile else None
        if target is None:
            return None

        slew = Slew(config=self.config)
        slew.startra = ra
        slew.startdec = dec
        slew.startroll = roll
        slew.slewstart = utime
        slew.endra, slew.enddec, slew.endroll = target
        slew.obstype = ObsType.GSP
        slew.obsid = gspass.obsid
        slew.calc_slewtime()
        return slew

    def _parked_pass_ingress(
        self,
        gspass: Pass,
        profiles: list[list[tuple[float, float, float]]],
        utime: float,
        ra: float,
        dec: float,
        roll: float,
    ) -> tuple[list[tuple[float, float, float]], Slew] | None:
        """An ingress from a parked attitude no ``PASS`` slew can leave.

        An attitude the spacecraft idles at need only meet the ``IDLE`` scopes.
        Where it violates the ``PASS`` ones, every ingress slew does at its
        first sample, whichever profile it aims at, and would do so for as long
        as the spacecraft stays parked. Such an ingress is flown as any other
        slew off that attitude would be: in ``SLEWING``, then holding in
        ``IDLE`` until the contact begins. The profile itself still meets the
        ``PASS`` scopes. The contact takes precedence over an observation or
        emergency charging at such an attitude, as it does elsewhere.
        """
        if (
            self.acs.acsmode == ACSMode.DESAT
            or utime >= gspass.begin
            or self._attitude_constraint_name_for_attitude(
                ra, dec, roll, utime, ACSMode.PASS
            )
            is None
        ):
            return None
        for profile in profiles:
            slew = self._gsp_slew_for_profile(gspass, profile, utime, ra, dec, roll)
            if slew is None or slew.slewend > gspass.begin:
                continue
            slew.obstype = ObsType.IDLE
            if (
                self._slew_attitude_constraint_violation(slew, ACSMode.SLEWING) is None
                and self._check_attitude_hold_window(
                    slew.slewend,
                    gspass.begin,
                    (slew.endra, slew.enddec, slew.endroll),
                    ACSMode.IDLE,
                )
                is None
            ):
                return profile, slew
        return None

    def _command_pass_ingress(
        self,
        gspass: Pass,
        profile: list[tuple[float, float, float]],
        slew: Slew,
        utime: float,
    ) -> None:
        """Command the slew into a contact and reserve the contact in the plan."""
        gspass.select_tracking_profile(profile)
        self.log.log_event(
            utime=utime,
            event_type="SLEW",
            description=f"Slewing for pass to {gspass.station}",
            acs_mode=self.acs.acsmode,
        )
        self.acs.enqueue_command(
            ACSCommand(
                command_type=ACSCommandType.SLEW_TO_TARGET,
                execution_time=utime,
                slew=slew,
            )
        )
        self._record_gsp_plan_entry(gspass, reserved_begin=utime, slew=slew)

    def _close_gsp_plan_entry(self, gspass: Pass, executed_end: float) -> None:
        """Extend a GSP plan entry's end time to match when the pass actually ended."""
        entry = self._planned_gsp_entry(gspass)
        if entry is None:
            return
        if entry.end < executed_end:
            entry.end = executed_end

    def _check_and_manage_passes(
        self, utime: float, ra: float, dec: float, roll: float = 0.0
    ) -> bool:
        """Check pass timing and send appropriate commands to ACS."""

        if self.acs.in_safe_mode or self.acs.acsmode == ACSMode.SAFE:
            return False

        commanded_pass = self.acs.current_pass
        if (
            self.acs.acsmode == ACSMode.PASS
            and commanded_pass is not None
            and not commanded_pass.in_pass(utime)
        ):
            self.log.log_event(
                utime=utime,
                event_type="PASS",
                description="Commanded pass ended, commanding ACS to end pass",
                acs_mode=self.acs.acsmode,
            )
            self._close_gsp_plan_entry(commanded_pass, utime)
            self._active_gsp_end_time = None
            command = ACSCommand(
                command_type=ACSCommandType.END_PASS,
                execution_time=utime,
            )
            self.acs.enqueue_command(command)
            return True

        # Check if we're in a pass, if yes, command ACS to start the pass
        current_pass = self.acs.passrequests.current_pass(utime)
        if current_pass is not None and self.acs.acsmode != ACSMode.PASS:
            if not current_pass.at_selected_tracking_attitude(utime, ra, dec, roll):
                self.log.log_event(
                    utime=utime,
                    event_type="PASS",
                    description=(
                        f"Skipping pass start for {current_pass.station} - "
                        "spacecraft did not reach the selected safe tracking "
                        "attitude before contact"
                    ),
                    obsid=current_pass.obsid,
                    acs_mode=self.acs.acsmode,
                )
                return False
            if not self._gsp_plan_entry_allowed(current_pass, reserved_begin=utime):
                return False
            self.log.log_event(
                utime=utime,
                event_type="PASS",
                description="In pass, commanding ACS to start pass",
                acs_mode=self.acs.acsmode,
            )
            command = ACSCommand(
                command_type=ACSCommandType.START_PASS,
                execution_time=utime,
            )
            self.acs.enqueue_command(command)
            self._record_gsp_plan_entry(current_pass, reserved_begin=utime)
            return True

        # Check if a pass just ended, if yes, command ACS to end the pass.
        # FIXME: This works but isn't super clean.
        previous_pass = self.acs.passrequests.current_pass(utime - self.ephem.step_size)
        if previous_pass and current_pass is None:
            self.log.log_event(
                utime=utime,
                event_type="PASS",
                description="Pass ended, commanding ACS to end pass",
                acs_mode=self.acs.acsmode,
            )
            self._close_gsp_plan_entry(previous_pass, utime)
            self._active_gsp_end_time = None
            command = ACSCommand(
                command_type=ACSCommandType.END_PASS,
                execution_time=utime,
            )
            self.acs.enqueue_command(command)
            return True

        # Check to see if it's time to slew to the next pass
        # Skip if already in PASS or SLEWING mode - can't interrupt a slew mid-motion.
        # Pass-aware scheduling in _fetch_new_ppt prevents conflicts.
        if self.acs.acsmode in (ACSMode.PASS, ACSMode.SLEWING):
            return False

        next_pass = self.acs.passrequests.next_pass(utime)

        # If there's no next pass, nothing to do
        if next_pass is None:
            return False

        # An accepted reservation already owns its ingress and tracking profile.
        # Replanning it after the ingress slew completes can select a different
        # profile and leave the spacecraft off-attitude at contact start.
        if self._ground_pass_key(next_pass) in self._planned_gsp_keys:
            return False

        # Check if it's time to start slewing for the next pass. Tracking
        # profiles are all pass-safe, but their incoming slew paths depend on
        # the actual attitude at this step.
        if next_pass.time_to_slew(utime=utime, ra=ra, dec=dec, roll=roll):
            due_profiles = (
                next_pass.tracking_profiles_due_for_slew(
                    utime=utime,
                    ra=ra,
                    dec=dec,
                    roll=roll,
                )
                if next_pass.ephem is not None
                else []
            )
            if not due_profiles:
                # Preserve support for externally constructed Pass objects that
                # only provide the legacy start-attitude fields.
                due_profiles = next_pass.available_tracking_profiles() or [
                    [
                        (
                            next_pass.gsstartra,
                            next_pass.gsstartdec,
                            next_pass.gsstartroll,
                        )
                    ]
                ]
            if not self._gsp_plan_entry_allowed(next_pass, reserved_begin=utime):
                return False
            first_violation: tuple[float, str, str] | None = None
            for profile in due_profiles:
                slew = self._gsp_slew_for_profile(
                    next_pass,
                    profile,
                    utime,
                    ra,
                    dec,
                    roll,
                )
                if slew is None:
                    continue
                violation = self._slew_attitude_constraint_violation(slew, ACSMode.PASS)
                if violation is not None:
                    if first_violation is None:
                        first_violation = violation
                    continue

                self._command_pass_ingress(next_pass, profile, slew, utime)
                return True

            if first_violation is not None:
                parked = self._parked_pass_ingress(
                    next_pass, due_profiles, utime, ra, dec, roll
                )
                if parked is not None:
                    self._command_pass_ingress(next_pass, *parked, utime)
                    return True
                violation_time, constraint_name, scope_label = first_violation
                detail = (
                    f"first candidate violates {constraint_name} ({scope_label}) "
                    f"at {unixtime2date(violation_time)}"
                )
            else:
                detail = "no candidate produced a valid slew"
            self.log.log_event(
                utime=utime,
                event_type="PASS",
                description=(
                    f"Skipping pass slew to {next_pass.station} - no "
                    f"constraint-safe tracking-profile ingress; {detail}"
                ),
                obsid=next_pass.obsid,
                acs_mode=self.acs.acsmode,
            )
            return False

        return False

    def _handle_pass_mode(self, utime: float) -> None:
        """Handle spacecraft behavior during ground station passes."""
        # Terminate any active observations during passes
        self._terminate_science_ppt_for_pass(utime)
        if self.charging_ppt is not None:
            self._terminate_charging_ppt(utime)

    def _handle_charging_mode(self, utime: float) -> None:
        """Monitor battery and constraints during emergency charging."""
        # Sync state for legacy test compatibility
        self._sync_charging_state()

        # Check if charging should terminate
        termination_reason = self.emergency_charging.check_termination(
            utime, self.battery, self.ephem
        )
        if termination_reason is not None:
            self._terminate_emergency_charging(termination_reason, utime)
            # Immediately fetch a new PPT to avoid 1-step SCIENCE gap
            # Get current pointing from ACS
            ra, dec = self.acs.ra, self.acs.dec
            self._fetch_new_ppt(utime, ra, dec)

    def _sync_charging_state(self) -> None:
        """Synchronize emergency_charging module state with queue state."""
        if (
            self.charging_ppt is not None
            and self.emergency_charging.current_charging_ppt is None
        ):
            self.emergency_charging.current_charging_ppt = self.charging_ppt

    def _manage_ppt_lifecycle(self, utime: float, mode: ACSMode) -> None:
        """Manage the lifecycle of the current pointing (PPT)."""
        if self.ppt is None:
            return

        # Handle charging PPT constraint checks (regardless of mode)
        if self.ppt == self.charging_ppt:
            # Check constraints for charging PPT even if mode hasn't transitioned yet
            # The destination is a complete body pose. During its ingress,
            # combining that direction with the current roll invents a pose
            # that neither the charge command nor the executor requested.
            pose = (
                (self.acs.ra, self.acs.dec, self.acs.roll)
                if mode == ACSMode.CHARGING
                else (self.ppt.ra, self.ppt.dec, self.ppt.roll)
            )
            violation = self._attitude_constraint_name_for_attitude(
                *pose,
                utime,
                ACSMode.CHARGING,
            )
            if violation is not None:
                constraint_name, scope_label = violation
                constraint_text = f"{constraint_name} ({scope_label})"
                self.log.log_event(
                    utime=utime,
                    event_type="CHARGING",
                    description=f"Charging PPT {constraint_text} constrained, terminating",
                    obsid=self.ppt.obsid,
                    acs_mode=self.acs.acsmode,
                )
                self._terminate_emergency_charging("constraint", utime)
            return

        if mode == ACSMode.SLEWING:
            return

        # Check termination conditions
        self._check_ppt_termination(utime)

    def _check_ppt_termination(self, utime: float) -> None:
        """Check if PPT should terminate due to constraints, completion, or timeout."""
        assert self.ppt is not None

        violation = self._attitude_constraint_name_for_attitude(
            self.acs.ra,
            self.acs.dec,
            self.acs.roll,
            utime,
            ACSMode.SCIENCE,
        )
        if (
            violation is not None
            and violation[0] == "science_eclipse"
            and utime >= self.ppt.end
        ):
            violation = None
        if violation is not None:
            constraint_name, scope_label = violation
            constraint_text = f"{constraint_name} ({scope_label})"
            self._terminate_ppt(
                utime,
                reason=f"Target {constraint_text} constrained, ending observation",
                interrupted=constraint_name == "science_eclipse",
            )
        elif utime >= self.ppt.end:
            if self._sequence is not None and self.ppt.step is not None:
                self._advance_sequence(utime)
            else:
                self._terminate_ppt(
                    utime, reason="Time window elapsed, ending observation"
                )
        elif (
            self._ppt_deadline() is not None
            and self.ppt.collected_seconds == 0
            and utime > float(self._ppt_deadline() or 0.0)
        ):
            # A start deadline is missed if no science has begun by then,
            # whatever delayed it (e.g. an unforeseen SAA entry).
            self._terminate_ppt(
                utime,
                reason="Collection did not start before deadline, ending observation",
            )

    def _constraint_name_for_science_attitude(
        self,
        ra: float,
        dec: float,
        roll: float,
        utime: float,
    ) -> tuple[str, str] | None:
        """Return the violated constraint name/scope for an attitude in SCIENCE mode."""
        return self._attitude_constraint_name_for_attitude(
            ra, dec, roll, utime, ACSMode.SCIENCE
        )

    def _check_locked_roll_window(
        self,
        obs_start_time: float,
        obs_val_end: float,
        spacecraft_attitude: tuple[float, float, float],
        *,
        target: Pointing | None = None,
    ) -> tuple[float, str, str] | None:
        """Check grid samples bracketing the entire locked-attitude window."""
        return self._check_attitude_hold_window(
            obs_start_time,
            obs_val_end,
            spacecraft_attitude,
            ACSMode.SCIENCE,
            target=target,
        )

    def _check_attitude_hold_window(
        self,
        start: float,
        end: float,
        attitude: tuple[float, float, float],
        mode: ACSMode,
        *,
        target: Pointing | None = None,
    ) -> tuple[float, str, str] | None:
        """Shared rest-hold geometry on the bracketing ephemeris grid."""
        science_target = target if target is not None else self.ppt
        if (
            mode == ACSMode.SCIENCE
            and science_target is not None
            and science_target.forbids_eclipse() is True
        ):
            eclipse = science_target.eclipse_violation(start, end)
            if eclipse is not None:
                return eclipse, "science_eclipse", "observing policy"
        times = self._ephem_utimes()
        first = max(0, bisect_right(times, start) - 1)
        last = min(len(times), bisect_left(times, end) + 1)
        for time in times[first:last]:
            violation = (
                self._constraint_name_for_science_attitude(*attitude, time)
                if mode == ACSMode.SCIENCE and target is None
                else self._attitude_constraint_name_for_attitude(
                    *attitude, time, mode, target=target
                )
            )
            if violation is not None:
                if violation[0] == "science_eclipse" and not start <= time < end:
                    continue
                return time, *violation
        return None

    def _terminate_ppt(
        self,
        utime: float,
        reason: str,
        mark_done: bool = False,
        *,
        interrupted: bool = False,
    ) -> None:
        """Terminate the current PPT.

        Parameters
        ----------
        utime : float
            Current time
        reason : str
            Reason for termination (for logging)
        mark_done : bool
            Whether to mark the PPT as done
        interrupted : bool
            Whether the observation is cut short rather than finished: the
            interruption is recorded on the target, which is revisited for
            what remains, and the cut entry stays in the plan.
        """
        assert self.ppt is not None
        if (
            self._committed_too is not None
            and self._committed_too.interrupted is self.ppt
        ):
            self._committed_too = None
        self.log.log_event(
            utime=utime,
            event_type="OBSERVATION",
            description=reason,
            obsid=self.ppt.obsid,
            acs_mode=self.acs.acsmode,
        )
        if self._sequence is not None and not self._sequence.advancing:
            self._cut_sequence(utime)

        # Update plan timeline with actual end time
        if len(self.plan) > 0:
            self._close_last_plan_entry(utime)

        if interrupted:
            self.ppt.record_interruption(utime)
            self._log_cut_visit(utime)
        else:
            self.ppt.end_visit_attempt()
        if mark_done:
            self.ppt.done = True

        self.ppt = None
        self.acs.end_science_observation(utime)
        # Do NOT clear last_slew here. The spacecraft is physically still pointing
        # at the science target; clearing last_slew would cause pointing() to call
        # roll optimization and jump the roll on the next tick. Roll stays locked to
        # last_slew.endroll until the next executed slew replaces last_slew.

    def _log_cut_visit(self, utime: float) -> None:
        """Say what becomes of a visit cut short: taken again while its
        window is open, else missed."""
        assert self.ppt is not None
        request = self._request_of(self.ppt)
        if not request.visit_windows:
            return
        # Keep the visit identity; the flown visit may pass the next window.
        index = self.ppt.visit
        if index is None or request.visit_complete(index):
            return
        deadline = request.visit_windows[index].deadline
        self.log.log_event(
            utime=utime,
            event_type="OBSERVATION",
            description=(
                f"Visit {index + 1} of {request.name} cut short: "
                + (
                    f"taken again whole while its window is open, until "
                    f"{unixtime2date(deadline)}"
                    if utime <= deadline
                    else "its window has closed, so it is missed"
                )
            ),
            obsid=request.obsid,
            acs_mode=self.acs.acsmode,
        )

    def _get_constraint_name(
        self,
        ra: float,
        dec: float,
        utime: float,
        roll: float | None = None,
        mode: int | None = None,
    ) -> str:
        """Determine which constraint is violated.

        Check order matches Constraint.in_constraint() so that when multiple
        constraints are simultaneously active the reported name is consistent
        with the one that actually triggered termination.
        """
        return (
            all_attitude_constraint_name(
                self.constraint,
                ra,
                dec,
                utime,
                target_roll=roll,
                acs_mode=mode,
            )
            or "Unknown"
        )

    def _simulation_end_deadline(self) -> float:
        """Return the Unix timestamp for the end of the simulation."""
        return self.uend if self.uend > 0.0 else self.end.timestamp()

    def _current_ppt_visibility_deadline(
        self, slew_end: float, target: Pointing | None = None
    ) -> float | None:
        """Calculate the end of the current PPT visibility window, if any, after the slew ends."""
        ppt = target or self.ppt
        assert ppt is not None
        if not ppt.windows:
            return None
        for window in ppt.windows:
            if window[0] <= slew_end <= window[1]:
                return window[1]
        return slew_end

    def _pending_attitude_violation(self, now: float, end: float) -> float | None:
        """Validate pending motion as SLEWING and its subsequent hold as IDLE."""
        executor = self.acs._executor
        trajectory = executor._trajectory if executor is not None else None
        stop = self.acs.science_stop_state(now)
        if isinstance(stop, AttitudeState) and executor is not None:
            # Check the brake that ends this observation before the replacement.
            trajectory = AttitudeTrajectory.braking(
                executor.predict(now), self.config.spacecraft_bus.attitude_control
            )

        def attitude_at(time: float) -> tuple[float, float, float]:
            if isinstance(stop, AttitudeState):
                return (
                    trajectory.state(time).attitude
                    if trajectory is not None
                    else stop.attitude
                )
            return self.acs.predicted_attitude(time)

        hold_start = max(
            now,
            trajectory.end
            if trajectory is not None
            else self._ppt_slew_execution_time(now),
        )
        motion_end = min(end, hold_start)
        if trajectory is not None and motion_end > now:
            step = (
                executor.momentum.step
                if executor is not None and executor.momentum is not None
                else self.step_size
            )
            times = sorted(
                set(
                    np.linspace(
                        now, motion_end, max(1, ceil((motion_end - now) / step)) + 1
                    )
                )
                | {t for t in trajectory.boundaries if now <= t < motion_end}
            )
            for time in times:
                if time >= hold_start:
                    break
                if (
                    self._attitude_constraint_name_for_attitude(
                        *attitude_at(float(time)),
                        float(time),
                        ACSMode.SLEWING,
                    )
                    is not None
                ):
                    return float(time)
        if hold_start > end:
            return None
        attitude = attitude_at(end)
        if self._idle_safety is not None:
            violation = self._idle_safety.first_violation(attitude, hold_start)
            return violation if violation - self._idle_safety.step < end else None
        violation_details = self._check_attitude_hold_window(
            hold_start, end, attitude, ACSMode.IDLE
        )
        return violation_details[0] if violation_details is not None else None

    def _slew_attitude_constraint_violation(
        self, slew: Slew, mode: ACSMode
    ) -> tuple[float, str, str] | None:
        """Return first scoped violation along a planned slew path, if any."""
        if slew.slewtime <= 0:
            return None

        times = self._ephem_utimes()
        if slew._momentum_trajectory is not None:
            budget = self.acs.momentum_budget
            assert budget is not None
            times = sorted(
                set(times)
                | set(
                    np.linspace(
                        slew.slewstart,
                        slew.slewend,
                        max(1, ceil(slew.slewtime / budget.step)) + 1,
                    )
                )
                | set(slew._momentum_trajectory.boundaries)
            )
        for sample_utime in times:
            if sample_utime < slew.slewstart:
                continue
            if sample_utime >= slew.slewend:
                break

            sample_ra, sample_dec, sample_roll = slew.attitude(sample_utime)
            violation = self._attitude_constraint_name_for_attitude(
                float(sample_ra),
                float(sample_dec),
                float(sample_roll),
                sample_utime,
                mode,
                target=slew.at if isinstance(slew.at, Pointing) else None,
            )
            if violation is not None:
                constraint_name, scope_label = violation
                return sample_utime, constraint_name, scope_label

        return None

    def _next_pass_science_deadline(
        self,
        slew_end: float,
        *,
        target_roll: float,
        target: Pointing | None = None,
        earlier_deadline: float | None = None,
    ) -> float | None:
        """Return the ingress deadline, unless another deadline provably wins."""
        ppt = target or self.ppt
        assert ppt is not None
        next_pass = self.acs.passrequests.next_pass(slew_end)
        if next_pass is None:
            return None

        if earlier_deadline is not None:
            assert next_pass.config is not None
            assert next_pass.ephem is not None
            acs_config = next_pass.config.spacecraft_bus.attitude_control
            if acs_config.slew_algorithm == SlewAlgorithm.QUATERNION:
                try:
                    duration_bound = Slew.duration_upper_bound(acs_config)
                except ValueError:
                    # An unavailable bound must not change the full path's behavior.
                    pass
                else:
                    # Keep equality on the full path to preserve deadline-reason ties.
                    earliest_ingress = (
                        next_pass.begin
                        - duration_bound
                        - pass_slew_trigger_buffer(next_pass.ephem.step_size)
                    )
                    if earliest_ingress > earlier_deadline:
                        return None

        ppt_is_plan_entry = issubclass(type(ppt), PlanEntry)
        spacecraft_attitude = (
            ppt.spacecraft_attitude
            if ppt_is_plan_entry and ppt.spacecraft_attitude is not None
            else (ppt.ra, ppt.dec, target_roll)
        )
        return min(
            (
                deadline
                for _, deadline in next_pass.tracking_profile_slew_deadlines(
                    slew_end, *spacecraft_attitude, for_admission=True
                )
            ),
            default=None,
        )

    @staticmethod
    def _ephem_timestamp_to_utime(
        timestamp: _HasTimestampMethod | np.datetime64,
    ) -> float:
        """Convert an ephemeris timestamp entry to a Unix timestamp."""
        if hasattr(timestamp, "timestamp"):
            return float(timestamp.timestamp())
        return float(timestamp)

    def _ephem_utimes(self) -> list[float]:
        """Return the ephemeris timestamps converted to Unix time, caching the result."""
        timestamps = self.ephem.timestamp
        if (
            self._ephem_utime_cache is None
            or self._ephem_utime_cache_source is not timestamps
            or len(self._ephem_utime_cache) != len(timestamps)
        ):
            self._ephem_utime_cache = [
                self._ephem_timestamp_to_utime(ts) for ts in timestamps
            ]
            self._ephem_utime_cache_source = timestamps
        return self._ephem_utime_cache

    def _next_charge_science_deadline(self, current_time: float) -> float | None:
        """Return when pending battery recharge can next preempt science."""
        if not self.battery.battery_alert or self.charging_ppt is not None:
            return None

        timestamps = self._ephem_utimes()
        index = bisect_left(timestamps, current_time)
        if index >= len(timestamps):
            index = len(timestamps) - 1

        constraint_time = timestamps[index]
        if not self.constraint.in_eclipse(ra=0, dec=0, time=constraint_time):
            return constraint_time

        for next_index in range(index + 1, len(timestamps)):
            utime = timestamps[next_index]
            if not self.constraint.in_eclipse(ra=0, dec=0, time=utime):
                return utime
        return None

    def _science_deadline_inputs(self, current_time: float) -> _ScienceDeadlineInputs:
        """Calculate deadline inputs that are stable during one queue fetch."""
        openings = getattr(self.queue, "request_openings", None)
        requests = openings(current_time) if callable(openings) else None
        return _ScienceDeadlineInputs(
            simulation_end=self._simulation_end_deadline(),
            charge_deadline=self._next_charge_science_deadline(current_time),
            # A test double's queue has no requests.
            request_openings=requests if isinstance(requests, list) else [],
        )

    def _next_science_deadline(
        self,
        slew_end: float,
        current_time: float,
        *,
        target_roll: float,
        target: Pointing | None = None,
        deadline_inputs: _ScienceDeadlineInputs | None = None,
    ) -> tuple[float, str]:
        """Determine the next science deadline after the slew ends, which could
        be the end of the current visibility window, the next pass, the time a
        request ranked above the target must start, or the end of the
        simulation."""
        if deadline_inputs is None:
            deadline_inputs = self._science_deadline_inputs(current_time)

        deadlines: list[tuple[float, str]] = [
            (deadline_inputs.simulation_end, "simulation end")
        ]
        # The next activity from now, not from the slew's end: a slew that
        # would cross the activity's start leaves no collection before it, so
        # the candidate is passed over rather than flown into the block.
        candidate = target or self.ppt
        activity_begin = self._next_activity_begin(
            current_time,
            protected_visit=self._sequence is not None
            or getattr(candidate, "sequence", None) is not None,
        )
        if activity_begin is not None:
            deadlines.append((activity_begin, "scheduled activity"))

        if candidate is not None and deadline_inputs.request_openings:
            # End for a higher-ranked start, or a lower one it can wait for (not mid-sequence).
            visit_under_way = (
                self._sequence is not None
                and candidate.obsid == self._sequence.parent.obsid
            )
            cut = self.queue.request_cut(
                candidate,
                deadline_inputs.request_openings,
                deadline_inputs.simulation_end,
                yield_to_lower=not visit_under_way,
            )
            if cut is not None:
                deadlines.append((cut[0], f"request {cut[1]} must start"))

        visibility_end = self._current_ppt_visibility_deadline(slew_end, target=target)
        if visibility_end is not None:
            deadlines.append((visibility_end, "visibility window"))

        earlier_deadline = min(deadline for deadline, _ in deadlines)
        if deadline_inputs.charge_deadline is not None:
            earlier_deadline = min(earlier_deadline, deadline_inputs.charge_deadline)

        pass_deadline = self._next_pass_science_deadline(
            slew_end,
            target=target,
            target_roll=target_roll,
            earlier_deadline=earlier_deadline,
        )
        if pass_deadline is not None:
            deadlines.append((pass_deadline, "pass"))

        if deadline_inputs.charge_deadline is not None:
            deadlines.append((deadline_inputs.charge_deadline, "charge opportunity"))

        if self._idle_safety is not None:
            ppt = target or self.ppt
            assert ppt is not None
            attitude = (
                ppt.spacecraft_attitude
                if issubclass(type(ppt), PlanEntry)
                and ppt.spacecraft_attitude is not None
                else (ppt.ra, ppt.dec, target_roll)
            )
            deadlines.append(
                (
                    self._idle_safety.departure_deadline(attitude, slew_end),
                    "safe-IDLE escape reserve",
                )
            )

        return min(deadlines, key=lambda item: item[0])

    def _ppt_slew_execution_time(self, utime: float) -> float:
        """Return when a new slew can execute, waiting for an in-progress slew to finish."""
        state = self.acs.science_stop_state(utime)
        if isinstance(state, AttitudeState):
            return state.utime
        if self.acs.last_slew is not None and self.acs.last_slew.is_slewing(utime):
            return self.acs.last_slew.slewstart + self.acs.last_slew.slewtime
        # A moving target being tracked is braked when its observation ends,
        # so a slew away from it can start once that brake is over. A test
        # double's ACS has only its motion's rest time.
        ready = getattr(self.acs, "handoff_ready_time", None)
        time = ready(utime) if callable(ready) else None
        if isinstance(time, (int, float)) and not isinstance(time, bool):
            return float(time)
        return self.acs.motion_ready_time(utime)

    @staticmethod
    def _target_body_attitude(
        target: Pointing, instrument_roll: float | None = None
    ) -> tuple[float, float, float]:
        """Resolve a science target into physical body coordinates."""
        if issubclass(type(target), PlanEntry):
            return target.target_body_attitude(instrument_roll)
        roll = target.roll if instrument_roll is None else instrument_roll
        if not isinstance(roll, (int, float, np.floating)):
            roll = 0.0
        return float(target.ra), float(target.dec), float(roll)

    def _new_ppt_slew(self, target: Pointing, utime: float) -> Slew:
        """Build a new, not-yet-timed Slew object targeting a Pointing."""
        slew = Slew(config=self.config)
        slew.ephem = self.acs.ephem
        slew.slewrequest = utime
        body_attitude = self._target_body_attitude(target)
        slew.endra, slew.enddec, slew.endroll = body_attitude
        slew.obstype = ObsType.PPT
        slew.obsid = target.obsid
        slew.at = target
        # The fraction the entry carries, if any. (A test double has no number.)
        fraction = getattr(target, "slew_rate_fraction", 1.0)
        if isinstance(fraction, (int, float)):
            slew.rate_fraction = float(fraction)
        return slew

    def _complete_ppt_slew(
        self,
        slew: Slew,
        target: Pointing,
        utime: float,
        execution_time: float,
        *,
        instrument_roll: float | None = None,
        optimum: float | None = None,
    ) -> None:
        """Fill in a PPT slew's start attitude, end roll, and computed slew
        time. ``optimum`` is the power-optimal roll to take as given, for a
        sequence step holding the roll of the step before."""
        slew.slewstart = execution_time
        slew.startra, slew.startdec, slew.startroll = (
            self._expected_slew_start_attitude(utime, execution_time)
        )
        if getattr(target, "moves", False) is True:
            target.point_at(execution_time)
        if instrument_roll is None:
            instrument_roll = self._ppt_optimum_roll(target, execution_time, optimum)
        self._point_moving_target(
            target,
            execution_time,
            (slew.startra, slew.startdec, slew.startroll),
            limits=slew.motion_limits,
            instrument_roll=instrument_roll,
        )
        slew.endra, slew.enddec, slew.endroll = self._target_body_attitude(
            target, instrument_roll
        )
        telescope = (
            target.science_telescope() if issubclass(type(target), PlanEntry) else None
        )
        slew.instrument_name = (
            target.science_instrument_name()
            if issubclass(type(target), PlanEntry)
            else None
        )
        slew.instrument_roll = instrument_roll
        if telescope is not None and not telescope.mounting.is_identity:
            target.roll = instrument_roll
            target.spacecraft_attitude = (
                slew.endra,
                slew.enddec,
                slew.endroll,
            )
        slew.calc_slewtime()

    def _ppt_optimum_roll(
        self, target: Pointing, execution_time: float, optimum: float | None = None
    ) -> float:
        """The roll a target is observed at, at ``execution_time``: the
        power-optimal roll, cached, or the roll the target asks for (see
        :meth:`Pointing.requested_roll`); the optimum where an absolute roll
        is beyond the ACS limit, which :meth:`_roll_allowed` rejects. A given
        ``optimum`` stands in for the power-optimal roll now."""
        if optimum is None:
            optimum = self._power_optimal_roll(target, execution_time)
        if not isinstance(target, Pointing):
            # A test double has no roll request.
            return optimum
        roll = target.requested_roll(
            optimum,
            self.config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg,
        )
        return optimum if roll is None else float(roll)

    def _roll_allowed(self, target: Pointing, execution_time: float) -> bool:
        """Whether the roll ``target`` asks for is within the ACS limit of the
        power-optimal roll at ``execution_time``; True without a request."""
        if not isinstance(target, Pointing):
            return True
        limit = self.config.spacecraft_bus.attitude_control.max_roll_from_optimum_deg
        return (
            target.requested_roll(
                self._power_optimal_roll(target, execution_time), limit
            )
            is not None
        )

    def _power_optimal_roll(self, target: Pointing, execution_time: float) -> float:
        """Return the optimum roll for a target at the given time, caching the result."""
        telescope = (
            target.science_telescope() if issubclass(type(target), PlanEntry) else None
        )
        constraint = observing_constraint_of(target, self.config.constraint)
        key = (
            float(target.ra),
            float(target.dec),
            float(execution_time),
            id(self.acs.ephem),
            id(self.config.solar_panel),
            id(constraint),
            id(telescope),
            self.acs.solar_array_drive_state.revision,
        )
        cached = self._ppt_optimum_roll_cache.get(key)
        if cached is not None:
            return cached

        roll = (
            optimum_instrument_roll(
                target.ra,
                target.dec,
                execution_time,
                self.acs.ephem,
                telescope,
                self.config.solar_panel,
                constraint,
                drive_state=self.acs.solar_array_drive_state,
            )
            if telescope is not None
            else optimum_body_roll(
                target.ra,
                target.dec,
                execution_time,
                self.acs.ephem,
                self.config.solar_panel,
                constraint,
                drive_state=self.acs.solar_array_drive_state,
            )
        )
        self._ppt_optimum_roll_cache[key] = roll
        return roll

    def _estimate_ppt_slew(self, target: Pointing, utime: float) -> TargetSlewEstimate:
        """Estimate slew distance and time to a candidate target, for queue scoring."""
        execution_time = self._ppt_slew_execution_time(utime)
        startra, startdec, startroll = self._expected_slew_start_attitude(
            utime, execution_time
        )
        if getattr(target, "moves", False) is True:
            target.point_at(execution_time)
        endroll = self._ppt_optimum_roll(target, execution_time)
        self._point_moving_target(
            target,
            execution_time,
            (startra, startdec, startroll),
            instrument_roll=endroll,
        )
        endra, enddec, body_roll = self._target_body_attitude(target, endroll)
        slewdist, rotation_axis_body = quaternion_attitude_delta(
            startra,
            startdec,
            startroll,
            endra,
            enddec,
            body_roll,
        )
        attitude_control = self.config.spacecraft_bus.attitude_control
        slewtime = scheduled_slew_time(
            attitude_control.slew_time(slewdist, rotation_axis_body)
        )
        mounted_telescope = (
            issubclass(type(target), PlanEntry) and target.uses_mounted_attitude()
        )
        return TargetSlewEstimate(
            slewtime=float(slewtime),
            slewdist=slewdist,
            instrument_roll=endroll,
            spacecraft_attitude=(endra, enddec, body_roll)
            if mounted_telescope
            else None,
        )

    def _point_moving_target(
        self,
        target: Pointing,
        execution_time: float,
        start: tuple[float, float, float],
        *,
        limits: AttitudeControlSystem | None = None,
        instrument_roll: float | None = None,
    ) -> None:
        """Take a moving target's pointing where the slew to it ends: its
        position at the end of the slew from ``start`` at ``execution_time``,
        the slew timed to its position at the start and then once more to
        the position that gives. Nothing for a fixed target."""
        # A test double's target has no track to speak of.
        if getattr(target, "moves", False) is not True:
            return
        attitude_control = limits or self.config.spacecraft_bus.attitude_control
        arrival = execution_time
        for _ in range(2):
            target.point_at(arrival)
            endra, enddec, endroll = self._target_body_attitude(target, instrument_roll)
            distance, axis = quaternion_attitude_delta(*start, endra, enddec, endroll)
            arrival = execution_time + scheduled_slew_time(
                attitude_control.slew_time(distance, axis)
            )
        target.point_at(arrival)

    def _earliest_science_start(self, slew_end: float, ready_time: float) -> float:
        """Return when science collection can begin once the payload is ready.

        Mode is sampled on scheduler ticks. A tick taken while still slewing
        reports SLEWING (which outranks SAA) and credits collection from
        ``ready_time`` within that step. A tick at rest inside the SAA credits
        nothing for its step, so advance past every such tick.
        """
        saa = self.acs.saa
        if saa is None:
            return ready_time
        tick = (
            self.ustart
            + floor((ready_time - self.ustart) / self.step_size) * self.step_size
        )
        if tick < slew_end:
            return ready_time
        while tick < self.uend and saa.insaa(tick):
            tick += self.step_size
        return max(ready_time, tick)

    def _can_retry_without_current_ppt(self) -> bool:
        """Sanity check to see if we can retry fetching a new PPT without just
        returning the same one"""
        return len(self.queue.targets) > 1

    @staticmethod
    def _request_of(ppt: Pointing) -> Pointing:
        """The queue's own target ``ppt`` observes: itself, or the target a
        visit with a pointing of its own is one visit of."""
        # A test double's target has no parent.
        parent = getattr(ppt, "visit_parent", None)
        while isinstance(parent, Pointing):
            ppt = parent
            parent = ppt.visit_parent
        return ppt

    def _retry_fetch_without_current_ppt(
        self, utime: float, ra: float, dec: float
    ) -> None:
        """
        Retry fetching a new PPT without the current one, if possible. If
        the current PPT is the only one in the queue, mark PPT as unavailable.
        """
        rejected_ppt = self.ppt
        if self._sequence is not None and rejected_ppt is not None:
            # The step stands in for its sequence target: reject that.
            rejected_ppt = self._sequence.parent
            self._sequence = None
        if rejected_ppt is not None:
            rejected_ppt = self._request_of(rejected_ppt)
        if rejected_ppt is None or not self._can_retry_without_current_ppt():
            self.ppt = None
            self._ppt_unavailable = True
            return

        was_done = rejected_ppt.done
        rejected_ppt.done = True
        self.ppt = None

        if self._temporary_rejected_ppts is not None:
            self._temporary_rejected_ppts.append((rejected_ppt, was_done))
            self._retry_ppt_fetch_requested = True
            return

        try:
            self._fetch_new_ppt(utime, ra, dec)
        finally:
            rejected_ppt.done = was_done

    def _fetch_new_ppt(
        self, utime: float, ra: float, dec: float, *, enqueue_slew: bool = True
    ) -> Slew | None:
        """Admit a target, optionally without advancing ACS or commanding its slew."""
        # A just-issued charge/pass termination can replace tracking with a
        # braking arc. Commit that command before predicting a new slew's start.
        if enqueue_slew:
            pointing = self._process_due_acs_commands(utime)
            if pointing is not None:
                ra, dec = pointing[:2]
        self._temporary_rejected_ppts = []
        self._retry_ppt_fetch_requested = False
        try:
            while True:
                self._retry_ppt_fetch_requested = False
                slew = self._fetch_new_ppt_inner(
                    utime, ra, dec, enqueue_slew=enqueue_slew
                )
                if self._retry_ppt_fetch_requested:
                    continue
                if self.ppt is None:
                    # A sequence whose first step was not admitted never began.
                    self._sequence = None
                return slew
        finally:
            temporary_rejections = self._temporary_rejected_ppts or []
            for rejected_ppt, was_done in temporary_rejections:
                rejected_ppt.done = was_done
            self._temporary_rejected_ppts = None
            self._retry_ppt_fetch_requested = False

    def _recorder_room_gb(
        self, utime: float, ra: float, dec: float, roll: float
    ) -> float | dict[str, float] | None:
        """Gb the recorder can take now, under its planning limit, beyond
        the housekeeping to come; None without a limit.

        The recorder is carried through the rest of the run: housekeeping
        accrues for each whole step at the waiting rate (see
        :meth:`MissionConfig.housekeeping_while_waiting`), the slew into
        each contact, which ACS flies in ``PASS`` mode, at the ``PASS`` rate
        for the steps it is under way where that rate is higher, and each
        contact downlinks what its station's rate removes for its length,
        never below empty. The room is the most that can be added now,
        keeping the limit below rather than reached, with the volume under
        the limit at every contact's start and at the run's end: a contact
        too short or too slow to empty the recorder leaves what it does not
        remove to the next, and the housekeeping after it has to fit too.
        What the candidate's own slew and science generate beyond the
        waiting rate the queue counts against the room, as it does the
        science.
        Passes without spacecraft tracking use their usable link spans:
        there is no ingress slew, housekeeping stays at the waiting rate,
        and each span downlinks at its mean rate for its length.
        """
        if isinstance(self.config.data_storage, DataStorage):
            rooms = {
                name: self._store_room_gb(view, utime, ra, dec, roll)
                for name, view in self.config.recorder_views().items()
            }
            return {
                name: room for name, room in rooms.items() if room is not None
            } or None
        return self._store_room_gb(self.config, utime, ra, dec, roll)

    def _store_room_gb(
        self,
        config: MissionConfig | RecorderView,
        utime: float,
        ra: float,
        dec: float,
        roll: float,
    ) -> float | None:
        limit = config.recorder.planning_limit_gb
        # A test double's recorder has no number for a limit.
        if not isinstance(limit, (int, float)):
            return None
        step = float(self.step_size)
        # A preview of admission at a later time starts from the volume
        # projected to then (see _preview_too_admission).
        projected = getattr(self, "_recorder_volume_projected_gb", None)
        if isinstance(projected, Mapping) and isinstance(config, RecorderView):
            projected = projected[config.name]
        volume_now = (
            float(projected)
            if isinstance(projected, (int, float))
            else float(config.recorder.current_volume_gb)
        )
        # Each contact to come: when it begins and ends, the pass whose slew
        # ACS flies into it (None for a span of coverage) and what it
        # downlinks for its length.
        contacts: list[tuple[float, float, Pass | None, float]]
        if self.coverage is not None:
            contacts = [
                (
                    float(span.begin),
                    float(span.end),
                    None,
                    span.rate_mbps * (span.end - span.begin) / 1000.0,
                )
                for span in (
                    self.coverage.recorder_spans(config, utime, self.uend)
                    if isinstance(config, RecorderView)
                    else self.coverage.spans(utime, self.uend)
                )
            ]
        else:
            passes = sorted(
                (
                    p
                    for p in self.acs.passrequests.passes or []
                    if utime < float(p.begin) < self.uend
                ),
                key=lambda p: float(p.begin),
            )
            contacts = [
                (
                    float(p.begin),
                    min(float(p.begin) + float(p.length), self.uend),
                    p,
                    contact_downlink_gb(
                        config,
                        p.station,
                        min(float(p.begin) + float(p.length), self.uend)
                        - float(p.begin),
                    ),
                )
                for p in passes
            ]

        def highest(extra: float) -> float:
            """The most the recorder holds from now to the run's end with
            ``extra`` Gb added now."""
            volume = volume_now + extra
            worst = volume
            cursor = utime
            for begin, end, gspass, downlink in contacts:
                span = whole_steps(begin - cursor, step)
                volume += config.housekeeping_while_waiting(span)
                if gspass is not None:
                    ingress = min(
                        span,
                        whole_steps(
                            self._pass_ingress_seconds(gspass, cursor, ra, dec, roll),
                            step,
                        ),
                    )
                    # The ingress is an upper bound: a PASS rate below the
                    # waiting rate is not credited with a saving over it.
                    volume += max(
                        0.0,
                        max(
                            config.housekeeping_generated(ingress, mode=mode)
                            # Off a parked attitude it is flown in SLEWING.
                            for mode in (ACSMode.PASS, ACSMode.SLEWING)
                        )
                        - config.housekeeping_while_waiting(ingress),
                    )
                worst = max(worst, volume)
                contact = whole_steps(end - begin, step)
                during = config.housekeeping_while_waiting(contact)
                if gspass is not None:
                    during = max(
                        during,
                        config.housekeeping_generated(contact, mode=ACSMode.PASS),
                    )
                volume += during
                volume = max(0.0, volume - downlink)
                cursor = end
            volume += config.housekeeping_while_waiting(
                whole_steps(self.uend - cursor, step)
            )
            return max(worst, volume)

        headroom = limit - RECORDER_ROOM_TOLERANCE_GB
        base = highest(0.0)
        if base > headroom:
            # Not even the housekeeping to come fits: no science does.
            return headroom - base
        # The most that fits is where the highest volume meets the headroom;
        # the highest volume grows with what is added, so it is bisected.
        low, high = 0.0, max(0.0, headroom - volume_now)
        for _ in range(_ROOM_BISECTIONS):
            middle = (low + high) / 2.0
            if highest(middle) <= headroom:
                low = middle
            else:
                high = middle
        return low

    def _pass_ingress_seconds(
        self, gspass: Pass, utime: float, ra: float, dec: float, roll: float
    ) -> float:
        """How long ACS would be in ``PASS`` mode before the contact
        ``gspass``: from when the slew into it is due, with its trigger
        buffer, to the contact. The slew is bounded as admission bounds it,
        whatever attitude it turns out to be flown from; where the
        configured algorithm has no bound, it is the slew from the attitude
        given at ``utime``. 0 where the pass cannot say when its slew is due.
        Whether it will be flown off a parked attitude instead, in
        ``SLEWING`` (see :meth:`_parked_pass_ingress`), is not known yet.
        """
        step = float(self.step_size)
        try:
            bound: float | None = float(
                Slew.duration_upper_bound(self.config.spacecraft_bus.attitude_control)
            )
        except (ValueError, TypeError):
            bound = None
        if bound is not None:
            due = float(gspass.begin) - bound - pass_slew_trigger_buffer(step)
        else:
            try:
                earliest = min(
                    (
                        deadline
                        for _, deadline in gspass.tracking_profile_slew_deadlines(
                            utime, ra, dec, roll
                        )
                    ),
                    default=None,
                )
            except (AssertionError, ValueError, TypeError):
                return 0.0
            if earliest is None:
                return 0.0
            due = float(earliest)
        return max(0.0, float(gspass.begin) - max(due, utime))

    def _command_ppt_slew(self, utime: float, slew: Slew) -> None:
        """Command the slew to the observation just admitted as ``ppt``."""
        assert self.ppt is not None
        self.acs.slew_dists.append(slew.slewdist)
        self.log.log_event(
            utime=utime,
            event_type="QUEUE",
            description=f"Fetched PPT: {self.ppt}",
            obsid=self.ppt.obsid,
            acs_mode=self.acs.acsmode,
        )
        command = ACSCommand(
            command_type=ACSCommandType.SLEW_TO_TARGET,
            execution_time=slew.slewstart,
            slew=slew,
        )
        self.acs.enqueue_command(command)
        self._ppt_unavailable = False

    def _observation_request(
        self,
        target: Pointing,
        utime: float,
        recorder_room: float | Mapping[str, float] | None,
        *,
        ready_time: float | None = None,
    ) -> _ObservationRequest | None:
        """Resolve shared visibility, waiting, roll feasibility and visit limits."""
        requested = min(
            target.ss_max,
            target.exptime if target.exptime is not None else target.ss_max,
        )
        budget_left = self.queue.science_budget_left(target)
        if isinstance(budget_left, (int, float)):
            requested = min(requested, float(budget_left))
        limit = getattr(target, "collection_limit", None)
        if isinstance(limit, (int, float)):
            requested = min(requested, float(limit))
        if requested < snapshot_min_seconds(target):
            return None
        # Check if target is visible
        visstart = target.next_vis(utime)
        if not visstart:
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                description="Slew rejected - target not visible",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            return None

        # Calculate slew timing
        hold_start = (
            self._ppt_slew_execution_time(utime) if ready_time is None else ready_time
        )
        execution_time = hold_start

        # Wait for current slew to finish if in progress
        if execution_time > utime:
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                description=f"Slewing - delaying next slew until {unixtime2date(execution_time)}",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )

        # Wait for target visibility if constrained
        if visstart and visstart > execution_time:
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                description=f"Slew delayed by {visstart - execution_time:.1f}s",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            execution_time = visstart

        # Commands execute only on scheduler ticks. Validate the same epoch
        # that ACS will execute, including any hold after an active slew.
        execution_time = (
            utime + ceil((execution_time - utime) / self.step_size) * self.step_size
        )
        if execution_time >= self._simulation_end_deadline():
            return None
        if self._pending_attitude_violation(utime, execution_time) is not None:
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
                description="Slew rejected - unsafe pending motion or idle wait",
            )
            return None

        # When ignore_roll=True, verify that a valid roll exists before slewing.
        # Roll optimization falls back to the unconstrained solar roll when
        # roll_range() is empty (no roll satisfies all constraints), which
        # would put star trackers into a constraint zone.  Skip the target
        # instead so a better one can be selected.
        mounted_telescope = (
            issubclass(type(target), PlanEntry) and target.uses_mounted_attitude()
        )
        if self.config.constraint.ignore_roll and not mounted_telescope:
            _constraint_obj = observing_constraint_of(
                target, self.config.constraint
            ).constraint
            if _constraint_obj is not None:
                # Snap to the nearest ephemeris timestamp — roll_range() requires
                # an exact match and execution_time may be between grid points.
                _snapped_dt = self.acs.ephem.timestamp[
                    self.acs.ephem.index(dtutcfromtimestamp(execution_time))
                ]
                _valid_ranges = _constraint_obj.roll_range(
                    time=_snapped_dt,
                    ephemeris=self.acs.ephem,
                    target_ra=target.ra,
                    target_dec=target.dec,
                )
                if not _valid_ranges:
                    self.log.log_event(
                        utime=utime,
                        event_type="QUEUE",
                        description=f"Target {target.obsid} skipped — no valid roll satisfies all constraints at this time",
                        obsid=target.obsid,
                        acs_mode=self.acs.acsmode,
                    )
                    return None

        if not self._roll_allowed(target, execution_time):
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=(
                    f"Target {target.obsid} skipped - its roll is beyond the "
                    "ACS limit from the power-optimal roll now"
                ),
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            return None

        return _ObservationRequest(
            start=execution_time, requested=requested, recorder_room=recorder_room
        )

    def _validate_ppt_slew(
        self, target: Pointing, slew: Slew, utime: float, request: _ObservationRequest
    ) -> _ScienceWindow | None:
        """Apply the common geometry, pass, deadline and recorder admission checks.

        Updates only the supplied candidate and returns its latest physical hold
        boundary. Queue policy handles every rejection outside this validator.
        """
        # Queue selection checks the deadline against an estimated slew;
        # enforce it again against the slew that will actually execute,
        # and the time science is actually available (e.g. after SAA exit).
        slew_end = slew.slewend
        collection_start = self._earliest_science_start(
            slew_end,
            slew_end + self._ppt_timing(target).setup_seconds,
        )
        deadline = self._ppt_deadline(target)
        if deadline is not None and collection_start > deadline:
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=(
                    f"Target {target.obsid} skipped - collection would start "
                    f"{collection_start - deadline:.0f}s after its deadline"
                ),
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            return None

        violation = self._slew_attitude_constraint_violation(slew, ACSMode.SLEWING)
        if violation is not None:
            violation_time, constraint_name, scope_label = violation
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description=(
                    f"Target {target.obsid} skipped - slew path violates "
                    f"{constraint_name} ({scope_label}) at "
                    f"{unixtime2date(violation_time)}"
                ),
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            return None

        # Verify slew won't overlap with a pass - check both start and end
        slew_end = slew.slewend
        if self.acs.passrequests.current_pass(slew.slewstart) is not None:
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                description="Slew rejected - execution time falls during a pass",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            return None
        if self.acs.passrequests.current_pass(slew_end) is not None:
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                description="Slew rejected - would complete during a pass",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
            )
            return None

        if any(
            p.begin <= slew.slewend and p.end >= slew.slewstart
            for p in self.acs.passrequests.passes
        ):
            self.log.log_event(
                utime=utime,
                event_type="SLEW",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
                description="Slew rejected - would overlap a pass",
            )
            return None

        timing = self._ppt_timing(target)
        deadline, reason = self._next_science_deadline(
            slew_end, current_time=utime, target_roll=slew.endroll, target=target
        )
        available = deadline - collection_start - timing.post_collection_seconds
        if available < snapshot_min_seconds(target):
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                obsid=target.obsid,
                acs_mode=self.acs.acsmode,
                description=(
                    f"Target {target.obsid} rejected - only {available:.0f}s "
                    f"available before {reason} (need {snapshot_min_seconds(target):.0f}s)"
                ),
            )
            return None
        proposed_end = min(
            deadline,
            collection_start + timing.post_collection_seconds + request.requested,
        )
        violation = self._check_locked_roll_window(
            slew_end,
            min(
                deadline,
                utime + ceil((proposed_end - utime) / self.step_size) * self.step_size,
            ),
            (slew.endra, slew.enddec, slew.endroll),
            target=target,
        )
        if violation is not None:
            violation_time, constraint_name, scope_label = violation
            deadline = min(deadline, violation_time - self.step_size)
            if (
                deadline
                < collection_start
                + snapshot_min_seconds(target)
                + timing.post_collection_seconds
            ):
                self.log.log_event(
                    utime=utime,
                    event_type="QUEUE",
                    obsid=target.obsid,
                    acs_mode=self.acs.acsmode,
                    description=(
                        f"Target {target.obsid} skipped — locked roll {slew.endroll:.1f}° "
                        f"violates {constraint_name} ({scope_label}) within minimum "
                        f"observation window (at t+{violation_time - slew_end:.0f}s)"
                    ),
                )
                return None
        self._apply_slew_metadata(target, slew, update_end=True)
        remaining = request.requested
        within = getattr(self.queue, "collection_within", None)
        if callable(within) and request.recorder_room is not None:
            fits = float(within(target, request.recorder_room))
            if fits < remaining:
                remaining = max(0.0, floor(fits))
        target.end = min(
            deadline, collection_start + timing.post_collection_seconds + remaining
        )
        if self.coverage is not None and self._antenna_repoints(target) == "forbidden":
            # The observation ends before the antenna next moves.
            cut = self.coverage.next_repoint_cut(collection_start)
            if cut is not None:
                target.end = min(target.end, cut[0] + timing.post_collection_seconds)
        target.set_collection_window(timing)
        target.collection_begin = min(target.end, collection_start)
        target.collection_end = max(
            target.collection_begin, target.end - timing.post_collection_seconds
        )
        if target.collection_end - target.collection_begin < snapshot_min_seconds(
            target
        ):
            return None
        return _ScienceWindow(
            deadline=deadline, requested=remaining, collection_begin=collection_start
        )

    def _fetch_new_ppt_inner(
        self, utime: float, ra: float, dec: float, *, enqueue_slew: bool = True
    ) -> Slew | None:
        """Fetch one candidate PPT from the queue, validate it, and enqueue its slew.

        May request a retry (via `_retry_fetch_without_current_ppt`) if the
        candidate is rejected; `_fetch_new_ppt` loops this until a target is
        accepted or none remain.
        """
        if self.battery.below_minimum_charge_level:
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description="Deferring PPT fetch - battery below minimum charge level",
                acs_mode=self.acs.acsmode,
            )
            self._ppt_unavailable = None
            return None

        # Don't issue science slews during an active pass - this prevents the
        # teleportation bug where a slew is issued with start position from the
        # pass tracking, but the spacecraft continues following the pass instead.
        # When the pass ends, the stale slew would report incorrect positions.
        current_pass = self.acs.passrequests.current_pass(utime)
        if current_pass is not None:
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description="Deferring PPT fetch - pass in progress",
                acs_mode=self.acs.acsmode,
            )
            self._ppt_unavailable = None
            return None

        self.log.log_event(
            utime=utime,
            event_type="QUEUE",
            description=f"Fetching new PPT from Queue (last RA/Dec {ra:.2f}/{dec:.2f})",
            acs_mode=self.acs.acsmode,
        )

        # Fetch the next PPT from the queue based on current pointing and time.
        # These deadline inputs are target-independent for one queue fetch, but
        # build them lazily so unscored queue modes do not pay for them.
        deadline_inputs: _ScienceDeadlineInputs | None = None

        def collection_deadline(target: Pointing, slew_end: float) -> float:
            """Return the next science deadline for a candidate target, for queue scoring."""
            nonlocal deadline_inputs
            if deadline_inputs is None:
                deadline_inputs = self._science_deadline_inputs(utime)
            target_roll = self._ppt_optimum_roll(
                target,
                self._ppt_slew_execution_time(utime),
            )
            body_attitude = self._target_body_attitude(target, target_roll)
            body_roll = body_attitude[2]
            if issubclass(type(target), PlanEntry) and target.uses_mounted_attitude():
                target.spacecraft_attitude = body_attitude
            else:
                target.spacecraft_attitude = None
            # The cached inputs cover only fetch-wide pieces; each callback
            # still evaluates target-specific visibility and pass deadlines.
            return self._next_science_deadline(
                slew_end,
                current_time=utime,
                target=target,
                target_roll=body_roll,
                deadline_inputs=deadline_inputs,
            )[0]

        recorder_room = self._recorder_room_gb(utime, ra, dec, self.acs.roll)
        self.ppt = self.queue.get(
            ra,
            dec,
            utime,
            collection_deadline=collection_deadline,
            slew_estimator=lambda target: self._estimate_ppt_slew(target, utime),
            roll=self.acs.roll,
            recorder_room_gb=recorder_room,
        )
        if self.ppt is not None and isinstance(
            getattr(self.ppt, "sequence", None), ObservationSequence
        ):
            # A sequence target is observed step by step: its first step is
            # the observation admitted now, the rest follow it directly.
            self.ppt = self._begin_sequence(self.ppt, utime)

        if self.ppt is not None:
            request = self._observation_request(self.ppt, utime, recorder_room)
            if request is None:
                self._retry_fetch_without_current_ppt(utime, ra, dec)
                return None
            if (
                self.config.spacecraft_bus.attitude_control.stored_momentum.capacity_enabled
                is True
            ):
                admitted = MomentumObservationPlanner(self).observation(
                    self.ppt, utime, request=request
                )
                if admitted is None:
                    self.log.log_event(
                        utime=utime,
                        event_type="QUEUE",
                        obsid=self.ppt.obsid,
                        acs_mode=self.acs.acsmode,
                        description="Target rejected: no momentum- and geometry-valid observation with recovery",
                    )
                    self._retry_fetch_without_current_ppt(utime, ra, dec)
                    return None
                slew = admitted.slew
                self.ppt.end = admitted.end
                self._apply_slew_metadata(self.ppt, slew)
                self._momentum_recovery = admitted.recovery
            else:
                slew = self._new_ppt_slew(self.ppt, utime)
                self._complete_ppt_slew(slew, self.ppt, utime, request.start)
                if not self._cap_slew_momentum(utime, ra, dec, slew):
                    return None
                if self._validate_ppt_slew(self.ppt, slew, utime, request) is None:
                    self._retry_fetch_without_current_ppt(utime, ra, dec)
                    return None
                if not self._within_momentum(utime, ra, dec, slew):
                    return None
            if not self._sequence_fits_window(slew):
                self.log.log_event(
                    utime=utime,
                    event_type="QUEUE",
                    obsid=self.ppt.obsid,
                    description="Protected visit rejected: the whole visit does not fit the available observing window",
                    acs_mode=self.acs.acsmode,
                )
                self._retry_fetch_without_current_ppt(utime, ra, dec)
                return None
            if self._sequence is not None:
                self._sequence.optimum = self._power_optimal_roll(
                    self.ppt, request.start
                )
            if not enqueue_slew:
                return slew
            if self._sequence is not None and self._sequence.index == 0:
                self.log.log_event(
                    utime=utime,
                    event_type="OBSERVATION",
                    description=f"Sequence visit of {self._sequence.parent.name} begins",
                    obsid=self._sequence.parent.obsid,
                    acs_mode=self.acs.acsmode,
                )
            self._command_ppt_slew(utime, slew)
            return slew
        else:
            self.log.log_event(
                utime=utime,
                event_type="QUEUE",
                description="No targets available from Queue",
                acs_mode=self.acs.acsmode,
            )
            self._ppt_unavailable = True
            return None

    def _record_pointing_data(
        self, ra: float, dec: float, roll: float, obsid: int, mode: ACSMode
    ) -> None:
        """Record spacecraft pointing and mode data."""
        self.mode.append(mode)
        self.ra.append(ra)
        self.dec.append(dec)
        self.roll.append(roll)
        self.obsid.append(obsid)
        self.in_eclipse.append(self.acs.in_eclipse)

    def _record_power_data(
        self,
        i: int,
        utime: float,
        ra: float,
        dec: float,
        roll: float,
        mode: ACSMode,
        in_eclipse: bool,
    ) -> None:
        """Calculate and record power generation, consumption, and battery state."""
        # Calculate solar panel power
        panel_illumination, panel_power = self._calculate_panel_power(
            i, utime, ra, dec, roll, mode
        )
        self.panel.append(panel_illumination)
        self.panel_power.append(panel_power)

        # Calculate power consumption by subsystem
        bus_power, payload_power, total_power = self._calculate_power_consumption(
            mode=mode, in_eclipse=in_eclipse, utime=utime
        )
        self.power_bus.append(bus_power)
        self.power_payload.append(payload_power)
        self.power.append(total_power)

        # Update battery state
        self._update_battery_state(total_power, panel_power)

    def _calculate_panel_power(
        self,
        i: int,
        utime: float,
        ra: float,
        dec: float,
        roll: float,
        mode: ACSMode,
    ) -> tuple[float, float]:
        """Calculate solar panel illumination and power generation."""
        panel_illumination, panel_power, drive_state = (
            self.config.solar_panel.evaluate_executed_attitude(
                time=self.utime[i],
                ra=ra,
                dec=dec,
                ephem=self.ephem,
                drive_state=self.acs.solar_array_drive_state,
                roll=roll,
                acs_mode=mode,
            )
        )
        self.acs.solar_array_drive_state = drive_state
        assert isinstance(panel_illumination, float)
        assert isinstance(panel_power, float)
        return panel_illumination, panel_power

    def _compute_sun_angle(
        self, utime: float, ra: float, dec: float, ephem_index: int | None = None
    ) -> float | None:
        """Compute angular distance from pointing to the Sun in degrees."""
        if self.ephem is None:
            return None

        try:
            idx = (
                ephem_index
                if ephem_index is not None
                else self.ephem.index(dtutcfromtimestamp(utime))
            )
            sun_ra = self.ephem.sun_ra_deg[idx]
            sun_dec = self.ephem.sun_dec_deg[idx]
        except Exception:
            return None

        return angular_separation(sun_ra, sun_dec, ra, dec)

    def _compute_earth_angle(
        self, utime: float, ra: float, dec: float, ephem_index: int | None = None
    ) -> float | None:
        """Compute angular distance from pointing to the Earth in degrees."""
        if self.ephem is None:
            return None

        try:
            idx = (
                ephem_index
                if ephem_index is not None
                else self.ephem.index(dtutcfromtimestamp(utime))
            )
            earth_ra = self.ephem.earth_ra_deg[idx]
            earth_dec = self.ephem.earth_dec_deg[idx]
        except Exception:
            return None

        return angular_separation(earth_ra, earth_dec, ra, dec)

    def _compute_moon_angle(
        self, utime: float, ra: float, dec: float, ephem_index: int | None = None
    ) -> float | None:
        """Compute angular distance from pointing to the Moon in degrees."""
        if self.ephem is None:
            return None

        try:
            idx = (
                ephem_index
                if ephem_index is not None
                else self.ephem.index(dtutcfromtimestamp(utime))
            )
            moon_ra = self.ephem.moon_ra_deg[idx]
            moon_dec = self.ephem.moon_dec_deg[idx]
        except Exception:
            return None

        return angular_separation(moon_ra, moon_dec, ra, dec)

    def _calculate_power_consumption(
        self, mode: ACSMode, in_eclipse: bool, utime: float | None = None
    ) -> tuple[float, float, float]:
        """Calculate total spacecraft power consumption broken down by subsystem.

        Returns:
            Tuple of (bus_power, payload_power, total_power) in watts
        """
        bus_power = self.spacecraft_bus.power(mode=mode, in_eclipse=in_eclipse)
        payload_power = self.payload.power(
            mode=mode,
            in_eclipse=in_eclipse,
            instrument_modes=self._instrument_modes_now(mode, utime),
        )
        total_power = bus_power + payload_power
        return bus_power, payload_power, total_power

    def _update_battery_state(
        self, consumed_power: float, generated_power: float
    ) -> None:
        """Update battery level based on power consumption and generation."""
        self.battery.drain(consumed_power, self.step_size)
        self.battery.charge(generated_power, self.step_size)
        self.batterylevel.append(self.battery.battery_level)
        self.charge_state.append(self.battery.charge_state)

    def _terminate_science_ppt_for_pass(self, utime: float) -> None:
        """End this science visit for a pass, preserving unfinished integration."""
        if self.ppt is not None and self.ppt != self.charging_ppt:
            # Update plan timeline with actual end time
            if len(self.plan) > 0:
                self._close_last_plan_entry(utime)
            self.ppt.end = utime
            self.ppt = None
            if self._sequence is not None:
                self._cut_sequence(utime)

    def _terminate_charging_ppt(self, utime: float) -> None:
        """Terminate the current charging PPT if active."""
        if self.charging_ppt is not None:
            # Update plan timeline with actual end time, but only when the last
            # plan entry actually belongs to this charging PPT.  A charging PPT
            # that is immediately constrained is terminated before it is ever
            # tracked into the plan, so `plan[-1]` is still the previous (already
            # closed) science entry; closing it here would wrongly extend that
            # observation's end past when it really stopped.  Match on obsid, the
            # same guard `_initiate_charging` uses for the interrupted science PPT.
            if (
                len(self.plan) > 0
                and self.plan[-1].obsid is not None
                and int(self.plan[-1].obsid) == int(self.charging_ppt.obsid)
            ):
                self._close_last_plan_entry(utime)
            self.charging_ppt.end = utime
            self.charging_ppt.done = True
            if self.ppt is self.charging_ppt:
                self.ppt = None
            self.charging_ppt = None
            # Release the charging attitude, but only the charging slew itself.
            # A slew that has replaced it, such as a pass's ingress slew already
            # under way, still drives the pointing: clearing it would freeze
            # RA/Dec while roll followed the slew.
            last = self.acs.last_slew
            if (
                last is not None
                and last.obstype == ObsType.CHARGE
                and not last.is_slewing(utime)
            ):
                self.acs.last_slew = None

    def _terminate_emergency_charging(self, reason: str, utime: float) -> None:
        """Terminate emergency charging and log the reason."""
        # Log why we're terminating
        termination_messages = {
            "battery_recharged": f"Battery recharged to {self.battery.battery_level:.2%}, ending emergency charging",
            "constraint": "Charging pointing constrained, terminating",
            "eclipse": "Entered eclipse, terminating emergency charging and suppressing restarts until sunlight",
        }
        message = termination_messages.get(reason, f"Unknown reason: {reason}")
        self.log.log_event(
            utime=utime,
            event_type="CHARGING",
            description=message,
            obsid=self.charging_ppt.obsid if self.charging_ppt else None,
            acs_mode=self.acs.acsmode,
        )

        # Clean up charging state.  If the START_BATTERY_CHARGE for this session
        # has not executed yet (charging was abandoned in the same step it was
        # initiated), cancel it outright: there is no charge to end, and letting
        # it fire would start a charge slew that cancels the next science slew.
        # Otherwise send END_BATTERY_CHARGE to stop the active charge.
        if not self.acs.cancel_pending_battery_charge(utime):
            command = ACSCommand(
                command_type=ACSCommandType.END_BATTERY_CHARGE,
                execution_time=utime,
            )
            self.acs.enqueue_command(command)
        self._terminate_charging_ppt(utime)
        self.emergency_charging.terminate_current_charging(utime)
