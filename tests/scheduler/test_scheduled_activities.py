"""Scheduled activities: fixed-time blocks with no science, reserved by the
planners and executed by both simulations."""

from datetime import timedelta
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from conops import DITL, QueueDITL, create_ditl
from conops.common import ObsType
from conops.common.enums import ACSMode
from conops.config import MissionConfig
from conops.ditl import RollingHorizonDITL
from conops.schedulers import LocalSearchScheduler, PriorityScheduler, SchedulingContext
from conops.simulation.slew import Slew
from conops.targets import (
    ACTIVITY_OBSID,
    Plan,
    PlanEntry,
    Pointing,
    ScheduledActivity,
    assign_obsids,
)
from conops.targets.activity import periodic_activities

from .planning_scenario import BEGIN, HOUR, MIN, PATCH, T0, patch_targets, replay
from .planning_scenario import make_config as _config
from .planning_scenario import make_target as _target

HOURS = 8
STEP = 60
END = BEGIN + timedelta(hours=HOURS)
CALIBRATION = ScheduledActivity(
    name="Lamp calibration", begin=T0 + 2 * HOUR, duration_seconds=30 * MIN
)
MAINTENANCE = ScheduledActivity(
    name="Maintenance", begin=T0 + 5 * HOUR + 10 * MIN, duration_seconds=15 * MIN
)
ACTIVITIES = [MAINTENANCE, CALIBRATION]


def _targets(config: MissionConfig) -> list[Pointing]:
    return [
        _target(config, 100 + i, ra, dec, merit=90 - i, minutes=200, snapshot=20)
        for i, (ra, dec) in enumerate(PATCH)
    ]


def _science(plan: Plan | list) -> list:
    return [e for e in plan if e.obstype not in (ObsType.GSP, ObsType.ACTIVITY)]


def _activities(plan: Plan | list) -> list:
    return [e for e in plan if e.obstype == ObsType.ACTIVITY]


def _overlaps(entry, activity: ScheduledActivity) -> bool:
    return float(entry.begin) < activity.end and float(entry.end) > activity.begin


def _check_execution(ditl) -> None:
    """No science, contact or charge mode while an activity is under way, and
    the activities are in the plan with their times."""
    entries = _activities(ditl.plan)
    assert [e.name for e in entries] == ["Lamp calibration", "Maintenance"]
    for entry, activity in zip(entries, sorted(ACTIVITIES, key=lambda a: a.begin)):
        assert float(entry.end) == activity.end
        assert float(entry.begin) + entry.slewtime <= activity.begin
        assert entry.obsid == activity.obsid or entry.obsid >= ACTIVITY_OBSID
        for hk in ditl.telemetry.housekeeping:
            t = hk.timestamp.timestamp()
            if activity.begin <= t < activity.end:
                assert hk.acs_mode not in (
                    ACSMode.SCIENCE,
                    ACSMode.PASS,
                    ACSMode.CHARGING,
                ), (activity.name, t, hk.acs_mode)
    for entry in _science(ditl.plan):
        for activity in ACTIVITIES:
            assert not _overlaps(entry, activity), (entry.obsid, activity.name)
    events = [e for e in ditl.log.events if e.event_type == "ACTIVITY"]
    assert [e.description for e in events] == [
        "Scheduled activity Lamp calibration begins",
        "Scheduled activity Lamp calibration ends",
        "Scheduled activity Maintenance begins",
        "Scheduled activity Maintenance ends",
    ]


def _check_following(plan: Plan | list, config: MissionConfig) -> None:
    """Each activity entry follows the entry before it. Where it begins
    within the longest slew of that entry's end, it holds that entry's
    attitude with no slew of its own. Where there is time for a slew, it
    is reached by one and held at another attitude. IDLE can hold the
    attitude through it either way."""
    entries = sorted(plan, key=lambda e: float(e.begin))
    ctx = SchedulingContext(config, BEGIN, END, step_size=STEP)
    bound = Slew.duration_upper_bound(config.spacecraft_bus.attitude_control)
    for index, entry in enumerate(entries):
        if entry.obstype != ObsType.ACTIVITY:
            continue
        attitude = (float(entry.ra), float(entry.dec), float(entry.roll))
        held_from = float(entry.activity_hold_begin)
        if index > 0:
            before = entries[index - 1]
            assert before.obstype != ObsType.ACTIVITY
            inherited = (float(before.ra), float(before.dec), float(before.roll))
            if held_from - float(before.end) > bound:
                assert entry.slewtime > 0
                assert float(entry.begin) + entry.slewtime <= held_from
                assert attitude != pytest.approx(inherited)
            else:
                assert entry.slewtime == 0 and entry.slewdist == 0
                assert attitude == pytest.approx(inherited)
        assert (
            ctx.first_hold_violation(
                attitude, held_from, float(entry.end), ACSMode.IDLE
            )
            is None
        )


class TestModel:
    def test_obsids_are_assigned_in_time_order(self) -> None:
        assigned = assign_obsids(ACTIVITIES)
        assert [a.name for a in assigned] == ["Lamp calibration", "Maintenance"]
        assert [a.obsid for a in assigned] == [ACTIVITY_OBSID, ACTIVITY_OBSID + 1]
        given = ScheduledActivity(name="X", begin=T0, duration_seconds=60, obsid=7)
        assert assign_obsids([given, CALIBRATION])[0].obsid == 7
        assert CALIBRATION.obsid is None

    def test_begin_accepts_a_datetime(self) -> None:
        activity = ScheduledActivity(
            name="X", begin=BEGIN + timedelta(hours=1), duration_seconds=60
        )
        assert activity.begin == T0 + HOUR
        assert activity.end == T0 + HOUR + 60

    def test_a_duration_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            ScheduledActivity(name="X", begin=T0, duration_seconds=0)

    def test_the_plan_entry(self) -> None:
        activity = assign_obsids([CALIBRATION])[0]
        entry = activity.plan_entry(
            None, (10.0, 20.0, 30.0), begin=activity.begin - 120
        )
        assert entry.obstype == ObsType.ACTIVITY
        assert (entry.ra, entry.dec, entry.roll) == (10.0, 20.0, 30.0)
        assert (float(entry.begin), float(entry.end)) == (
            activity.begin - 120,
            activity.end,
        )
        assert entry.name == "Lamp calibration" and entry.obsid == ACTIVITY_OBSID
        assert entry.collection_begin is None


class TestPlanning:
    @pytest.mark.parametrize(
        "begin, duration, expected_begin, expected_end",
        [
            (-600, 1200, 0, 600),
            (HOURS * HOUR - 600, 1200, HOURS * HOUR - 600, HOURS * HOUR),
            (-600, HOURS * HOUR + 1200, 0, HOURS * HOUR),
        ],
    )
    def test_an_activity_is_clipped_to_the_horizon(
        self, begin: float, duration: float, expected_begin: float, expected_end: float
    ) -> None:
        config = _config(HOURS)
        activity = ScheduledActivity(
            name="Maintenance", begin=T0 + begin, duration_seconds=duration
        )
        plan = PriorityScheduler(
            config, _targets(config), BEGIN, END, step_size=STEP, activities=[activity]
        ).schedule()
        entries = _activities(plan)
        assert len(entries) == 1
        assert float(entries[0].begin) + entries[0].slewtime <= T0 + expected_begin
        assert float(entries[0].begin) >= T0
        assert float(entries[0].end) == T0 + expected_end
        for entry in _science(plan):
            assert not _overlaps(entry, activity)

    def test_the_plan_reserves_the_activities_and_executes(self) -> None:
        config = _config(HOURS)
        scheduler = PriorityScheduler(
            config, _targets(config), BEGIN, END, step_size=STEP, activities=ACTIVITIES
        )
        plan = scheduler.schedule()
        entries = _activities(plan)
        assert [e.name for e in entries] == ["Lamp calibration", "Maintenance"]
        for entry, activity in zip(entries, sorted(ACTIVITIES, key=lambda a: a.begin)):
            assert float(entry.end) == activity.end
            assert float(entry.begin) + entry.slewtime <= activity.begin
        science = _science(plan)
        assert len(science) >= 6
        for entry in science:
            for activity in ACTIVITIES:
                assert not _overlaps(entry, activity)
        # Science on both sides of each activity.
        assert any(float(e.end) <= CALIBRATION.begin for e in science)
        assert any(
            CALIBRATION.end <= float(e.begin) < MAINTENANCE.begin for e in science
        )
        # The activity holds in IDLE, which the battery ledger counts as a hold.
        assert scheduler._battery.addition(entries[0]) is not None
        replay = Plan.model_validate_json(plan.model_dump_json())
        ditl = DITL(
            config=config,
            ephem=config.constraint.ephem,
            plan=replay,
            begin=BEGIN,
            end=END,
        )
        ditl.step_size = STEP
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []
        _check_execution(ditl)

    def test_an_activity_follows_the_science_before_it(self) -> None:
        """Science is placed up to each activity, less a snapshot that did
        not fit. That leaves more idle time than a slew takes, so each
        activity is held at its safe hold attitude, the same one, and the
        science after it slews from there."""
        config = _config(HOURS)
        scheduler = PriorityScheduler(
            config, _targets(config), BEGIN, END, step_size=STEP, activities=ACTIVITIES
        )
        plan = scheduler.schedule()
        _check_following(plan, config)
        entries = sorted(plan, key=lambda e: float(e.begin))
        held = {
            (float(e.ra), float(e.dec), float(e.roll)) for e in _activities(entries)
        }
        assert len(held) == 1
        for activity in ACTIVITIES:
            entry = next(e for e in entries if e.name == activity.name)
            assert entry.activity_hold_begin == activity.begin
            before = entries[entries.index(entry) - 1]
            # Science right up to the block, less a snapshot that did not fit.
            assert float(before.end) <= activity.begin
            assert (before.ra, before.dec) != pytest.approx(
                scheduler.ctx.initial_attitude(scheduler.ctx.ustart)[:2]
            )
        replay = Plan.model_validate_json(plan.model_dump_json())
        ditl = DITL(
            config=config,
            ephem=config.constraint.ephem,
            plan=replay,
            begin=BEGIN,
            end=END,
        )
        ditl.step_size = STEP
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []
        _check_execution(ditl)

    def test_local_search_keeps_the_activities_following(self) -> None:
        config = _config(HOURS)
        scheduler = LocalSearchScheduler(
            config,
            _targets(config),
            BEGIN,
            END,
            step_size=STEP,
            activities=ACTIVITIES,
            time_limit=5.0,
        )
        plan = scheduler.schedule()
        assert [e.name for e in _activities(plan)] == [
            "Lamp calibration",
            "Maintenance",
        ]
        _check_following(plan, config)
        replay = Plan.model_validate_json(plan.model_dump_json())
        ditl = DITL(
            config=config,
            ephem=config.constraint.ephem,
            plan=replay,
            begin=BEGIN,
            end=END,
        )
        ditl.step_size = STEP
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []

    def test_an_activity_outside_the_horizon_is_ignored(self) -> None:
        config = _config(HOURS)
        later = ScheduledActivity(
            name="Later", begin=T0 + 20 * HOUR, duration_seconds=600
        )
        plan = PriorityScheduler(
            config, _targets(config), BEGIN, END, step_size=STEP, activities=[later]
        ).schedule()
        assert _activities(plan) == []

    def test_a_sliding_activity_due_at_the_horizon_end_is_left_out(self) -> None:
        """A sliding block is reserved from its latest start; at or past the
        internal horizon's end that reservation would have no length. The
        physical run and ephemeris continue, so a later plan can reserve it."""
        config = _config(HOURS + 4)
        at_the_end = ScheduledActivity(
            name="Late calibration",
            begin=T0 + (HOURS - 2) * HOUR,
            duration_seconds=1800,
            slide_seconds=3 * HOUR,
        )
        scheduler = PriorityScheduler(
            config,
            _targets(config),
            BEGIN,
            END,
            step_size=STEP,
            activities=[at_the_end],
            simulation_end=END + timedelta(hours=4),
        )
        plan = scheduler.schedule()
        assert _activities(plan) == []
        assert any(
            "at or past the end of the horizon" in e.description
            for e in scheduler.log.events
        )
        # Within the horizon, the same block is reserved and settles early.
        inside = at_the_end.model_copy(update={"slide_seconds": HOUR})
        plan = PriorityScheduler(
            config,
            _targets(config),
            BEGIN,
            END,
            step_size=STEP,
            activities=[inside],
        ).schedule()
        [entry] = _activities(plan)
        assert float(entry.end) - float(entry.begin) == 1800

    def test_cpsat_leaves_the_block_at_the_horizon_end_out(self) -> None:
        pytest.importorskip("ortools")
        from conops.schedulers import CpSatScheduler

        config = _config(HOURS + 4)
        at_the_end = ScheduledActivity(
            name="Late calibration",
            begin=T0 + (HOURS - 2) * HOUR,
            duration_seconds=1800,
            slide_seconds=3 * HOUR,
        )
        scheduler = CpSatScheduler(
            config,
            _targets(config),
            BEGIN,
            END,
            step_size=STEP,
            activities=[at_the_end],
            simulation_end=END + timedelta(hours=4),
            time_limit=5.0,
        )
        plan = scheduler.schedule()
        assert _activities(plan) == []
        assert _science(plan)

    def test_without_activities_nothing_changes(self) -> None:
        config = _config(HOURS)
        plain = PriorityScheduler(config, _targets(config), BEGIN, END, step_size=STEP)
        plan = plain.schedule()
        assert _activities(plan) == [] and plain.activities == []


class TestDispatch:
    def test_dispatch_holds_through_the_activities(self) -> None:
        config = _config(HOURS)
        ditl = create_ditl(config, _targets(config), BEGIN, END, activities=ACTIVITIES)
        ditl.step_size = STEP
        assert ditl.calc()
        _check_execution(ditl)
        # Dispatch holds the attitude it has: the activity entries start on time.
        for entry, activity in zip(
            _activities(ditl.plan), sorted(ACTIVITIES, key=lambda a: a.begin)
        ):
            assert float(entry.begin) == activity.begin
            assert entry.slewtime == 0
        # No observation was under way: the next activity is a deadline, so
        # none starts that would run into it.
        science = _science(ditl.plan)
        assert any(float(e.begin) >= CALIBRATION.end for e in science)
        # No observation runs into an activity: the next activity is a deadline.
        for entry in science:
            assert (
                float(entry.end) <= CALIBRATION.begin
                or float(entry.begin) >= CALIBRATION.end
            )

    def test_activities_with_the_same_start_both_run(self) -> None:
        """Each activity runs once, in order, however late its predecessor
        pushes it: an activity due during another begins when that ends."""
        config = _config(HOURS)
        first = ScheduledActivity(name="First", begin=T0 + 600, duration_seconds=600)
        same = ScheduledActivity(name="Same", begin=T0 + 600, duration_seconds=300)
        later = ScheduledActivity(name="Later", begin=T0 + 900, duration_seconds=300)
        ditl = create_ditl(
            config, _targets(config), BEGIN, END, activities=[first, same, later]
        )
        ditl.step_size = STEP
        assert ditl.calc()
        entries = _activities(ditl.plan)
        assert [e.name for e in entries] == ["First", "Same", "Later"]
        for earlier, following in zip(entries, entries[1:]):
            assert float(following.begin) >= float(earlier.end)
            assert float(following.end) - float(following.begin) == 300


def _slow_slew_run(
    activities: list[ScheduledActivity],
) -> tuple[QueueDITL, list[Pointing]]:
    """Two targets with slews of some minutes between them, dispatched."""
    config = _config(6)
    acs = config.spacecraft_bus.attitude_control
    acs.max_slew_rate = 0.02
    acs.slew_acceleration = 0.01
    targets = [
        _target(config, 1, *PATCH[0], merit=90.0, minutes=60, snapshot=60),
        _target(config, 2, *PATCH[4], merit=80.0, minutes=60, snapshot=60),
    ]
    ditl = create_ditl(
        config, targets, BEGIN, BEGIN + timedelta(hours=6), activities=activities
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    return ditl, targets


def _lamp_after_first(**fields: bool) -> ScheduledActivity:
    """A half-hour activity due two minutes after the first target's
    observation ends, inside the slew to the second target."""
    ditl, _ = _slow_slew_run([])
    first = next(e for e in ditl.plan if e.obsid == 1)
    return ScheduledActivity(
        name="lamp",
        begin=float(first.end) + 2 * MIN,
        duration_seconds=30 * MIN,
        **fields,
    )


class TestSlewsIntoActivities:
    def test_no_slew_is_admitted_that_crosses_the_activity_start(self) -> None:
        """The second target's slew would end inside the block, so it is
        passed over: the block begins on time at the first target's
        attitude, with no slewing inside, and the target follows it."""
        lamp = _lamp_after_first()
        ditl, _ = _slow_slew_run([lamp])
        first = next(e for e in ditl.plan if e.obsid == 1)
        activity = next(e for e in ditl.plan if e.obstype == ObsType.ACTIVITY)
        second = next(e for e in ditl.plan if e.obsid == 2)
        # The activity begins on the first step from its start, as always.
        assert lamp.begin <= float(activity.begin) < lamp.begin + STEP
        assert float(activity.end) == lamp.end
        assert (activity.ra, activity.dec) == pytest.approx((first.ra, first.dec))
        assert float(second.begin) >= lamp.end
        modes = {
            int(hk.acs_mode)
            for hk in ditl.telemetry.housekeeping
            if lamp.begin <= hk.timestamp.timestamp() < lamp.end
        }
        assert modes == {int(ACSMode.ACTIVITY)}

    def test_a_slew_under_way_delays_the_activity_which_keeps_its_length(
        self,
    ) -> None:
        """With the activity deadline disabled, the second target's slew is
        admitted and is under way when the activity is due. The activity
        waits for the slew's end, runs its full length from there, and holds
        the attitude the slew reached."""
        lamp = _lamp_after_first()
        with patch.object(QueueDITL, "_next_activity_begin", return_value=None):
            ditl, _ = _slow_slew_run([lamp])
        second = next(e for e in ditl.plan if e.obsid == 2)
        activity = next(e for e in ditl.plan if e.obstype == ObsType.ACTIVITY)
        slew_end = float(second.begin) + second.slewtime
        assert float(second.begin) < lamp.begin < slew_end
        assert slew_end <= float(activity.begin) < slew_end + STEP
        assert float(activity.end) - float(activity.begin) == pytest.approx(
            lamp.duration_seconds
        )
        assert (activity.ra, activity.dec) == pytest.approx((second.ra, second.dec))
        descriptions = [
            e.description for e in ditl.log.events if e.event_type == "ACTIVITY"
        ]
        assert descriptions[0] == "Scheduled activity lamp waits for the slew under way"
        assert descriptions[1].startswith("Scheduled activity lamp begins, ")
        assert descriptions[1].endswith("s after its start")
        modes = {
            int(hk.acs_mode)
            for hk in ditl.telemetry.housekeeping
            if float(activity.begin) <= hk.timestamp.timestamp() < float(activity.end)
        }
        assert modes == {int(ACSMode.ACTIVITY)}

    def test_a_fixed_activity_begins_at_its_start_regardless(self) -> None:
        lamp = _lamp_after_first(fixed=True)
        with patch.object(QueueDITL, "_next_activity_begin", return_value=None):
            ditl, _ = _slow_slew_run([lamp])
        activity = next(e for e in ditl.plan if e.obstype == ObsType.ACTIVITY)
        assert float(activity.begin) < lamp.begin + STEP
        assert float(activity.end) == lamp.end
        assert not any("waits for the slew" in e.description for e in ditl.log.events)


class TestRolling:
    @pytest.mark.parametrize("duration", [HOUR, 2 * HOUR])
    def test_a_delayed_activity_keeps_its_duration_and_stores_data_once(
        self, duration: float
    ) -> None:
        config = _config(4)
        activities = [
            ScheduledActivity(name="First", begin=T0 + 600, duration_seconds=duration),
            ScheduledActivity(
                name="Delayed", begin=T0 + 900, duration_seconds=HOUR, data_gb=1.5
            ),
        ]
        ditl = RollingHorizonDITL(
            config,
            [],
            begin=BEGIN,
            end=BEGIN + timedelta(hours=4),
            horizon=timedelta(hours=2),
            replan_interval=timedelta(minutes=15),
            commit_lead_time=timedelta(minutes=5),
            activities=activities,
        )
        ditl.step_size = STEP
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []
        entries = [e for e in _activities(ditl.plan) if e.name == "Delayed"]
        assert entries
        assert float(entries[0].begin) == T0 + 600 + duration
        assert float(entries[-1].end) == T0 + 600 + duration + HOUR
        assert sum(e.fixed_data_gb for e in entries) == pytest.approx(1.5)
        assert ditl.recorder.current_volume_gb == pytest.approx(1.5)

    def test_an_activity_in_progress_is_reserved_across_horizons(self) -> None:
        config = _config(2)
        activity = ScheduledActivity(
            name="Maintenance", begin=T0 - 600, duration_seconds=2400, data_gb=1.5
        )
        ditl = RollingHorizonDITL(
            config,
            [_target(config, 100, *PATCH[0], minutes=60, snapshot=5)],
            begin=BEGIN,
            end=BEGIN + timedelta(hours=2),
            horizon=timedelta(minutes=20),
            replan_interval=timedelta(minutes=10),
            activities=[activity],
        )
        ditl.step_size = STEP
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []
        entries = _activities(ditl.plan)
        assert entries
        assert float(entries[0].begin) == T0
        assert float(entries[-1].end) == activity.end
        assert sum(e.fixed_data_gb for e in entries) == 0.0
        assert ditl.recorder.current_volume_gb == pytest.approx(0.0)
        for earlier, later in zip(entries, entries[1:]):
            assert float(earlier.end) == float(later.begin)
        assert _science(ditl.plan)
        for entry in _science(ditl.plan):
            assert not _overlaps(entry, activity)

    def test_an_activity_across_horizons_stores_its_data_once(self) -> None:
        config = _config(2)
        activity = ScheduledActivity(
            name="Maintenance", begin=T0 + 600, duration_seconds=HOUR, data_gb=1.5
        )
        ditl = RollingHorizonDITL(
            config,
            [_target(config, 100, *PATCH[0], minutes=60, snapshot=5)],
            begin=BEGIN,
            end=BEGIN + timedelta(hours=2),
            horizon=timedelta(minutes=30),
            replan_interval=timedelta(minutes=15),
            activities=[activity],
        )
        ditl.step_size = STEP
        assert ditl.calc()
        entries = _activities(ditl.plan)
        assert len(entries) > 1
        assert sum(e.fixed_data_gb for e in entries) == 1.5
        assert ditl.recorder.current_volume_gb == pytest.approx(1.5)

    def test_each_plan_reserves_the_activities(self) -> None:
        config = _config(HOURS)
        ditl = RollingHorizonDITL(
            config,
            _targets(config),
            begin=BEGIN,
            end=END,
            horizon=timedelta(hours=3),
            replan_interval=timedelta(hours=2),
            activities=ACTIVITIES,
        )
        ditl.step_size = STEP
        assert ditl.calc()
        assert ditl.validate_plan_matches_execution() == []
        _check_execution(ditl)
        _check_following(ditl.plan, config)


def test_candidate_copies_keep_the_sliding_activity_hold() -> None:
    """Reconnecting a candidate timeline must preserve a calibration's window."""
    activity = ScheduledActivity(
        name="Sliding calibration",
        begin=T0 + 2 * HOUR,
        duration_seconds=30 * MIN,
        slide_seconds=HOUR,
    )
    scheduler = PriorityScheduler(
        _config(HOURS), [], BEGIN, END, step_size=STEP, activities=[activity]
    )
    scheduler.schedule()
    original = next(b for b in scheduler.timeline if b.is_activity)
    assert float(original.entry.begin) == activity.begin
    candidate = original.model_copy(update={"entry": original.entry.model_copy()})
    # Candidate reconnection records the reserved latest start on the copy.
    candidate.ready = activity.latest_start
    candidate.end = activity.latest_start + activity.duration_seconds
    candidate.entry.begin = candidate.ready
    candidate.entry.end = candidate.end
    assert float(candidate.entry.begin) == activity.latest_start
    scheduler._settle_sliding_activities([candidate])
    assert float(candidate.entry.begin) == activity.begin
    assert float(candidate.entry.end) == activity.end
    assert float(original.entry.begin) == activity.begin
    assert float(original.entry.end) == activity.end


# Activities that may slide within a tolerance window.
SLIDE_HOURS = 6
SLIDE_END = BEGIN + timedelta(hours=SLIDE_HOURS)
BLOCK_START = T0 + 2 * HOUR
BLOCK = 20 * MIN


def _long_targets(config) -> list[Pointing]:  # type: ignore[no-untyped-def]
    """Targets observed in long snapshots, so one is always under way."""
    return patch_targets(config, 3, minutes=300, snapshot=60)


def _dispatch_long(activities: list[ScheduledActivity]) -> QueueDITL:
    config = _config(SLIDE_HOURS)
    ditl = create_ditl(
        config, _long_targets(config), BEGIN, SLIDE_END, activities=activities
    )
    assert isinstance(ditl, QueueDITL)
    ditl.step_size = STEP
    assert ditl.calc()
    return ditl


class TestSlidingModel:
    def test_a_slide_gives_a_latest_start_and_not_with_fixed(self) -> None:
        block = ScheduledActivity(
            name="Cal",
            begin=BLOCK_START,
            duration_seconds=BLOCK,
            slide_seconds=30 * MIN,
        )
        assert block.slides and block.latest_start == BLOCK_START + 30 * MIN
        plain = ScheduledActivity(name="Cal", begin=BLOCK_START, duration_seconds=BLOCK)
        assert not plain.slides and plain.latest_start == plain.begin
        with pytest.raises(ValidationError, match="cannot slide"):
            ScheduledActivity(
                name="Cal",
                begin=BLOCK_START,
                duration_seconds=BLOCK,
                fixed=True,
                slide_seconds=60.0,
            )

    def test_periodic_activities(self) -> None:
        twice = periodic_activities(
            "Lamp",
            BEGIN,
            12 * HOUR,
            BLOCK,
            count=4,
            instrument_modes={},
            data_gb=0.5,
            slide_seconds=10 * MIN,
        )
        assert [a.begin for a in twice] == [T0 + k * 12 * HOUR for k in range(4)]
        assert all(
            (a.name, a.duration_seconds, a.data_gb, a.slide_seconds)
            == ("Lamp", BLOCK, 0.5, 10 * MIN)
            for a in twice
        )
        until = periodic_activities(
            "Lamp", T0, 12 * HOUR, BLOCK, until=T0 + 2 * 24 * HOUR
        )
        assert len(until) == 5
        with pytest.raises(ValueError, match="count or until"):
            periodic_activities("Lamp", T0, 12 * HOUR, BLOCK)
        with pytest.raises(ValueError, match="positive"):
            periodic_activities("Lamp", T0, 0.0, BLOCK, count=1)


class TestSlidingDispatch:
    @pytest.mark.parametrize(
        "slide",
        [0, 5 * MIN, 45 * MIN],
        ids=["no-window", "short-window", "long-window"],
    )
    def test_a_block_due_mid_observation_waits_within_its_window(
        self, slide: float
    ) -> None:
        """A block due while an observation collects waits for it, within its
        window, then runs its full length; without a window its start is the
        deadline the science before it ends by."""
        block = ScheduledActivity(
            name="Cal", begin=BLOCK_START, duration_seconds=BLOCK, slide_seconds=slide
        )
        ditl = _dispatch_long([block])
        (entry,) = _activities(ditl.plan)
        assert float(entry.end) - float(entry.begin) == pytest.approx(BLOCK)
        if not slide:
            assert float(entry.begin) == BLOCK_START
            assert all(
                float(e.end) <= BLOCK_START or float(e.begin) >= block.end
                for e in _science(ditl.plan)
            )
            return
        under_way = [
            e
            for e in _science(ditl.plan)
            if float(e.begin) < BLOCK_START < float(e.end)
        ]
        assert len(under_way) == 1
        assert float(under_way[0].end) <= float(entry.begin) <= block.latest_start
        assert float(entry.begin) > BLOCK_START
        assert not under_way[0].interruptions
        assert any(
            "waits for observation" in e.description
            and "at the latest" in e.description
            for e in ditl.log.events
        )
        # Nothing starts while the block waits.
        assert not any(
            BLOCK_START <= float(e.begin) < float(entry.begin)
            for e in _science(ditl.plan)
        )

    def test_a_target_of_opportunity_fits_before_a_sliding_block(self) -> None:
        """A target of opportunity whose slew and collection would cross the
        block's start is observed before the block, which slides after it;
        with no window the block's start is a deadline the response cannot
        meet before it."""
        responses = {}
        for slide in (0.0, 45 * MIN):
            block = ScheduledActivity(
                name="Cal",
                begin=BLOCK_START,
                duration_seconds=BLOCK,
                slide_seconds=slide,
            )
            config = _config(SLIDE_HOURS)
            ditl = create_ditl(
                config, _long_targets(config), BEGIN, SLIDE_END, activities=[block]
            )
            assert isinstance(ditl, QueueDITL)
            ditl.step_size = STEP
            ditl.submit_too(
                obsid=30001,
                name="Urgent",
                ra=PATCH[4][0],
                dec=PATCH[4][1],
                merit=1000.0,
                exptime=15 * MIN,
                submit_time=BLOCK_START - 5 * MIN,
                deadline=BLOCK_START + 10 * MIN,
            )
            assert ditl.calc()
            too = [e for e in ditl.plan if int(e.obsid) == 30001]
            responses[slide] = too[0] if too else None
        assert responses[45 * MIN] is not None
        assert float(responses[45 * MIN].collection_begin) < BLOCK_START + 10 * MIN
        assert (
            responses[0.0] is None or float(responses[0.0].begin) >= BLOCK_START + BLOCK
        )


class TestSlidingPlanner:
    def test_science_runs_into_the_window_and_the_block_follows(self) -> None:
        """The planner lets a snapshot run into the block's window and begins
        the block after it, within the window, keeping its length; the plan
        replays without a mismatch."""
        sliding = ScheduledActivity(
            name="Cal",
            begin=BLOCK_START,
            duration_seconds=BLOCK,
            slide_seconds=45 * MIN,
        )
        config = _config(SLIDE_HOURS)
        scheduler = PriorityScheduler(
            config,
            _long_targets(config),
            BEGIN,
            SLIDE_END,
            step_size=STEP,
            activities=[sliding],
        )
        plan = scheduler.schedule()
        (entry,) = _activities(plan)
        # The entry begins where the hold before the block takes over, and
        # ends the block's length after the hold begins, within the window.
        held_from = float(entry.end) - BLOCK
        assert sliding.begin <= held_from <= sliding.latest_start
        before = [e for e in _science(plan) if float(e.end) <= held_from]
        assert before and float(before[-1].end) > BLOCK_START
        for e in _science(plan):
            assert float(e.end) <= held_from or float(e.begin) >= float(entry.end)
        replay(
            config, Plan.model_validate_json(plan.model_dump_json()), BEGIN, SLIDE_END
        )


class TestActivityAfterActivity:
    """A block due while another block is under way begins when that one
    ends and keeps its length, as one delayed by a slew or an observation
    does, in dispatch and in the plans."""

    WINDOW = ScheduledActivity(
        name="Maintenance", begin=BLOCK_START, duration_seconds=HOUR, fixed=True
    )

    def _due_inside_the_window(self, **fields: float) -> ScheduledActivity:
        return ScheduledActivity(
            name="Cal", begin=BLOCK_START + 30 * MIN, duration_seconds=BLOCK, **fields
        )

    def _check(self, plan: Plan | list, second: ScheduledActivity) -> None:
        window, cal = _activities(plan)
        # A plan's entry begins with the slew to its safe hold attitude,
        # where idle time precedes it; the hold itself begins at the start.
        assert float(window.activity_hold_begin) == BLOCK_START
        assert float(window.end) == self.WINDOW.end
        assert float(cal.begin) == self.WINDOW.end
        assert float(cal.end) - float(cal.begin) == pytest.approx(BLOCK)
        assert float(cal.end) > second.end

    @pytest.mark.parametrize("slide", [0, 10 * MIN], ids=["plain", "sliding"])
    def test_dispatch_begins_the_block_when_the_one_under_way_ends(
        self, slide: float
    ) -> None:
        """Even where the window ends after a sliding block's latest start, the
        block begins when the window ends, for its length."""
        cal = self._due_inside_the_window(slide_seconds=slide)
        ditl = _dispatch_long([self.WINDOW, cal])
        self._check(ditl.plan, cal)
        assert any(
            e.description.startswith("Scheduled activity Cal begins, ")
            and e.description.endswith("s after its start")
            for e in ditl.log.events
        )
        assert ditl.validate_plan_matches_execution() == []

    def test_dispatch_runs_a_fixed_block_after_the_one_under_way(self) -> None:
        """A fixed block due during another block cannot begin at its start;
        it begins when the block under way ends, for its length."""
        short = ScheduledActivity(name="Cal", begin=BLOCK_START, duration_seconds=BLOCK)
        window = ScheduledActivity(
            name="Maintenance",
            begin=BLOCK_START + 10 * MIN,
            duration_seconds=HOUR,
            fixed=True,
        )
        ditl = _dispatch_long([short, window])
        cal, maintenance = _activities(ditl.plan)
        assert float(cal.begin) == BLOCK_START and float(cal.end) == short.end
        assert float(maintenance.begin) == short.end
        assert float(maintenance.end) - float(maintenance.begin) == pytest.approx(HOUR)

    def test_the_planner_reserves_the_block_after_the_one_under_way(self) -> None:
        """The plan puts the block after the window, for its length, and
        says so; the plan replays without a mismatch."""
        cal = self._due_inside_the_window(slide_seconds=10 * MIN)
        config = _config(SLIDE_HOURS)
        scheduler = PriorityScheduler(
            config,
            _long_targets(config),
            BEGIN,
            SLIDE_END,
            step_size=STEP,
            activities=[self.WINDOW, cal],
        )
        plan = scheduler.schedule()
        self._check(plan, cal)
        assert any(
            "Cal is due during another activity" in e.description
            for e in scheduler.log.events
        )
        for e in _science(plan):
            assert (
                float(e.end) <= BLOCK_START or float(e.begin) >= self.WINDOW.end + BLOCK
            )
        replay(
            config, Plan.model_validate_json(plan.model_dump_json()), BEGIN, SLIDE_END
        )

    def test_the_planner_settles_the_block_back_to_its_start(self) -> None:
        """Where the block it waited for slides and ends before the block's
        start, the block begins at its start."""
        sliding = ScheduledActivity(
            name="Cal",
            begin=BLOCK_START,
            duration_seconds=BLOCK,
            slide_seconds=45 * MIN,
        )
        after = ScheduledActivity(
            name="Lamp", begin=BLOCK_START + 30 * MIN, duration_seconds=BLOCK
        )
        config = _config(SLIDE_HOURS)
        scheduler = PriorityScheduler(
            config,
            _long_targets(config),
            BEGIN,
            SLIDE_END,
            step_size=STEP,
            activities=[sliding, after],
        )
        plan = scheduler.schedule()
        cal, lamp = _activities(plan)
        assert float(cal.end) - float(cal.begin) == pytest.approx(BLOCK)
        assert float(lamp.end) - float(lamp.begin) == pytest.approx(BLOCK)
        assert float(lamp.begin) == max(after.begin, float(cal.end))
        assert float(lamp.begin) <= sliding.latest_start + BLOCK


class TestHeldBlock:
    def test_a_held_block_begins_after_what_is_fixed_before_it(self) -> None:
        """A seeded planner holds a sliding activity where its start plan held
        it. Where an entry fixed before the activity, such as one committed
        to run, ends after that time, the activity begins when the entry
        ends: it is not held over the entry's collection, which a run then
        executed as idle where its plan said science."""
        sliding = ScheduledActivity(
            name="Cal",
            begin=BLOCK_START,
            duration_seconds=BLOCK,
            slide_seconds=3 * HOUR,
            obsid=998000,
        )
        config = _config(SLIDE_HOURS)
        locked_end = BLOCK_START + 50 * MIN
        locked = PlanEntry(
            config=config,
            name="locked",
            ra=PATCH[0][0],
            dec=PATCH[0][1],
            roll=0.0,
            obsid=1,
            obstype=ObsType.AT,
            begin=BLOCK_START - 10 * MIN,
            end=locked_end,
            collection_begin=BLOCK_START,
            collection_end=locked_end,
            ss_min=60,
        )
        held = sliding.plan_entry(config, (PATCH[0][0], PATCH[0][1], 0.0))
        held.begin, held.end = BLOCK_START + 20 * MIN, BLOCK_START + 20 * MIN + BLOCK
        scheduler = LocalSearchScheduler(
            config,
            _long_targets(config),
            BEGIN,
            SLIDE_END,
            step_size=STEP,
            activities=[sliding],
            locked=[locked],
            start_plan=Plan(entries=[held]),
            time_limit=0.0,
            seed=1,
        )
        plan = scheduler.schedule()
        (entry,) = _activities(plan)
        assert float(entry.begin) >= locked_end
        assert float(entry.end) - float(entry.begin) == BLOCK
        for e in _science(plan):
            assert float(e.end) <= float(entry.begin) or float(e.begin) >= float(
                entry.end
            )
