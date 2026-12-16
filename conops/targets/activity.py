"""Scheduled activities: fixed-time blocks with no science.

A maintenance window, a calibration that needs the spacecraft still, or a
block set aside for an engineering test is a :class:`ScheduledActivity`: it
has a start and a duration, the spacecraft holds the attitude it has in
``ACTIVITY`` mode for its length, and no science is observed meanwhile. The
schedulers reserve activities as fixed blocks, as they reserve ground passes,
and both simulations execute them: dispatch ends the observation under way at
the activity's start, starts none whose slew or collection would run into it,
and starts none until it ends; the planned simulation commands the plan's
activity entries.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..common import ACSMode, ObsType
from ..config import ActivityAttitude, MissionConfig
from .plan_entry import PlanEntry

ACTIVITY_OBSID = 998000
"""Obsids given to activities without one, in order."""
CHARGE_OBSID = 999000
"""The first obsid of the charging holds a planner reserves. Science obsids
lie below the synthetic ones."""
DESATURATION_OBSID = 997000
"""Obsids given to the thruster dumps dispatch calls for, in order."""
DUMP_WAIT_OBSID = 996000
"""Obsids given to the holds a planner reserves before a thruster dump that
has to wait for its firing attitude, in the order of the dumps. They lie
below the dumps' own, so the two never meet however many dumps there are."""


class ScheduledActivity(BaseModel):
    """A fixed-time block during which no science is observed."""

    model_config = ConfigDict(frozen=True)

    name: str
    begin: float = Field(description="When the activity starts, in Unix seconds")
    duration_seconds: float = Field(gt=0.0)
    attitude: ActivityAttitude = Field(
        default_factory=ActivityAttitude,
        description="Inherited, fixed or power-positive body attitude for the full hold",
    )
    instrument_modes: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "The instruments the activity uses and the mode each is in, by "
            "name, such as a calibration lamp's; instruments not named idle"
        ),
    )
    data_gb: float = Field(
        default=0.0,
        ge=0.0,
        description="Data the activity puts on the recorder, in Gb, such as its frames",
    )
    obsid: int | None = Field(
        default=None,
        description="Identifies the activity's plan entries; assigned if None",
    )
    desaturation: bool = Field(
        default=False,
        description=(
            "Whether the activity is a thruster momentum dump: the wheels are "
            "unloaded when it ends"
        ),
    )
    safe_hold: bool = Field(
        default=False,
        description="Recoverable SAFE-mode hold, without latching fault safe mode",
    )
    fixed: bool = Field(
        default=False,
        description=(
            "Whether dispatch begins the activity at its start even while a "
            "slew is under way, as a maintenance window must. False: a slew "
            "under way at the start delays the activity to its end, and the "
            "activity keeps its length"
        ),
    )
    slide_seconds: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "How long after its start the activity may begin, to let an "
            "observation under way finish: dispatch waits for one up to the "
            "latest start, then begins and ends what is under way, and the "
            "planners let science before the activity run into the window. "
            "The activity keeps its length. 0: it begins at its start"
        ),
    )

    for_instrument: str | None = Field(
        default=None,
        description=(
            "The instrument the activity serves, such as the one a "
            "calibration is for. With skip_if_unused_seconds, the activity is "
            "skipped where that instrument is not observing around it"
        ),
    )
    skip_if_unused_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Skip the activity where its start falls in a stretch of at least "
            "this many seconds in which for_instrument observes nothing. The "
            "stretch counted is the one known when the activity is decided: "
            "from the instrument's last observation to the end of a "
            "consecutive group under way that does not use it. None: the "
            "activity is always held"
        ),
    )

    parallel_lead_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Lets the activity be taken beside an observation instead of as "
            "a block of its own, from this many seconds before its start: "
            "while another instrument observes, for_instrument is in a "
            "non-observing mode and the spacecraft is settled, for_instrument "
            "is put in the activity's mode and the time counts toward the "
            "activity. The mode must be one of for_instrument's internal "
            "modes, such as a calibration behind a closed shutter. Whatever "
            "is not done when the block begins (at the activity's start, or "
            "later where it slides) is held as the block, shortened by what "
            "was done; an activity done in full holds no block. Dispatch and "
            "rolling runs apply it; the planners reserve the whole block. "
            "None: the activity is always a block of its own"
        ),
    )
    settled_seconds: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "For a parallel activity: how long the spacecraft must have been "
            "at rest since its last slew to an observation ended, before the "
            "activity is taken beside an observation. 0: once the host "
            "observation is collecting"
        ),
    )

    @field_validator("begin", mode="before")
    @classmethod
    def _begin_as_unix(cls, value: float | datetime) -> float:
        if isinstance(value, datetime):
            return value.timestamp()
        return float(value)

    @model_validator(mode="after")
    def _fixed_does_not_slide(self) -> ScheduledActivity:
        if self.desaturation and self.attitude.kind == "power_positive":
            raise ValueError("a firing attitude must be inherited or fixed")
        if self.safe_hold and self.desaturation:
            raise ValueError("a safe hold cannot also be a desaturation")
        if self.fixed and self.slide_seconds > 0.0:
            raise ValueError("a fixed activity begins at its start and cannot slide")
        if self.skip_if_unused_seconds is not None and self.for_instrument is None:
            raise ValueError("skip_if_unused_seconds needs for_instrument")
        if self.for_instrument is not None and not (self.skippable or self.parallel):
            raise ValueError(
                "for_instrument is given with skip_if_unused_seconds or "
                "parallel_lead_seconds"
            )
        if self.parallel:
            if self.for_instrument is None:
                raise ValueError("a parallel activity names for_instrument")
            if self.for_instrument not in self.instrument_modes:
                raise ValueError(
                    "a parallel activity names the mode for_instrument is in"
                )
            if self.desaturation or self.safe_hold:
                raise ValueError(
                    "a thruster dump or a safe hold cannot be taken in parallel"
                )
            if self.attitude.kind != "inherited":
                raise ValueError(
                    "a parallel activity holds the attitude it finds (inherited)"
                )
        elif self.settled_seconds:
            raise ValueError("settled_seconds applies to a parallel activity")
        if self.skip_if_unused_seconds is not None and (
            self.desaturation or self.safe_hold
        ):
            raise ValueError("a thruster dump or a safe hold cannot be skipped")
        return self

    @property
    def parallel(self) -> bool:
        """Whether the activity may be taken beside an observation."""
        return self.parallel_lead_seconds is not None

    @property
    def parallel_from(self) -> float:
        """The earliest the activity may be taken beside an observation."""
        return self.begin - (self.parallel_lead_seconds or 0.0)

    @property
    def parallel_mode(self) -> dict[str, str]:
        """The mode a parallel activity puts its instrument in, by name."""
        if self.for_instrument is None:
            return {}
        return {self.for_instrument: self.instrument_modes[self.for_instrument]}

    @property
    def skippable(self) -> bool:
        """Whether the activity may be skipped while its instrument is unused."""
        return self.skip_if_unused_seconds is not None

    def skipped_in(self, unused_from: float, unused_to: float) -> bool:
        """Whether the activity is skipped, its instrument being known to
        observe nothing from ``unused_from`` to ``unused_to``: its start is
        inside that stretch and the stretch is long enough."""
        if self.skip_if_unused_seconds is None:
            return False
        return (
            unused_from <= self.begin <= unused_to
            and unused_to - unused_from >= self.skip_if_unused_seconds
        )

    @property
    def end(self) -> float:
        return self.begin + self.duration_seconds

    @property
    def latest_start(self) -> float:
        """The latest the activity may begin: its start plus its slide."""
        return self.begin + self.slide_seconds

    @property
    def slides(self) -> bool:
        return self.slide_seconds > 0.0

    @property
    def hold_mode(self) -> ACSMode:
        """The ACS mode during the stationary part of this activity."""
        if self.safe_hold:
            return ACSMode.SAFE
        return ACSMode.DESAT if self.desaturation else ACSMode.ACTIVITY

    def hold_start_for_run(self, run_begin: float) -> float:
        """Start assumed by an independent run without prior execution state."""
        return max(self.begin, min(run_begin, self.latest_start))

    def plan_entry(
        self,
        config: MissionConfig | None,
        attitude: tuple[float, float, float],
        *,
        begin: float | None = None,
    ) -> PlanEntry:
        """The plan entry for this activity holding ``attitude``.

        ``begin`` is when the entry starts, where a slew to the attitude
        comes first; the hold runs from the activity's own start.
        """
        assert self.obsid is not None, "assign_obsids first"
        if config is not None:
            # An activity uses what it names and nothing else, and does not
            # point, so no guider is required of it.
            config.payload.check_instrument_modes(self.instrument_modes)
            config.payload.check_concurrency(self.instrument_modes, pointing=False)
        entry = PlanEntry(config=config)
        entry.name = self.name
        entry.instrument_modes = dict(self.instrument_modes)
        entry.fixed_data_gb = float(self.data_gb)
        entry.desaturation = self.desaturation
        entry.safe_hold = self.safe_hold
        entry.activity_hold_begin = self.begin
        entry.activity_hold_end = self.end
        entry.obsid = self.obsid
        entry.obstype = ObsType.ACTIVITY
        entry.ra, entry.dec, entry.roll = attitude
        entry.begin = self.begin if begin is None else begin
        entry.end = self.end
        entry.ss_min = 0
        entry.ss_max = self.duration_seconds
        entry.exptime = self.duration_seconds
        return entry


def uses_instrument(item: object, instrument: str) -> bool:
    """Whether a request or a plan entry observes with ``instrument``: it
    names the instrument, or a step of its observation sequence does."""
    if getattr(item, "instrument_name", None) == instrument:
        return True
    sequence = getattr(item, "sequence", None)
    steps = getattr(sequence, "steps", None)
    return isinstance(steps, list) and any(
        getattr(step, "instrument_name", None) == instrument for step in steps
    )


def visit_seconds(target: object) -> float:
    """How long the science a request still has to collect takes, at the
    least: the science and calibration of a sequence visit, else the
    exposure it has left."""
    sequence = getattr(target, "sequence", None)
    if sequence is not None:
        return float(sequence.science_seconds) + float(sequence.calibration_seconds)
    left = getattr(target, "exptime", None)
    return float(left) if isinstance(left, (int, float)) else 0.0


def assign_obsids(
    activities: Sequence[ScheduledActivity],
) -> list[ScheduledActivity]:
    """The activities in time order, each with an obsid, given from
    :data:`ACTIVITY_OBSID` on where one has none."""
    assigned = []
    for n, activity in enumerate(sorted(activities, key=lambda a: a.begin)):
        if activity.obsid is None:
            activity = activity.model_copy(update={"obsid": ACTIVITY_OBSID + n})
        assigned.append(activity)
    return assigned


def periodic_activities(
    name: str,
    first: float | datetime,
    interval_seconds: float,
    duration_seconds: float,
    *,
    count: int | None = None,
    until: float | datetime | None = None,
    instrument_modes: dict[str, str] | None = None,
    data_gb: float = 0.0,
    fixed: bool = False,
    slide_seconds: float = 0.0,
    attitude: ActivityAttitude | None = None,
    safe_hold: bool = False,
    for_instrument: str | None = None,
    skip_if_unused_seconds: float | None = None,
    parallel_lead_seconds: float | None = None,
    settled_seconds: float = 0.0,
) -> list[ScheduledActivity]:
    """Activities named ``name`` every ``interval_seconds`` from ``first``,
    each ``duration_seconds`` long, ``count`` of them or as many as begin by
    ``until``; the instrument modes, data, ``fixed``, ``slide_seconds`` and
    the skip rule (``for_instrument``, ``skip_if_unused_seconds``) and the
    parallel rule (``parallel_lead_seconds``, ``settled_seconds``) apply
    to each. A campaign's twice-daily calibration is one call."""
    if interval_seconds <= 0.0:
        raise ValueError("interval_seconds must be positive")
    if (count is None) == (until is None):
        raise ValueError("give count or until, not both")
    start = first.timestamp() if isinstance(first, datetime) else float(first)
    stop = until.timestamp() if isinstance(until, datetime) else until
    activities: list[ScheduledActivity] = []
    k = 0
    while (count is None or k < count) and (
        stop is None or start + k * interval_seconds <= stop
    ):
        activities.append(
            ScheduledActivity(
                name=name,
                begin=start + k * interval_seconds,
                duration_seconds=duration_seconds,
                instrument_modes=dict(instrument_modes or {}),
                data_gb=data_gb,
                fixed=fixed,
                slide_seconds=slide_seconds,
                attitude=attitude or ActivityAttitude(),
                safe_hold=safe_hold,
                for_instrument=for_instrument,
                skip_if_unused_seconds=skip_if_unused_seconds,
                parallel_lead_seconds=parallel_lead_seconds,
                settled_seconds=settled_seconds,
            )
        )
        k += 1
    return activities
