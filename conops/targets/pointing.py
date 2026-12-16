from datetime import datetime, timezone
from typing import Literal

from pydantic import (
    Field,
    PrivateAttr,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

from ..common import unixtime2date, unixtime_from
from ..common.enums import ObsType
from ..config.acs import AttitudeControlSystem
from ..config.observation_timing import ObservationTiming
from .merit import MeritBreakdown
from .plan_entry import PlanEntry
from .sequence import ObservationSequence
from .track import TrackPoint, body_track
from .visits import VisitSeries, VisitWindow

# How long the first window of a visit series stays open where neither its
# deadline nor the target's visibility bounds it.
_SERIES_OPEN_SECONDS = 10 * 365.25 * 86400.0


class Pointing(PlanEntry):
    """Define the basic parameters of an observing target with visibility checking."""

    kind: Literal["pointing"] = Field(default="pointing")  # type: ignore[assignment]
    obsid: int = 0
    name: str = "FakeTarget"
    merit: float = 100.0
    isat: bool = False
    obstype: ObsType = ObsType.AT
    roll: float = 0.0
    deadline: float | None = Field(
        default=None,
        allow_inf_nan=False,
        exclude_if=lambda v: v is None,
        description=(
            "Latest time (Unix seconds) science collection may begin; the "
            "target cannot be selected after it"
        ),
    )
    earliest_start: float | None = Field(
        default=None,
        allow_inf_nan=False,
        exclude_if=lambda v: v is None,
        description=(
            "Earliest time (Unix seconds) science collection may begin; the "
            "target cannot be selected before it"
        ),
    )
    collection_limit: float | None = Field(
        default=None,
        allow_inf_nan=False,
        exclude=True,
        description=(
            "Seconds of collection the visit selected now may have, set by "
            "the queue when the recorder holds less than the whole snapshot; "
            "None for the whole snapshot"
        ),
    )
    protect_opening: bool = Field(
        default=False,
        exclude_if=lambda v: v is False,
        description=(
            "Whether dispatch keeps the target's window open from its "
            "opening: the observation before it ends there and candidates "
            "that run into it are passed over. False: dispatch protects only "
            "the latest start that still meets the deadline, and a target "
            "without a deadline is not protected"
        ),
    )
    sequence: ObservationSequence | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The steps a visit of this target observes, in order; None for a "
            "plain pointing held for a snapshot"
        ),
    )
    visits: int = Field(
        default=1,
        ge=1,
        exclude_if=lambda v: v == 1,
        description="How many visits of the sequence are wanted",
    )
    visit_windows: list[VisitWindow] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "When each visit may begin collecting, in time order and not "
            "overlapping: one visit per window, taken whole (a snapshot of "
            "ss_max seconds, or one visit of the sequence), in order. Empty "
            "for a target observed whenever it ranks highest"
        ),
    )
    visit_series: VisitSeries | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Visits a fixed interval apart whose first visit the scheduler "
            "places: once the first visit begins, the later visits are due at "
            "that interval from it and become this target's visit_windows. "
            "Not with visit_windows of its own, earliest_start or deadline"
        ),
    )
    series_anchor: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Run state: when the first visit of visit_series began collecting "
            "(Unix seconds); None until it has"
        ),
    )
    roll_deg: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The instrument roll to observe at, in degrees, instead of the "
            "power-optimal roll; the target is observed only when the "
            "constraints allow it and it is within the ACS roll limit"
        ),
    )
    roll_offset_deg: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "An offset from the power-optimal roll to observe at, in degrees; "
            "it must be within the ACS roll limit"
        ),
    )
    _done: bool = PrivateAttr(default=False)
    _merit_breakdown: MeritBreakdown | None = PrivateAttr(default=None)
    _visits_done: set[int] = PrivateAttr(default_factory=set)
    _visit_seconds: dict[int, float] = PrivateAttr(default_factory=dict)
    _visit_attempt_seconds: dict[int, float] = PrivateAttr(default_factory=dict)
    _collecting_visit: int | None = PrivateAttr(default=None)
    _later_visits_planned: bool = PrivateAttr(default=False)
    """Whether a plan being built has given the later visits of a series
    that has not begun their windows (see :meth:`plan_later_visits`)."""
    _window_before_plan: VisitWindow | None = PrivateAttr(default=None)
    """The first window of the series as it was before that."""
    _visit_parent: "Pointing | None" = PrivateAttr(default=None)

    @field_validator("deadline", "earliest_start", mode="before")
    @classmethod
    def _coerce_request_time(
        cls, v: float | int | str | datetime | None
    ) -> float | None:
        """Accept Unix timestamps, datetimes or ISO-8601 strings."""
        return None if v is None else unixtime_from(v)

    @field_serializer("deadline", "earliest_start")
    def _serialize_request_time(self, v: float | None) -> str | None:
        if v is None:
            return None
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_fom(cls, data: object) -> object:
        """Accept ``fom``, the legacy name of ``merit``."""
        if isinstance(data, dict) and "fom" in data:
            data = dict(data)
            fom = data.pop("fom")
            data.setdefault("merit", fom)
        return data

    @property
    def fom(self) -> float:
        """Legacy alias of :attr:`merit`."""
        return self.merit

    @fom.setter
    def fom(self, value: float) -> None:
        self.merit = value

    @model_validator(mode="after")
    def _sequence_sets_the_snapshot(self) -> "Pointing":
        """A sequence target's snapshot is one visit's science: no more and
        no less, and its exposure is its visits' science unless given."""
        if self.sequence is not None:
            science = self.sequence.science_seconds
            self.ss_min = science
            self.ss_max = science
            if self.exptime is None:
                self.exptime = self.visits * science
        return self

    @model_validator(mode="after")
    def _series_sets_the_visits(self) -> "Pointing":
        """A target with a visit series is visited ``count`` times, each visit
        whole. Its first window is opened when a run first offers it (see
        :meth:`open_series`); the others when the first visit begins."""
        series = self.visit_series
        if series is None:
            return self
        if self.earliest_start is not None or self.deadline is not None:
            raise ValueError(
                "visit_series bounds its first visit with its own earliest_start "
                "and deadline; the target's cannot be set with it"
            )
        if (
            self.series_anchor is None
            and len(self.visit_windows) > 1
            and not getattr(self, "_later_visits_planned", False)
        ):
            raise ValueError(
                "visit_series gives the visit windows; they cannot be set with it"
            )
        if self.sequence is None:
            self.ss_min = self.ss_max
        if self.exptime is None:
            self.exptime = series.count * self.per_visit_seconds
        return self

    @model_validator(mode="after")
    def _windows_set_the_visits(self) -> "Pointing":
        """A target with visit windows is visited once per window, each visit
        whole: a plain pointing's snapshot is its ``ss_max``, and its
        exposure is its visits' science unless given."""
        windows = self.visit_windows
        if not windows:
            return self
        if self.earliest_start is not None or self.deadline is not None:
            raise ValueError(
                "visit_windows bound each visit's start; earliest_start and "
                "deadline cannot be set with them"
            )
        ordered = sorted(windows, key=lambda w: w.start)
        for earlier, later in zip(ordered, ordered[1:], strict=False):
            if later.start <= earlier.deadline:
                raise ValueError("visit windows must not overlap")
        if ordered != windows:
            self.visit_windows = ordered
        self.visits = len(ordered)
        if self.sequence is None:
            self.ss_min = self.ss_max
        if self.exptime is None:
            self.exptime = self.visits * self.per_visit_seconds
        return self

    @property
    def visits_wanted(self) -> int:
        """How many windowed visits the target has in all: its windows, or
        the visits of its series while the later windows are not yet set."""
        if self.visit_series is not None:
            return max(self.visit_series.count, len(self.visit_windows))
        return len(self.visit_windows)

    def open_series(self, utime: float) -> None:
        """Open the first window of an unanchored visit series at ``utime``:
        the next span in which the first visit can begin with every later
        visit visible in its own window. Left as it is while that window is
        still open; without visibility, the series' own bounds."""
        series = self.visit_series
        if series is None or self.series_anchor is not None:
            return
        if self.visit_windows and self.visit_windows[0].deadline >= utime:
            return
        visible = getattr(self, "windows", None)
        lo = utime if series.earliest_start is None else series.earliest_start
        hi = lo + _SERIES_OPEN_SECONDS if series.deadline is None else series.deadline
        span: tuple[float, float] | None = (max(lo, utime), hi)
        if visible:
            spans = series.first_visit_spans(
                [(float(w[0]), float(w[1])) for w in visible], self.per_visit_seconds
            )
            span = next(((max(a, utime), b) for a, b in spans if b >= utime), None)
        if span is None or span[1] < span[0]:
            # No first visit can be followed by the rest: the series is not
            # offered, and its window is one that has already closed.
            self.visit_windows = [VisitWindow(start=utime - 1.0, deadline=utime - 1.0)]
            return
        self.visit_windows = [VisitWindow(start=span[0], deadline=span[1])]

    def plan_later_visits(self, began: float, before: float) -> int:
        """Give the later visits of a series that has not begun the windows
        they would have were its first visit to begin collecting at
        ``began``, for a plan that places that visit: those that open
        before ``before``. The series is not anchored; the windows stand
        until :meth:`forget_planned_visits`, or until the first visit is
        flown and sets them. Returns how many windows it gave."""
        series = self.visit_series
        if series is None or self.series_anchor is not None or not self.visit_windows:
            return 0
        later = [
            window for window in series.later_windows(began) if window.start < before
        ]
        first = self.visit_windows[0]
        self._later_visits_planned = True
        self._window_before_plan = first
        self.visit_windows = [
            # As when the series is anchored: the first visit begins within
            # the slack of when the plan has it begin.
            VisitWindow(
                start=min(first.start, began), deadline=began + series.slack_seconds
            ),
            *later,
        ]
        return len(later)

    def forget_planned_visits(self) -> None:
        """Take back the windows :meth:`plan_later_visits` gave."""
        if (
            self._later_visits_planned
            and self.series_anchor is None
            and self._window_before_plan is not None
        ):
            self.visit_windows = [self._window_before_plan]
        self._later_visits_planned = False
        self._window_before_plan = None

    def _anchor_series(self, began: float) -> None:
        """Fix the later windows of the series from a first visit whose
        collection began at ``began``."""
        series = self.visit_series
        assert series is not None
        self.series_anchor = began
        first = self.visit_windows[0] if self.visit_windows else None
        start = began if first is None else min(first.start, began)
        self.visit_windows = [
            # The first visit may be taken again, whole, within the slack.
            VisitWindow(start=start, deadline=began + series.slack_seconds),
            *series.later_windows(began),
        ]

    @property
    def per_visit_seconds(self) -> float:
        """Science one visit collects: the sequence's, or one snapshot."""
        if self.sequence is not None:
            return float(self.sequence.science_seconds)
        return float(self.ss_max)

    @property
    def visits_done(self) -> frozenset[int]:
        """The visit windows a whole visit has been collected in."""
        return frozenset(self._visits_done)

    @property
    def visit_parent(self) -> "Pointing | None":
        """The target this is one visit of, where a window gave the visit a
        pointing or roll of its own; None for a target itself."""
        return self._visit_parent

    def visit_pointing(self, index: int | None) -> "Pointing":
        """The pointing visit ``index`` observes: this target itself, unless
        the window gives the visit a pointing or roll of its own, when it is
        a pointing of this target's request at the window's pointing with
        the window's roll request, bounded by the window, with its own
        visibility, crediting its science and its interruptions to this
        target."""
        if index is None or not self.visit_windows:
            return self
        window = self.visit_windows[index]
        if not window.own_request:
            return self
        roll_deg, roll_offset = self.roll_deg, self.roll_offset_deg
        if window.roll_deg is not None or window.roll_offset_deg is not None:
            roll_deg, roll_offset = window.roll_deg, window.roll_offset_deg
        pointing = Pointing(
            config=self.config,
            ra=window.ra if window.ra is not None else self.ra,
            dec=window.dec if window.dec is not None else self.dec,
            obsid=self.obsid,
            name=self.name,
            merit=self.merit,
            instrument_name=self.instrument_name,
            science_data=dict(self.science_data),
            instrument_modes=dict(self.instrument_modes),
            science_constraint=self.science_constraint,
            extra_constraint=self.extra_constraint,
            constraint_overrides=self.constraint_overrides,
            own_timing=self.own_timing,
            sequence=self.sequence,
            ss_min=self.ss_min,
            ss_max=self.ss_max,
            earliest_start=window.start,
            deadline=window.deadline,
            protect_opening=self.protect_opening,
            visit=index,
            roll_deg=roll_deg,
            roll_offset_deg=roll_offset,
            track=list(self.track),
        )
        pointing.exptime = self.per_visit_seconds
        pointing.merit_breakdown = self.merit_breakdown
        pointing._visit_parent = self
        if self.ephem is not None:
            pointing.visibility()
        return pointing

    def visit_index_at(self, utime: float) -> int | None:
        """The visit window that a collection at ``utime`` belongs to: the
        last one starting at or before it, since a visit begins within its
        window and the next window starts after the visit before it."""
        index = None
        for k, window in enumerate(self.visit_windows):
            if window.start <= utime:
                index = k
        return index

    def next_visit(self, utime: float, *, after_end: float | None = None) -> int | None:
        """The next visit window to observe in: the first not yet visited
        whose deadline is at or after ``utime``, and after the window of a
        visit that ended at ``after_end``, if given. None without windows
        or when none is left."""
        last = (
            self.visit_index_at(after_end - self.per_visit_seconds)
            if after_end is not None
            else None
        )
        for k, window in enumerate(self.visit_windows):
            if k in self._visits_done or (last is not None and k <= last):
                continue
            if window.deadline >= utime:
                return k
        return None

    def window_bounds(self, utime: float) -> tuple[float | None, float | None]:
        """When collection may begin if the target is selected at ``utime``:
        the next visit window's bounds, or the target's own earliest start
        and deadline without windows. ``(None, None)`` when no visit is left."""
        if not self.visit_windows:
            return self.earliest_start, self.deadline
        index = self.next_visit(utime)
        if index is None:
            return None, None
        window = self.visit_windows[index]
        return window.start, window.deadline

    @property
    def current_deadline(self) -> float | None:
        """The latest time this observation may begin collecting: its visit
        window's deadline when it is a visit, else the target's deadline."""
        if self.visit_windows and self.visit is not None:
            return self.visit_windows[self.visit].deadline
        return self.deadline

    def record_collection(
        self,
        utime: float,
        seconds: float,
        *,
        visit: int | None = None,
        step: float = 0.0,
    ) -> None:
        """Credit ``seconds`` of science collected up to ``utime``, to the
        window of ``visit`` where given, else to the window the collection
        began in: a visit that runs past the next window's start is still
        its own window's. A remainder shorter than ``step`` ends the target
        (see :meth:`PlanEntry.record_collection`)."""
        super().record_collection(utime, seconds, step=step)
        if self._visit_parent is not None:
            self._visit_parent.record_collection(
                utime,
                seconds,
                visit=visit if visit is not None else self.visit,
                step=step,
            )
        if seconds > 0 and self.visit_windows:
            index = (
                visit
                if visit is not None and 0 <= visit < len(self.visit_windows)
                else self.visit_index_at(utime - seconds)
            )
            if index == 0 and self.visit_series and self.series_anchor is None:
                self._anchor_series(utime - seconds)
            if index is not None:
                self._collecting_visit = index
                self._visit_seconds[index] = (
                    self._visit_seconds.get(index, 0.0) + seconds
                )
                self._visit_attempt_seconds[index] = (
                    self._visit_attempt_seconds.get(index, 0.0) + seconds
                )
                self._visits_done.add(index)
            self._exposure_is_the_visits_left()

    def _exposure_is_the_visits_left(self) -> None:
        """A windowed target's exposure is the science of the whole visits
        still to take, whatever a visit cut short collected."""
        left = self.visits_wanted - len(self._visits_done)
        self.exptime = self.per_visit_seconds * max(0, left)

    def record_calibration(self, utime: float, seconds: float) -> None:
        super().record_calibration(utime, seconds)
        if self._visit_parent is not None:
            self._visit_parent.record_calibration(utime, seconds)

    def record_interruption(self, utime: float, *, visit: int | None = None) -> None:
        """A visit cut short is taken again, whole, while its window is
        open: the window counts as visited only once one attempt has
        collected a whole visit's science in it, uninterrupted. The science
        every attempt collected still counts. Follow the visit credited by
        collection, including when it runs past the next window's opening.

        ``visit`` is the visit flown where the caller knows it (a visit
        copy knows its own): an attempt cut before it collected anything
        leaves every earlier visit as it was."""
        super().record_interruption(utime)
        flown = visit if visit is not None else self.visit
        if self._visit_parent is not None:
            self._visit_parent.record_interruption(utime, visit=flown)
        if self.visit_windows:
            index = self._collecting_visit
            self.end_visit_attempt()
            if index is not None and (flown is None or flown == index):
                attempt = self._visit_attempt_seconds.pop(index, 0.0)
                if attempt < self.per_visit_seconds - 1e-6:
                    self._visits_done.discard(index)
                    self.done = False
                    self._exposure_is_the_visits_left()

    def end_visit_attempt(self) -> None:
        """The observation under way has ended: a later interruption is not
        of the visit it collected."""
        self._collecting_visit = None
        if self._visit_parent is not None:
            self._visit_parent.end_visit_attempt()

    def visit_complete(self, index: int) -> bool:
        """Whether a whole visit's science has been collected in window ``index``."""
        return index in self._visits_done

    @model_validator(mode="after")
    def _instrument_modes_are_known(self) -> "Pointing":
        """The modes a pointing names, its own and each sequence step's, name
        instruments the payload has, in modes they define, and are allowed
        at once. A pointing naming none is not checked here: the simulation
        builds pointings of its own that observe nothing, such as a charging
        attitude, and a request naming none is checked as using every
        instrument where it enters, by :meth:`check_instrument_modes`."""
        self.check_instrument_modes(named_only=True)
        return self

    def check_instrument_modes(self, *, named_only: bool = False) -> None:
        """Check this request's instrument modes against the payload: its
        own and each sequence step's, with its own modes or the target's.
        A mapping naming nothing stands for every instrument with modes in
        ``SCIENCE`` and is checked as that, unless ``named_only``."""
        if self.config is None or self.obstype not in self._STATIC_TARGET_OBSTYPES:
            return
        payload = self.config.payload
        check = getattr(payload, "check_request", None)
        # A test double's payload checks nothing.
        if not callable(check):
            return
        checks = [self.instrument_modes]
        if self.sequence is not None:
            checks.extend(
                step.instrument_modes
                if step.instrument_modes is not None
                else self.instrument_modes
                for step in self.sequence.steps
            )
        for modes in checks:
            if modes or not named_only:
                check(modes)
        if self.own_timing is not None:
            # The target's own calibration steps, as the configuration's are.
            for step in (*self.own_timing.setup_steps, *self.own_timing.cleanup_steps):
                if step.instrument_modes:
                    check(step.instrument_modes)

    def step_pointing(self, index: int) -> "Pointing":
        """The pointing step ``index`` of this target's sequence observes: at
        the step's pointing and with its instrument, for its duration, carrying
        this target's obsid and merit."""
        assert self.sequence is not None
        step = self.sequence.steps[index]
        base_ra, base_dec = self.visit_base_pointing
        ra, dec = self.sequence.pointing_of(index, base_ra, base_dec)
        base = self.observation_timing
        roll_deg, roll_offset = self._step_roll_request(step.roll_offset_deg)
        pointing = Pointing(
            config=self.config,
            ra=ra,
            dec=dec,
            obsid=self.obsid,
            name=f"{self.name}: {step.name}",
            merit=self.merit,
            instrument_name=(
                step.instrument_name
                if step.instrument_name is not None
                else self.instrument_name
            ),
            science_data=dict(self.science_data) if step.science else {},
            science_constraint=self.science_constraint,
            extra_constraint=self.extra_constraint,
            constraint_overrides=self.constraint_overrides,
            instrument_modes=dict(
                step.instrument_modes
                if step.instrument_modes is not None
                else self.instrument_modes
            ),
            # A step is never selected on its own, so it has no minimum: what
            # it collects to the tick is kept, and the visit checks the rest.
            ss_min=0,
            ss_max=step.duration_seconds,
            step=step.name,
            calibration=not step.science,
            visit=self.visit,
            roll_deg=roll_deg,
            roll_offset_deg=roll_offset,
            # Only an implicit target step follows its track. Explicit
            # coordinates describe a fixed reference, even if they happen
            # to coincide with the target at one instant.
            track=list(self.track) if step.ra is None and step.dec is None else [],
        )
        pointing.exptime = step.duration_seconds
        pointing.merit_breakdown = self.merit_breakdown
        pointing._step_timing = self.sequence.step_timing(base, index)
        if self.ephem is not None:
            pointing.visibility()
        return pointing

    @property
    def visit_base_pointing(self) -> tuple[float, float]:
        """The pointing the visit under way is at: the current visit window's
        where it has its own, else this target's."""
        if self.visit_windows and self.visit is not None:
            window = self.visit_windows[self.visit]
            if window.ra is not None and window.dec is not None:
                return window.ra, window.dec
        return self.ra, self.dec

    @property
    def visit_roll_request(self) -> tuple[float | None, float | None]:
        """The roll request of the visit under way, as ``(roll_deg,
        roll_offset_deg)``: the current visit window's where it has its own,
        else this target's."""
        if self.visit_windows and self.visit is not None:
            window = self.visit_windows[self.visit]
            if window.roll_deg is not None or window.roll_offset_deg is not None:
                return window.roll_deg, window.roll_offset_deg
        return self.roll_deg, self.roll_offset_deg

    def _step_roll_request(
        self, offset: float | None
    ) -> tuple[float | None, float | None]:
        """The roll request a step carries, as ``(roll_deg, roll_offset_deg)``:
        the visit's, with the step's offset added to an absolute roll or
        to the offset."""
        roll_deg, roll_offset = self.visit_roll_request
        if offset is None:
            return roll_deg, roll_offset
        if roll_deg is not None:
            return (roll_deg + offset) % 360.0, None
        return None, (roll_offset or 0.0) + offset

    def sequence_overhead_seconds(
        self, acs: AttitudeControlSystem, timing: ObservationTiming
    ) -> float:
        """Seconds a visit takes beyond its science and the visit's own setup
        and cleanup; 0 for a plain pointing."""
        if self.sequence is None:
            return 0.0
        return self.sequence.overhead_seconds(acs, timing, self.ra, self.dec)

    @model_validator(mode="after")
    def _one_roll_request(self) -> "Pointing":
        if self.roll_deg is not None and self.roll_offset_deg is not None:
            raise ValueError("give roll_deg or roll_offset_deg, not both")
        return self

    @property
    def commands_roll(self) -> bool:
        """Whether this target asks for a roll other than the power-optimal one."""
        return self.roll_deg is not None or self.roll_offset_deg is not None

    def requested_roll(self, optimum: float, max_delta: float | None) -> float | None:
        """The roll this target is observed at, given the power-optimal roll
        ``optimum`` and the ACS limit ``max_delta`` from it.

        The optimum itself without a request; the optimum plus the offset;
        or the absolute roll, where it is within the limit, else None: the
        target cannot be observed at that time. An offset beyond the limit
        is a configuration error.
        """
        if self.roll_offset_deg is not None:
            if max_delta is not None and abs(self.roll_offset_deg) > max_delta + 1e-9:
                raise ValueError(
                    f"roll_offset_deg {self.roll_offset_deg} exceeds the ACS "
                    f"max_roll_from_optimum_deg {max_delta}"
                )
            return (optimum + self.roll_offset_deg) % 360.0
        if self.roll_deg is not None:
            roll = self.roll_deg % 360.0
            if max_delta is not None:
                delta = abs((roll - optimum + 180.0) % 360.0 - 180.0)
                if delta > max_delta + 1e-9:
                    return None
            return roll
        return optimum

    @model_validator(mode="after")
    def _check_start_before_deadline(self) -> "Pointing":
        if (
            self.earliest_start is not None
            and self.deadline is not None
            and self.earliest_start > self.deadline
        ):
            raise ValueError("earliest_start must not be after deadline")
        return self

    @property
    def merit_breakdown(self) -> MeritBreakdown | None:
        """Merit terms evaluated when this target was last selected."""
        return self._merit_breakdown

    @merit_breakdown.setter
    def merit_breakdown(self, breakdown: MeritBreakdown | None) -> None:
        self._merit_breakdown = breakdown

    def in_sun(self, utime: float) -> bool:
        """Is this target in Sun constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_sun(
            self.ra, self.dec, utime, target_roll=self.roll
        )

    def in_earth(self, utime: float) -> bool:
        """Is this target in Earth constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_earth(
            self.ra, self.dec, utime, target_roll=self.roll
        )

    def in_moon(self, utime: float) -> bool:
        """Is this target in Moon constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_moon(
            self.ra, self.dec, utime, target_roll=self.roll
        )

    def in_panel(self, utime: float) -> bool:
        """Is this target in Panel constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_panel(
            self.ra, self.dec, utime, target_roll=self.roll
        )

    def in_orbit(self, utime: float) -> bool:
        """Is this target in Orbit constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_orbit(
            self.ra, self.dec, utime, target_roll=self.roll
        )

    def in_star_tracker_hard(self, utime: float, acs_mode: int | None = None) -> bool:
        """Is this target in star tracker hard constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_star_tracker_hard(
            self.ra, self.dec, utime, target_roll=self.roll, acs_mode=acs_mode
        )

    def in_star_tracker_soft(self, utime: float, acs_mode: int | None = None) -> bool:
        """Is this target in star tracker soft constraint?"""
        assert self.config is not None, "Config must be set to evaluate constraints"
        return self.config.constraint.in_star_tracker_soft(
            self.ra, self.dec, utime, target_roll=self.roll, acs_mode=acs_mode
        )

    def __str__(self) -> str:
        return f"{unixtime2date(self.begin)} {self.name} ({self.obsid}) RA={self.ra:.4f}, Dec={self.dec:4f}, Roll={self.roll:.1f}, Merit={self.merit}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def done(self) -> bool:
        if self.visit_windows:
            # One visit per window, and every window has had its whole
            # visit; a visit cut short and taken again collects more than
            # the exposure, which does not end the target early.
            if len(self._visits_done) >= self.visits_wanted:
                self._done = True
            return self._done
        if self.exptime is not None and self.exptime <= 0:
            self._done = True
        return self._done

    @done.setter
    def done(self, v: bool) -> None:
        self._done = v

    def reset(self) -> None:
        if self._exporig is not None:
            self._exptime = self._exporig
        self.done = False
        self._collected_seconds = 0.0
        self._last_collection_time = None
        self._interruptions = []
        self._merit_breakdown = None
        self.collection_limit = None
        self._visits_done = set()
        self._visit_seconds = {}
        self._visit_attempt_seconds = {}  # Retries must start with no prior progress.
        self._collecting_visit = None
        self.visit = None
        if self.visit_series is not None:
            self.series_anchor = None
            self.visit_windows = []
        self.begin = 0
        self.end = 0
        self.slewtime = 0


class MovingPointing(Pointing):
    """A target that moves across the sky, such as a Solar System body: a
    :class:`Pointing` whose ``track`` gives its position at a series of
    times. Its pointing is taken from the track where the slew to it ends,
    its visibility is computed along the track, and the attitude follows the
    track at its rate while it is observed. Give the track with
    :func:`~conops.targets.track_from_table` from a table of times and
    positions, or name the ``body`` and the track is looked up over the
    ephemeris, from JPL Horizons or a SPICE kernel, when its visibility is
    first computed."""

    kind: Literal["moving_pointing"] = Field(default="moving_pointing")  # type: ignore[assignment]
    body: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The Solar System body, by name or NAIF id, whose track is looked up "
            "over the ephemeris when no track is given"
        ),
    )
    use_horizons: bool = Field(
        default=True,
        exclude_if=lambda v: v is True,
        description="Whether the body is looked up from JPL Horizons (else from SPICE)",
    )
    spice_kernel: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="A SPICE kernel file or URL holding the body, for a SPICE lookup",
    )

    @model_validator(mode="after")
    def _has_a_track_or_a_body(self) -> "MovingPointing":
        if not self.track and not self.body:
            raise ValueError("a moving pointing needs a track or a body to look up")
        if self.track and self.ra == 0.0 and self.dec == 0.0:
            self.ra, self.dec = self.track[0].ra, self.track[0].dec
        return self

    def fetch_track(self) -> list[TrackPoint]:
        """Look the body's track up over the ephemeris and take it, with
        the position at its first sample as the initial pointing."""
        if self.body is None:
            raise ValueError("no body to look up")
        assert self.ephem is not None, "Ephemeris must be set to look up a body"
        self.track = body_track(
            self.ephem,
            self.body,
            use_horizons=self.use_horizons,
            spice_kernel=self.spice_kernel,
        )
        self.ra, self.dec = self.track[0].ra, self.track[0].dec
        return self.track

    def refresh_track(self) -> str:
        """Look the body's track up and take it, keeping the track given
        where the lookup fails, so a run with a track pasted beside the body
        goes on with it when the service is down or refuses the body.
        Returns where the track came from: ``"looked up"`` or ``"given"``.
        A pointing with no track raises as :meth:`fetch_track` does."""
        if self.body is None:
            return "given"
        given = list(self.track)
        try:
            self.fetch_track()
        except Exception:
            if not given:
                raise
            self.track = given
            self.ra, self.dec = given[0].ra, given[0].dec
            return "given"
        return "looked up"

    def visibility(self) -> int:
        """As :meth:`PlanEntry.visibility`, after the body's track is looked
        up when none was given."""
        if not self.track and self.body is not None:
            self.fetch_track()
        return super().visibility()

    def visibility_in(
        self,
        begin: float | int | str | datetime,
        end: float | int | str | datetime,
    ) -> list[list[float]]:
        """As :meth:`PlanEntry.visibility_in`, after the body's track is looked
        up when none was given."""
        if not self.track and self.body is not None:
            self.fetch_track()
        return super().visibility_in(begin, end)
