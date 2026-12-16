"""Visit windows: when each visit of a target may begin.

A target observed at set times, such as a variable star visited at log-spaced
intervals or a field revisited every six hours, is one request with a list of
:class:`VisitWindow`: each visit's science collection begins within its
window, and the visits are taken in order. The schedulers place each visit in
its window and dispatch selects the target only while an unvisited window is
open.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from ..common import unixtime_from


class VisitWindow(BaseModel):
    """When one visit of a target may begin collecting science, and, where
    the visit differs from the target's own request, where it points and
    the roll it asks for."""

    model_config = ConfigDict(frozen=True)

    start: float = Field(
        description="Earliest time (Unix seconds) the visit's collection may begin"
    )
    deadline: float = Field(
        description="Latest time (Unix seconds) the visit's collection may begin"
    )
    ra: float | None = Field(
        default=None,
        ge=0.0,
        lt=360.0,
        description=(
            "Right ascension this visit points at, in degrees, where it differs "
            "from the target's, as a moving target's does; set with dec"
        ),
    )
    dec: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Declination this visit points at, in degrees; set with ra",
    )
    roll_deg: float | None = Field(
        default=None,
        description=(
            "The instrument roll this visit asks for, in degrees, in place of "
            "the target's request; not with roll_offset_deg"
        ),
    )
    roll_offset_deg: float | None = Field(
        default=None,
        description=(
            "The offset from the power-optimal roll this visit asks for, in "
            "degrees, in place of the target's request; not with roll_deg"
        ),
    )

    @field_validator("start", "deadline", mode="before")
    @classmethod
    def _coerce_time(cls, v: float | int | str | datetime) -> float:
        """Accept Unix timestamps, datetimes or ISO-8601 strings."""
        return unixtime_from(v)

    @field_serializer("start", "deadline")
    def _serialize_time(self, v: float) -> str:
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @model_validator(mode="after")
    def _ordered(self) -> VisitWindow:
        if self.deadline < self.start:
            raise ValueError("a visit window's deadline must not be before its start")
        if (self.ra is None) != (self.dec is None):
            raise ValueError("a visit window's pointing needs both ra and dec")
        if self.roll_deg is not None and self.roll_offset_deg is not None:
            raise ValueError(
                "a visit window asks for a roll or an offset from the optimum, not both"
            )
        return self

    @property
    def own_request(self) -> bool:
        """Whether the visit points or rolls differently from its target."""
        return (
            self.ra is not None
            or self.roll_deg is not None
            or self.roll_offset_deg is not None
        )

    def contains(self, utime: float) -> bool:
        """Whether a visit may begin collecting at ``utime``."""
        return self.start <= utime <= self.deadline


def visit_windows(
    starts: Sequence[float | int | str | datetime], slack_seconds: float
) -> list[VisitWindow]:
    """Windows opening at each of ``starts`` for ``slack_seconds``."""
    if slack_seconds < 0.0:
        raise ValueError("slack_seconds must not be negative")
    return [
        VisitWindow(
            start=unixtime_from(start), deadline=unixtime_from(start) + slack_seconds
        )
        for start in starts
    ]


def cadence_windows(
    first: float | int | str | datetime,
    interval_seconds: float,
    count: int,
    slack_seconds: float,
) -> list[VisitWindow]:
    """``count`` windows a fixed ``interval_seconds`` apart from ``first``,
    each open for ``slack_seconds``: a cadence with a fixed first epoch."""
    if interval_seconds <= 0.0:
        raise ValueError("interval_seconds must be positive")
    if count < 1:
        raise ValueError("count must be at least 1")
    begin = unixtime_from(first)
    return visit_windows(
        [begin + k * interval_seconds for k in range(count)], slack_seconds
    )


class VisitSeries(BaseModel):
    """Visits a fixed interval apart whose first visit is not fixed in time.

    The scheduler places the first visit. Visit ``k`` after it may then begin
    collecting from ``k`` intervals after the first visit's collection began,
    for ``slack_seconds``: the series keeps its phase from the first visit,
    so one visit taken late in its slack does not move the visits after it.

    Use :func:`cadence_windows` instead where the first epoch is part of the
    request, and a category's ``cadence_seconds`` where only a minimum
    spacing matters.
    """

    model_config = ConfigDict(frozen=True)

    interval_seconds: float = Field(
        gt=0.0, description="Seconds from the start of one visit to the next"
    )
    count: int = Field(ge=2, description="How many visits the series has")
    slack_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="How long after its due time a later visit may still begin",
    )
    earliest_start: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Earliest time (Unix seconds) the first visit may begin",
    )
    deadline: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Latest time (Unix seconds) the first visit may begin",
    )

    @field_validator("earliest_start", "deadline", mode="before")
    @classmethod
    def _coerce_time(cls, v: float | int | str | datetime | None) -> float | None:
        """Accept Unix timestamps, datetimes or ISO-8601 strings."""
        return None if v is None else unixtime_from(v)

    @field_serializer("earliest_start", "deadline")
    def _serialize_time(self, v: float | None) -> str | None:
        if v is None:
            return None
        return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()

    @model_validator(mode="after")
    def _ordered(self) -> VisitSeries:
        if self.slack_seconds >= self.interval_seconds:
            raise ValueError("a series' slack must be shorter than its interval")
        if (
            self.earliest_start is not None
            and self.deadline is not None
            and self.deadline < self.earliest_start
        ):
            raise ValueError("a series' deadline must not be before its start")
        return self

    def later_windows(self, anchor: float) -> list[VisitWindow]:
        """The windows of the visits after the first, for a first visit whose
        collection began at ``anchor``."""
        return visit_windows(
            [anchor + k * self.interval_seconds for k in range(1, self.count)],
            self.slack_seconds,
        )

    def first_visit_spans(
        self, visible: Sequence[tuple[float, float]], seconds: float
    ) -> list[tuple[float, float]]:
        """When the first visit may begin so that every visit of the series
        can begin in its window with ``seconds`` of visibility ahead of it,
        given the spans the target is ``visible`` in. Sorted, not overlapping."""
        starts = sorted(
            (float(a), float(b) - seconds)
            for a, b in visible
            if float(b) - seconds >= float(a)
        )
        spans = starts
        for k in range(1, self.count):
            shift = k * self.interval_seconds
            due = [(a - shift - self.slack_seconds, b - shift) for a, b in starts]
            spans = _both(spans, _merged(due))
        if self.earliest_start is not None or self.deadline is not None:
            lo = -float("inf") if self.earliest_start is None else self.earliest_start
            hi = float("inf") if self.deadline is None else self.deadline
            spans = _both(spans, [(lo, hi)])
        return spans


def _merged(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """``spans`` sorted, with those that touch or overlap joined."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _both(
    one: Sequence[tuple[float, float]], two: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """The times in both of two sorted lists of spans."""
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(one) and j < len(two):
        lo, hi = max(one[i][0], two[j][0]), min(one[i][1], two[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if one[i][1] < two[j][1]:
            i += 1
        else:
            j += 1
    return out
