"""The roster as planner information: when each resource is rostered present.

A source that knows its shifts and breaks in advance can hand them to the
planner (planner information process ``roster``). They are the roster, not
what happens: the events ``PickerArrival`` and ``PickerDeparture`` that carry
them out are the same, so a planner that reads the roster knows the shift ends
and breaks that will come, as the warehouse's own plan does. A decision's
snapshot otherwise sees a break only once it is requested.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class RosterCalendar:
    """``arrivals``: (resource, time) of each rostered arrival; ``departures``:
    (resource, time, duration) of each rostered departure, a break with its
    duration or a shift end with None. As in ``PickerDeparture``, a resource
    leaves at its next free point at or after the time (a tour is never
    interrupted) and returns after the duration, or at its next arrival."""

    representation: ClassVar[str] = "roster_calendar"
    arrivals: tuple[tuple[int, float], ...]
    departures: tuple[tuple[int, float, float | None], ...]

    @classmethod
    def from_events(cls, events) -> RosterCalendar:
        from casim.events.operational_events import PickerArrival, PickerDeparture
        arrivals = tuple(sorted((int(e.picker_id), float(e.time)) for e in events
                                if type(e) is PickerArrival))
        departures = tuple(sorted(
            (int(e.picker_id), float(e.time),
             None if e.duration is None else float(e.duration))
            for e in events if type(e) is PickerDeparture))
        return cls(arrivals, departures)

    def absences(self, resource: int, after: float, horizon_s: float = 86400.0
                 ) -> list[tuple[float, float | None, float]]:
        """The resource's departures after ``after``, in time order: (time,
        duration or None, return time of a shift end: its next arrival, or the
        departure plus ``horizon_s`` if none is rostered)."""
        arrivals = sorted(t for r, t in self.arrivals if r == resource)
        result = []
        for r, time, duration in self.departures:
            if r != resource or time <= after:
                continue
            following = arrivals[bisect_right(arrivals, time):]
            back = following[0] if following else time + horizon_s
            result.append((time, duration, back))
        return result
