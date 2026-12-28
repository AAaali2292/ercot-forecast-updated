"""US market holidays, for the hybrid model's "off day" flag.

Power demand on a public holiday looks like a weekend: offices and factories shut,
so the day-ahead price falls. Treating such days as ordinary weekdays made the hybrid
forecast ~$9-11/MWh too high on Thanksgiving 2026 and ~$7.50 too high on Christmas.

The list is the six NERC holidays (the standard US power-industry holiday set)
plus the Friday after Thanksgiving. A NERC holiday that falls on a Sunday is observed
on the Monday; a Saturday holiday is not moved (it is already a weekend day).
Computed from calendar rules, so no extra package and no network call.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday (Mon=0) of a month; n=-1 for the last one."""
    if n > 0:
        d = dt.date(year, month, 1)
        d += dt.timedelta(days=(weekday - d.weekday()) % 7)
        return d + dt.timedelta(weeks=n - 1)
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


@lru_cache(maxsize=None)
def market_holidays(year: int) -> frozenset:
    thanksgiving = _nth_weekday(year, 11, 3, 4)            # 4th Thursday of November
    nerc = [
        dt.date(year, 1, 1),                               # New Year's Day
        _nth_weekday(year, 5, 0, -1),                      # Memorial Day
        dt.date(year, 7, 4),                               # Independence Day
        _nth_weekday(year, 9, 0, 1),                       # Labor Day
        thanksgiving,                                      # Thanksgiving
        dt.date(year, 12, 25),                             # Christmas Day
    ]
    days = set(nerc)
    days |= {d + dt.timedelta(days=1) for d in nerc if d.weekday() == 6}  # Sunday -> Monday
    days.add(thanksgiving + dt.timedelta(days=1))          # Friday after Thanksgiving
    return frozenset(days)


def is_holiday(d: dt.date) -> bool:
    return d in market_holidays(d.year)


def is_off_day(d: dt.date) -> bool:
    """Weekend or market holiday: the day behaves like a weekend for power demand."""
    return d.weekday() >= 5 or is_holiday(d)
