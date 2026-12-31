"""
F&O expiry calendar for Indian markets.

Weekly expiry schedule (post-SEBI 2024 staggering):
  Thursday: Nifty 50, Nifty Midcap Select, Nifty Financial Services
  Wednesday: Bank Nifty (moved from Thursday in 2024)

Monthly expiry: last Thursday of each month (all index contracts).
"""

from datetime import date, timedelta
from enum import Enum


class ExpiryType(str, Enum):
    WEEKLY_NIFTY     = "weekly_nifty"
    WEEKLY_BANKNIFTY = "weekly_banknifty"
    MONTHLY          = "monthly"
    NONE             = "none"


def get_expiry_type(dt: date) -> ExpiryType:
    """Return the expiry type for a given trading date."""
    weekday = dt.weekday()   # Monday=0, Thursday=3, Wednesday=2

    if weekday == 2:
        return ExpiryType.WEEKLY_BANKNIFTY

    if weekday != 3:
        return ExpiryType.NONE

    # It's Thursday — check if it's the last Thursday of the month
    next_thursday = dt + timedelta(weeks=1)
    if next_thursday.month != dt.month:
        return ExpiryType.MONTHLY

    return ExpiryType.WEEKLY_NIFTY


def is_expiry_day(dt: date) -> bool:
    """True if the date is any F&O expiry day (Thursday or Wednesday)."""
    return get_expiry_type(dt) != ExpiryType.NONE


def days_until_expiry(dt: date) -> int:
    """
    Days until the next Thursday expiry.
    Returns 0 on expiry day, 1 the day before, etc.
    Maximum value is 6 (Friday after expiry).
    """
    days_ahead = 3 - dt.weekday()   # Thursday = weekday 3
    if days_ahead < 0:
        days_ahead += 7
    return days_ahead
