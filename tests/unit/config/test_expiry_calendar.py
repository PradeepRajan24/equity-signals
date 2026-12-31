from datetime import date
import pytest
from src.config.expiry_calendar import (
    ExpiryType,
    get_expiry_type,
    is_expiry_day,
    days_until_expiry,
)


def test_thursday_is_weekly_nifty_expiry():
    # 2024-01-04 = Thursday, not last Thursday of month
    assert get_expiry_type(date(2024, 1, 4)) == ExpiryType.WEEKLY_NIFTY


def test_last_thursday_is_monthly_expiry():
    # 2024-01-25 = last Thursday of January 2024
    assert get_expiry_type(date(2024, 1, 25)) == ExpiryType.MONTHLY


def test_wednesday_is_banknifty_expiry():
    assert get_expiry_type(date(2024, 1, 3)) == ExpiryType.WEEKLY_BANKNIFTY


def test_monday_is_no_expiry():
    assert get_expiry_type(date(2024, 1, 1)) == ExpiryType.NONE


def test_is_expiry_day_true_for_thursday():
    assert is_expiry_day(date(2024, 1, 4)) is True


def test_is_expiry_day_false_for_tuesday():
    assert is_expiry_day(date(2024, 1, 2)) is False


def test_days_until_expiry_on_expiry_day_is_zero():
    thursday = date(2024, 1, 4)
    assert days_until_expiry(thursday) == 0


def test_days_until_expiry_from_monday_is_three():
    monday = date(2024, 1, 1)
    assert days_until_expiry(monday) == 3


def test_days_until_expiry_from_friday_is_six():
    friday = date(2024, 1, 5)
    assert days_until_expiry(friday) == 6
