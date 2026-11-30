"""A run's "today" is UTC's, whatever the host's zone: a caller dating runs by UTC
is never refused a run dated today, nor served one as historical."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from tradingagents.dataflows import date_window
from tradingagents.graph.trading_graph import _validate_trade_date

# 01:30 UTC on 19 July is 18:30 on 18 July in Los Angeles.
INSTANT = datetime(2026, 7, 19, 1, 30, tzinfo=UTC)


class _LosAngelesHost(datetime):
    @classmethod
    def now(cls, tz=None):
        return INSTANT.astimezone(tz) if tz else INSTANT.astimezone(ZoneInfo("America/Los_Angeles")).replace(
            tzinfo=None)

    @classmethod
    def today(cls):
        return cls.now()


@pytest.fixture
def west_of_utc(monkeypatch):
    monkeypatch.setattr(date_window, "datetime", _LosAngelesHost)


@pytest.mark.unit
def test_today_is_utcs_on_a_host_behind_it(west_of_utc):
    assert date_window.get_current_date() == "2026-07-19"


@pytest.mark.unit
def test_a_run_dated_today_by_utc_is_neither_future_nor_historical(west_of_utc):
    assert _validate_trade_date("2026-07-19") == "2026-07-19"
    assert not date_window.is_historical("2026-07-19")
    assert date_window.is_historical("2026-07-18")
    with pytest.raises(ValueError, match="future"):
        _validate_trade_date("2026-07-20")
