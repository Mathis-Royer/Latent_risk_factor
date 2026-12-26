"""Tests for the Tiingo download script: quota messages, stock selection, progress file, price filter."""

import json
import os
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import download_tiingo as dt


class _Resp:
    status_code = 200

    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return json.loads(self.text)


def test_quota_text_is_not_read_as_no_data() -> None:
    """A plain-text quota answer must never look like a finished ticker."""
    msg = "Error: You have run over your 500 symbol look up for this month."
    with patch.object(dt.requests, "get", return_value=_Resp(msg)):
        df, status = dt.fetch_ticker_prices("AAA", "k" * 8)
    assert df is None and status == "rate_limited"


def test_message_sent_as_an_object_is_not_a_price_table() -> None:
    """The vendor also sends its messages as a JSON object, with the same HTTP 200."""
    for text, expected in (('{"detail": "Request was throttled: hourly limit."}', "rate_limited"),
                           ('{"detail": "Internal problem."}', "error")):
        with patch.object(dt.requests, "get", return_value=_Resp(text)):
            df, status = dt.fetch_ticker_prices("AAA", "k" * 8)
        assert df is None and status == expected


def test_empty_answer_is_no_data() -> None:
    """An empty body still means that the vendor holds no price."""
    with patch.object(dt.requests, "get", return_value=_Resp("[]")):
        df, status = dt.fetch_ticker_prices("AAA", "k" * 8)
    assert status == "ok" and df is not None and df.empty


def test_quota_on_every_key_does_not_mark_complete(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """When all keys are exhausted the ticker stays to be downloaded."""
    prog = dt.ProgressTracker(str(tmp_path / "p.json"))
    with patch.object(dt, "fetch_ticker_prices", return_value=(None, "rate_limited")):
        dt.phase_prices(str(tmp_path), pd.DataFrame({"ticker": ["AAA"]}), dt.KeyRotator(["a" * 8, "b" * 8]), prog)
    assert not prog.is_complete("AAA")


def test_select_common_stocks_keeps_dead_and_drops_warrants() -> None:
    """Dead stocks stay; warrants, units and short listings go."""
    rows = [("DEAD", "NYSE", "2001-01-01", "2010-01-01"), ("ABCDW", "NASDAQ", "2010-01-01", "2020-01-01"),
            ("XY-WS", "NYSE", "2010-01-01", "2020-01-01"), ("NEW", "NYSE", "2025-01-01", "2026-01-01"),
            ("BRK-B", "NYSE", "1996-01-01", "2026-01-01")]
    df = pd.DataFrame(rows, columns=["ticker", "exchange", "startDate", "endDate"])
    assert dt.select_common_stocks(df)["ticker"].tolist() == ["DEAD", "BRK-B"]


def test_failed_companies_are_downloaded_too() -> None:
    """Silicon Valley Bank ends as SIVBQ over the counter; a foreign line, a fund and a price in yuan stay out."""
    rows = [("AAPL", "NASDAQ", "Stock", "USD"), ("SIVBQ", "PINK", "Stock", "USD"), ("ABCD", "EXPM", "Stock", "USD"),
            ("SBNY", "PINK", "Stock", "USD"), ("NSRGY", "PINK", "Stock", "USD"), ("QQQ", "NASDAQ", "ETF", "USD"),
            ("600000", "SHG", "Stock", "CNY")]
    df = pd.DataFrame(rows, columns=["ticker", "exchange", "assetType", "priceCurrency"])
    kept = {k: df["ticker"][dt.is_wanted(df, k)].tolist() for k in ("none", "likely", "all")}
    assert kept == {"none": ["AAPL"], "likely": ["AAPL", "SIVBQ", "ABCD"], "all": ["AAPL", "SIVBQ", "ABCD", "SBNY"]}


def test_corrupt_progress_is_kept_aside(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A truncated progress file must not crash the script nor be destroyed."""
    path = tmp_path / "p.json"
    path.write_text('{"AAA": {"status"')
    prog = dt.ProgressTracker(str(path))
    prog.mark_complete("BBB", "2020-01-01")
    assert os.path.exists(str(path) + ".corrupt") and dt.ProgressTracker(str(path)).is_complete("BBB")


def test_price_filter_uses_the_price_of_the_day(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A stock that split a lot later is kept; a real penny stock is removed."""
    raw = tmp_path / "tiingo_raw"
    raw.mkdir()
    dates = pd.bdate_range("2000-01-03", periods=600)
    for name, close, adj in (("SPLIT", 20.0, 0.05), ("PENNY", 0.5, 5.0)):
        pd.DataFrame({"date": dates, "close": np.full(600, close), "adjClose": np.full(600, adj),
                      "volume": np.full(600, 1000)}).to_parquet(raw / f"{name}.parquet")
    (tmp_path / "tiingo_meta").mkdir()
    mgr = dt.PermnoManager(str(tmp_path / "tiingo_meta" / "ticker_to_permno.json"))
    dt.phase_merge(str(tmp_path), mgr, min_price=1.0)
    df = pd.read_parquet(tmp_path / "tiingo_us_equities.parquet")
    assert df["permno"].unique().tolist() == [mgr.mapping["SPLIT"]] and len(df) == 600
