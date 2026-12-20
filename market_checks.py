"""Offline price validation and event windows for the December 2026 snapshot."""
import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import market as m


EVENTS = {
    "NT 10-Q": ("2026-12-04 16:45:13", "2026-12-07",
                "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000095/0001045810-26-000095-index.htm"),
    "10-Q": ("2026-12-09 16:41:29", "2026-12-10",
             "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000101/0001045810-26-000101-index.html"),
}
FIELDS = ["Open", "High", "Low", "Close", "adjusted", "Volume"]


def validate(frame, ticker, calendar):
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    first = "2025-03-28" if ticker == "CRWV" else m.START
    expected = calendar[calendar >= pd.Timestamp(first)]
    if (dates.empty or dates.min() != pd.Timestamp(first) or dates.max() != pd.Timestamp(m.LAST)
            or not pd.DatetimeIndex(dates).equals(expected)):
        raise ValueError(f"{ticker}: missing, repeated, unsorted or out-of-window date")
    values = frame[FIELDS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{ticker}: missing, nonfinite or nonpositive price or volume")
    if ((frame.Low > frame[["Open", "Close"]].min(axis=1)) |
            (frame.High < frame[["Open", "Close"]].max(axis=1))).any():
        raise ValueError(f"{ticker}: invalid daily price range")


def read_cache():
    files = {t: m.DATA / f"{t}.csv" for t in m.SYMBOLS}
    frames = {t: pd.read_csv(path) for t, path in files.items()}
    calendar = pd.DatetimeIndex(frames["QQQ"].date)
    if (len(calendar) != 500 or not calendar.is_unique or not calendar.is_monotonic_increasing
            or (calendar.day_of_week > 4).any()):
        raise ValueError("Check the reference sessions against the frozen QQQ snapshot")
    audit = []
    for ticker, frame in frames.items():
        validate(frame, ticker, calendar)
        audit.append(dict(ticker=ticker, first=frame.date.iloc[0], last=frame.date.iloc[-1],
                          sessions=len(frame), sha256=hashlib.sha256(files[ticker].read_bytes()).hexdigest()))
    data = pd.concat([df.assign(ticker=t) for t, df in frames.items()], ignore_index=True)
    return data, pd.DataFrame(audit)


def reconcile(data):
    """Populate a missing database. Never silently replace divergent stored prices."""
    path = m.OUT / "market.sqlite"
    if not path.exists():
        m.snapshot()
    with closing(sqlite3.connect(path)) as db:
        saved = pd.read_sql_query("SELECT * FROM prices ORDER BY ticker, date", db)
        expected = data.sort_values(["ticker", "date"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(saved, expected, check_exact=True)
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
    return path


def event_windows(data):
    registry = {f["form"]: f for f in json.loads((m.ROOT / "filings.json").read_text())}
    prices = data.pivot(index="date", columns="ticker", values="adjusted")[m.SYMBOLS]
    volumes = data.pivot(index="date", columns="ticker", values="Volume")[m.SYMBOLS]
    rows = []
    for form, (accepted, expected, url) in EVENTS.items():
        day = registry[form]["filing_date"]
        if day != accepted[:10] or accepted[11:] <= "16:00:00":
            raise ValueError("Review the SEC timestamp and event baseline")
        pos = prices.index.get_loc(day)
        if prices.index[pos + 1] != expected:
            raise ValueError("Unexpected next trading session")
        typical = volumes.iloc[pos-19:pos+1].mean()
        for horizon in (1, 3, 5):
            end = prices.index[pos+horizon]
            window = prices.iloc[pos:pos+horizon+1]
            changes = window.iloc[-1] / window.iloc[0] - 1
            compounded = (1 + window.pct_change(fill_method=None).iloc[1:]).prod() - 1
            np.testing.assert_allclose(changes, compounded, atol=1e-12)
            multiple = volumes.iloc[pos+1:pos+horizon+1].mean() / typical
            for t in m.SYMBOLS:
                rows.append(dict(form=form, accepted_et=accepted, source_url=url, pdf=registry[form]["file"],
                                 ticker=t, sessions=horizon, baseline=day, end=end,
                                 start_adjusted=prices.loc[day,t], end_adjusted=prices.loc[end,t],
                                 total_return=changes[t], vs_qqq=changes[t]-changes.QQQ,
                                 vs_spy=changes[t]-changes.SPY, vs_smh=changes[t]-changes.SMH,
                                 volume_multiple=multiple[t], includes_next_event=(
                                     form == "NT 10-Q" and end >= EVENTS["10-Q"][1])))
    return pd.DataFrame(rows)
