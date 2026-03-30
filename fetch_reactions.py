"""
fetch_reactions.py  (simplified — daily data)
----------------------------------------------
CostelloeLabs — Real Time Reactions

Instead of intraday minute bars (unreliable, 30-day limit),
we use DAILY data to show how each asset moved on the day
of each macro release.

This is fully reliable, goes back years, and still tells
a compelling story: "On the day CPI beat expectations,
SPY fell 1.2%, TLT rose 0.8%, VIX spiked 15%..."

How to run:
    pip install yfinance pandas
    python fetch_reactions.py
"""

import sqlite3
import time
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf

DB_FILE = "macro.db"

ASSETS = [
    {"ticker": "SPY",      "label": "S&P 500",      "type": "equity"},
    {"ticker": "TLT",      "label": "20Y Treasury",  "type": "rates"},
    {"ticker": "^VIX",     "label": "VIX",           "type": "vol"},
    {"ticker": "EURUSD=X", "label": "EUR/USD",       "type": "fx"},
    {"ticker": "DX-Y.NYB", "label": "DXY",           "type": "fx"},
]

MACRO_EVENTS = [
    # ── 2025 ──
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2025-03-12", "release_time": "08:30", "actual": 2.8,  "forecast": 2.9,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2025-03-07", "release_time": "08:30", "actual": 151,  "forecast": 160,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2025-02-12", "release_time": "08:30", "actual": 3.0,  "forecast": 2.9,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2025-02-07", "release_time": "08:30", "actual": 143,  "forecast": 170,  "unit": "K"},
    {"event_type": "FOMC", "event_name": "Fed Rate Decision",   "release_date": "2025-01-29", "release_time": "14:00", "actual": 4.25, "forecast": 4.25, "unit": "%"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2025-01-15", "release_time": "08:30", "actual": 2.9,  "forecast": 2.9,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2025-01-10", "release_time": "08:30", "actual": 256,  "forecast": 165,  "unit": "K"},
    # ── 2024 ──
    {"event_type": "FOMC", "event_name": "Fed Rate Decision",   "release_date": "2024-12-18", "release_time": "14:00", "actual": 4.50, "forecast": 4.50, "unit": "%"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-12-06", "release_time": "08:30", "actual": 227,  "forecast": 220,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-11-13", "release_time": "08:30", "actual": 2.6,  "forecast": 2.6,  "unit": "% YoY"},
    {"event_type": "FOMC", "event_name": "Fed Rate Decision",   "release_date": "2024-11-07", "release_time": "14:00", "actual": 4.75, "forecast": 4.75, "unit": "%"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-11-01", "release_time": "08:30", "actual": 12,   "forecast": 113,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-10-10", "release_time": "08:30", "actual": 2.4,  "forecast": 2.3,  "unit": "% YoY"},
    {"event_type": "FOMC", "event_name": "Fed Rate Decision",   "release_date": "2024-09-18", "release_time": "14:00", "actual": 5.00, "forecast": 5.25, "unit": "%"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-09-06", "release_time": "08:30", "actual": 142,  "forecast": 165,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-09-11", "release_time": "08:30", "actual": 2.5,  "forecast": 2.6,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-08-02", "release_time": "08:30", "actual": 114,  "forecast": 185,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-08-14", "release_time": "08:30", "actual": 2.9,  "forecast": 3.0,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-06-07", "release_time": "08:30", "actual": 272,  "forecast": 182,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-06-12", "release_time": "08:30", "actual": 3.3,  "forecast": 3.4,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-05-03", "release_time": "08:30", "actual": 175,  "forecast": 243,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-05-15", "release_time": "08:30", "actual": 3.4,  "forecast": 3.4,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-04-05", "release_time": "08:30", "actual": 303,  "forecast": 214,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-04-10", "release_time": "08:30", "actual": 3.5,  "forecast": 3.4,  "unit": "% YoY"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-03-08", "release_time": "08:30", "actual": 275,  "forecast": 200,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-03-12", "release_time": "08:30", "actual": 3.2,  "forecast": 3.1,  "unit": "% YoY"},
    {"event_type": "FOMC", "event_name": "Fed Rate Decision",   "release_date": "2024-03-20", "release_time": "14:00", "actual": 5.50, "forecast": 5.50, "unit": "%"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-02-02", "release_time": "08:30", "actual": 353,  "forecast": 185,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-02-13", "release_time": "08:30", "actual": 3.1,  "forecast": 2.9,  "unit": "% YoY"},
    {"event_type": "FOMC", "event_name": "Fed Rate Decision",   "release_date": "2024-01-31", "release_time": "14:00", "actual": 5.50, "forecast": 5.50, "unit": "%"},
    {"event_type": "NFP",  "event_name": "Non-Farm Payrolls",   "release_date": "2024-01-05", "release_time": "08:30", "actual": 216,  "forecast": 170,  "unit": "K"},
    {"event_type": "CPI",  "event_name": "US CPI YoY",         "release_date": "2024-01-11", "release_time": "08:30", "actual": 3.4,  "forecast": 3.2,  "unit": "% YoY"},
]


# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
def setup_tables(conn):
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS macro_events (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type    TEXT NOT NULL,
            event_name    TEXT NOT NULL,
            release_date  TEXT NOT NULL,
            release_time  TEXT NOT NULL,
            actual        REAL,
            forecast      REAL,
            surprise      REAL,
            unit          TEXT,
            UNIQUE(event_type, release_date)
        )
    """)

    # Simplified: one row per event per asset
    # pct_change = (close - open) / open * 100 on the release day
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS market_reactions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id    INTEGER NOT NULL,
            ticker      TEXT    NOT NULL,
            label       TEXT    NOT NULL,
            asset_type  TEXT    NOT NULL,
            date        TEXT    NOT NULL,
            open        REAL,
            close       REAL,
            high        REAL,
            low         REAL,
            pct_change  REAL,
            FOREIGN KEY (event_id) REFERENCES macro_events(id),
            UNIQUE(event_id, ticker)
        )
    """)

    conn.commit()
    print("✓ Tables ready\n")


def save_events(conn):
    cursor = conn.cursor()
    saved = 0
    for evt in MACRO_EVENTS:
        surprise = None
        if evt["actual"] is not None and evt["forecast"] is not None:
            surprise = round(evt["actual"] - evt["forecast"], 4)
        cursor.execute("""
            INSERT OR IGNORE INTO macro_events
                (event_type, event_name, release_date, release_time,
                 actual, forecast, surprise, unit)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (evt["event_type"], evt["event_name"],
              evt["release_date"], evt["release_time"],
              evt["actual"], evt["forecast"], surprise, evt["unit"]))
        if cursor.rowcount > 0:
            saved += 1
    conn.commit()
    print(f"✓ {saved} new macro events saved\n")


# ─────────────────────────────────────────────
# FETCH DAILY DATA
# Simple, reliable, works for any date
# ─────────────────────────────────────────────
def fetch_day(ticker, date_str):
    """
    Fetches the OHLC for a single ticker on a single date.
    We fetch 5 days around the date to handle weekends/holidays
    then pick the closest trading day.

    Returns (open, close, high, low, pct_change) or None.
    """
    target = datetime.strptime(date_str, "%Y-%m-%d")

    # Fetch a window of days around the target
    start = (target - timedelta(days=3)).strftime("%Y-%m-%d")
    end   = (target + timedelta(days=3)).strftime("%Y-%m-%d")

    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval="1d",
            progress=False,
            auto_adjust=True,
        )

        if df.empty:
            return None

        # Flatten multi-level columns (newer yfinance returns (Close, SPY) etc)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        # Reset index to get a plain integer index
        # This completely avoids any datetime index arithmetic
        df = df.reset_index()

        # Convert the Date column to date strings so we can compare simply
        df["date_str"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

        # Try to find exact date first
        exact = df[df["date_str"] == date_str]
        if not exact.empty:
            row = exact.iloc[0]
        else:
            # Fall back to first available row in the window
            # (handles weekends/holidays — market was closed on that date)
            row = df.iloc[0]

        o = float(row["Open"])
        c = float(row["Close"])
        h = float(row["High"])
        l = float(row["Low"])

        if o == 0:
            return None

        pct = round(((c - o) / o) * 100, 4)
        return o, c, h, l, pct

    except Exception as e:
        print(f"    Error: {e}")
        return None


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n=== CostelloeLabs — Market Reactions Fetcher ===\n")
    print("Using daily OHLC data — works for all dates, no limits.\n")

    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    setup_tables(conn)
    save_events(conn)

    # Get all events
    cursor.execute("""
        SELECT id, event_type, event_name, release_date
        FROM macro_events
        ORDER BY release_date DESC
    """)
    events = cursor.fetchall()

    print(f"Fetching daily price moves for {len(events)} events × {len(ASSETS)} assets...\n")

    total_saved = 0

    for event_id, event_type, event_name, release_date in events:

        print(f"── {event_name} | {release_date}")

        for asset in ASSETS:
            ticker = asset["ticker"]
            label  = asset["label"]

            # Skip if already in DB
            cursor.execute("""
                SELECT COUNT(*) FROM market_reactions
                WHERE event_id = ? AND ticker = ?
            """, (event_id, ticker))
            if cursor.fetchone()[0] > 0:
                print(f"   {label:<18} already stored — skipping")
                continue

            result = fetch_day(ticker, release_date)

            if result is None:
                print(f"   {label:<18} ✗ no data")
                continue

            o, c, h, l, pct = result
            direction = "▲" if pct >= 0 else "▼"

            cursor.execute("""
                INSERT OR IGNORE INTO market_reactions
                    (event_id, ticker, label, asset_type, date,
                     open, close, high, low, pct_change)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (event_id, ticker, label, asset["type"],
                  release_date, o, c, h, l, pct))

            if cursor.rowcount > 0:
                total_saved += 1

            print(f"   {label:<18} {direction} {pct:+.2f}%  (open {o:.2f} → close {c:.2f})")

            time.sleep(0.3)  # be polite to Yahoo Finance

        conn.commit()
        print()

    # Summary
    cursor.execute("SELECT COUNT(*) FROM macro_events")
    n_ev = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM market_reactions")
    n_rx = cursor.fetchone()[0]

    cursor.execute("""
        SELECT e.event_type, COUNT(DISTINCT e.id), COUNT(r.id)
        FROM macro_events e
        LEFT JOIN market_reactions r ON r.event_id = e.id
        GROUP BY e.event_type ORDER BY e.event_type
    """)

    print("── Summary ──────────────────────────────")
    print(f"  {'Type':<8} {'Events':>7} {'Reactions':>10}")
    print(f"  {'-'*8} {'-'*7} {'-'*10}")
    for t, ev, rx in cursor.fetchall():
        print(f"  {t:<8} {ev:>7} {rx:>10}")
    print(f"\n  Total: {n_ev} events, {n_rx} reaction rows saved")

    conn.close()
    print("\n✓ Done! Restart app.py and hard-refresh your browser.\n")


if __name__ == "__main__":
    main()
