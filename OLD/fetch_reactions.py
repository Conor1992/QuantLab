"""
fetch_reactions.py
------------------
Step 6 of Real Time Reactions — Costello Labs

What this script does:
  1. Adds two new tables to macro.db:
       - macro_events    : the date/time of each macro release + actual vs forecast
       - market_prices   : intraday 1-minute OHLCV bars for SPY, EURUSD, TLT, VIX, DXY

  2. Populates macro_events with recent CPI, NFP and Fed rate decision dates
     (hardcoded to start — in Step 7 we'll pull these automatically)

  3. For each event, fetches ±4 hours of 1-minute price data from Yahoo Finance
     for all 5 assets and saves to market_prices

How to run:
  pip install yfinance
  python fetch_reactions.py

NOTE: Yahoo Finance rate-limits aggressive requests.
      This script fetches one asset at a time with a short pause between calls.
"""

import sqlite3
import time
from datetime import datetime, timedelta
import yfinance as yf

DB_FILE = "macro.db"

# ─────────────────────────────────────────────
# ASSET CATALOGUE
# ticker    = Yahoo Finance symbol
# label     = human readable name for the UI
# type      = category for colour-coding in chart
# ─────────────────────────────────────────────
ASSETS = [
    {"ticker": "SPY",      "label": "S&P 500 (SPY)",    "type": "equity"},
    {"ticker": "EURUSD=X", "label": "EUR/USD",           "type": "fx"},
    {"ticker": "TLT",      "label": "20Y Treasury (TLT)","type": "rates"},
    {"ticker": "^VIX",     "label": "VIX",               "type": "vol"},
    {"ticker": "DX-Y.NYB", "label": "DXY (USD Index)",   "type": "fx"},
]

# ─────────────────────────────────────────────
# MACRO EVENTS
# These are the events we want to study.
# release_time is Eastern Time (ET) — US market standard.
#
# actual   = the number that was released
# forecast = what the market expected (consensus)
# surprise = actual - forecast (positive = beat, negative = miss)
#
# We hardcode recent events to start.
# In a later step we'll pull these from an API automatically.
# ─────────────────────────────────────────────
MACRO_EVENTS = [
    # CPI releases 2024
    {
        "event_type":    "CPI",
        "event_name":    "US CPI YoY",
        "release_date":  "2024-01-11",
        "release_time":  "08:30",
        "actual":        3.4,
        "forecast":      3.2,
        "unit":          "% YoY",
    },
    {
        "event_type":    "CPI",
        "event_name":    "US CPI YoY",
        "release_date":  "2024-02-13",
        "release_time":  "08:30",
        "actual":        3.1,
        "forecast":      2.9,
        "unit":          "% YoY",
    },
    {
        "event_type":    "CPI",
        "event_name":    "US CPI YoY",
        "release_date":  "2024-03-12",
        "release_time":  "08:30",
        "actual":        3.2,
        "forecast":      3.1,
        "unit":          "% YoY",
    },
    {
        "event_type":    "CPI",
        "event_name":    "US CPI YoY",
        "release_date":  "2024-04-10",
        "release_time":  "08:30",
        "actual":        3.5,
        "forecast":      3.4,
        "unit":          "% YoY",
    },
    {
        "event_type":    "CPI",
        "event_name":    "US CPI YoY",
        "release_date":  "2024-05-15",
        "release_time":  "08:30",
        "actual":        3.4,
        "forecast":      3.4,
        "unit":          "% YoY",
    },
    {
        "event_type":    "CPI",
        "event_name":    "US CPI YoY",
        "release_date":  "2024-06-12",
        "release_time":  "08:30",
        "actual":        3.3,
        "forecast":      3.4,
        "unit":          "% YoY",
    },
    # NFP releases 2024
    {
        "event_type":    "NFP",
        "event_name":    "Non-Farm Payrolls",
        "release_date":  "2024-01-05",
        "release_time":  "08:30",
        "actual":        216,
        "forecast":      170,
        "unit":          "K jobs",
    },
    {
        "event_type":    "NFP",
        "event_name":    "Non-Farm Payrolls",
        "release_date":  "2024-02-02",
        "release_time":  "08:30",
        "actual":        353,
        "forecast":      185,
        "unit":          "K jobs",
    },
    {
        "event_type":    "NFP",
        "event_name":    "Non-Farm Payrolls",
        "release_date":  "2024-03-08",
        "release_time":  "08:30",
        "actual":        275,
        "forecast":      200,
        "unit":          "K jobs",
    },
    {
        "event_type":    "NFP",
        "event_name":    "Non-Farm Payrolls",
        "release_date":  "2024-04-05",
        "release_time":  "08:30",
        "actual":        303,
        "forecast":      214,
        "unit":          "K jobs",
    },
    {
        "event_type":    "NFP",
        "event_name":    "Non-Farm Payrolls",
        "release_date":  "2024-05-03",
        "release_time":  "08:30",
        "actual":        175,
        "forecast":      243,
        "unit":          "K jobs",
    },
    {
        "event_type":    "NFP",
        "event_name":    "Non-Farm Payrolls",
        "release_date":  "2024-06-07",
        "release_time":  "08:30",
        "actual":        272,
        "forecast":      182,
        "unit":          "K jobs",
    },
    # Fed rate decisions 2024
    {
        "event_type":    "FOMC",
        "event_name":    "Fed Rate Decision",
        "release_date":  "2024-01-31",
        "release_time":  "14:00",
        "actual":        5.50,
        "forecast":      5.50,
        "unit":          "%",
    },
    {
        "event_type":    "FOMC",
        "event_name":    "Fed Rate Decision",
        "release_date":  "2024-03-20",
        "release_time":  "14:00",
        "actual":        5.50,
        "forecast":      5.50,
        "unit":          "%",
    },
    {
        "event_type":    "FOMC",
        "event_name":    "Fed Rate Decision",
        "release_date":  "2024-09-18",
        "release_time":  "14:00",
        "actual":        5.00,
        "forecast":      5.25,
        "unit":          "%",
    },
    {
        "event_type":    "FOMC",
        "event_name":    "Fed Rate Decision",
        "release_date":  "2024-11-07",
        "release_time":  "14:00",
        "actual":        4.75,
        "forecast":      4.75,
        "unit":          "%",
    },
    {
        "event_type":    "FOMC",
        "event_name":    "Fed Rate Decision",
        "release_date":  "2024-12-18",
        "release_time":  "14:00",
        "actual":        4.50,
        "forecast":      4.50,
        "unit":          "%",
    },
]


# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────
def setup_tables(conn):
    """
    Creates two new tables.

    macro_events: one row per release
      - surprise = actual - forecast
        This is the key number — markets react to surprises,
        not the absolute level. A CPI of 3.2% means nothing
        unless we know the market expected 3.0% (surprise: +0.2)

    market_prices: one row per minute per asset per event
      - we store price_close (the closing price of each 1-min bar)
      - minutes_from_event: negative = before, 0 = at release, positive = after
        This lets us easily query "how did SPY move in the 30 min after NFP"
    """
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS macro_events (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type    TEXT    NOT NULL,   -- CPI, NFP, FOMC
            event_name    TEXT    NOT NULL,   -- human label
            release_date  TEXT    NOT NULL,   -- YYYY-MM-DD
            release_time  TEXT    NOT NULL,   -- HH:MM ET
            actual        REAL,
            forecast      REAL,
            surprise      REAL,              -- actual - forecast
            unit          TEXT,
            UNIQUE(event_type, release_date)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS market_prices (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id          INTEGER NOT NULL,
            ticker            TEXT    NOT NULL,
            datetime_utc      TEXT    NOT NULL,
            minutes_from_event REAL   NOT NULL,
            price_close       REAL    NOT NULL,
            price_pct_change  REAL,           -- % change from price at t=0
            FOREIGN KEY (event_id) REFERENCES macro_events(id),
            UNIQUE(event_id, ticker, datetime_utc)
        )
    """)

    # Index makes the reaction queries much faster
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_market_prices_event
        ON market_prices(event_id, ticker)
    """)

    conn.commit()
    print("✓ Tables ready: macro_events, market_prices\n")


# ─────────────────────────────────────────────
# SAVE EVENTS
# ─────────────────────────────────────────────
def save_events(conn):
    """Inserts all macro events into the DB."""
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
        """, (
            evt["event_type"], evt["event_name"],
            evt["release_date"], evt["release_time"],
            evt["actual"], evt["forecast"], surprise, evt["unit"]
        ))
        if cursor.rowcount > 0:
            saved += 1

    conn.commit()
    print(f"✓ {saved} macro events saved\n")
    return saved


# ─────────────────────────────────────────────
# FETCH INTRADAY PRICES
# ─────────────────────────────────────────────
def fetch_intraday(ticker, date_str, release_time_str, window_hours=4):
    """
    Fetches 1-minute bars for `ticker` around a release.

    yfinance's 1-minute data only goes back ~30 days.
    For historical events we use hourly data instead (goes back further).

    We fetch a window of ±window_hours around the release time.
    Returns a DataFrame with columns: Datetime, Close
    """
    release_dt = datetime.strptime(
        f"{date_str} {release_time_str}", "%Y-%m-%d %H:%M"
    )

    start = release_dt - timedelta(hours=window_hours)
    end   = release_dt + timedelta(hours=window_hours)

    # yfinance 1m data only available for last ~30 days
    # For older events, fall back to 1h interval
    days_ago = (datetime.now() - release_dt).days
    interval = "1m" if days_ago <= 29 else "1h"

    try:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d %H:%M:%S"),
            end=end.strftime("%Y-%m-%d %H:%M:%S"),
            interval=interval,
            progress=False,
            auto_adjust=True,
        )

        if df.empty:
            return None, interval

        # Flatten multi-level columns if present (yfinance sometimes returns them)
        if isinstance(df.columns, type(df.columns)) and hasattr(df.columns, 'levels'):
            df.columns = df.columns.droplevel(1)

        df = df[["Close"]].copy()
        df.index = df.index.tz_localize(None) if df.index.tzinfo else df.index
        return df, interval

    except Exception as e:
        print(f"    Warning: could not fetch {ticker}: {e}")
        return None, interval


# ─────────────────────────────────────────────
# SAVE PRICES
# ─────────────────────────────────────────────
def save_prices(conn, event_id, ticker, df, release_dt):
    """
    Saves price rows for one asset around one event.

    Key calculation: minutes_from_event
      We find the price at t=0 (the bar closest to release time)
      then express every bar as % change from that baseline.
      This normalises across assets — SPY, VIX and EURUSD are
      all on very different price scales, but % change is comparable.
    """
    cursor = conn.cursor()

    # Find the row closest to the release time
    df.index = df.index.tz_localize(None) if hasattr(df.index, 'tz') and df.index.tz else df.index
    release_naive = release_dt.replace(tzinfo=None)

    time_diffs = abs(df.index - release_naive)
    closest_idx = time_diffs.argmin()
    base_price = float(df.iloc[closest_idx]["Close"])

    if base_price == 0:
        return 0

    saved = 0
    for dt, row in df.iterrows():
        price = float(row["Close"])
        if price is None or price != price:   # skip NaN
            continue

        minutes = (dt - release_naive).total_seconds() / 60
        pct_change = ((price - base_price) / base_price) * 100

        cursor.execute("""
            INSERT OR IGNORE INTO market_prices
                (event_id, ticker, datetime_utc, minutes_from_event,
                 price_close, price_pct_change)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            event_id,
            ticker,
            dt.isoformat(),
            round(minutes, 2),
            round(price, 6),
            round(pct_change, 6),
        ))
        if cursor.rowcount > 0:
            saved += 1

    conn.commit()
    return saved


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n=== Real Time Reactions — Market Prices Fetcher ===\n")

    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    setup_tables(conn)
    save_events(conn)

    # Get all events from DB (includes their auto-incremented IDs)
    cursor.execute("""
        SELECT id, event_type, event_name, release_date, release_time
        FROM macro_events
        ORDER BY release_date
    """)
    events = cursor.fetchall()

    print(f"Fetching market prices for {len(events)} events × {len(ASSETS)} assets...\n")
    print("Note: 1-minute data only available for events in the last 30 days.")
    print("Older events will use hourly bars instead.\n")

    total_rows = 0

    for event_id, event_type, event_name, release_date, release_time in events:
        release_dt = datetime.strptime(
            f"{release_date} {release_time}", "%Y-%m-%d %H:%M"
        )
        print(f"── {event_name} | {release_date} {release_time} ET")

        for asset in ASSETS:
            ticker = asset["ticker"]
            label  = asset["label"]

            # Check if we already have data for this event+ticker
            cursor.execute("""
                SELECT COUNT(*) FROM market_prices
                WHERE event_id = ? AND ticker = ?
            """, (event_id, ticker))
            existing = cursor.fetchone()[0]

            if existing > 0:
                print(f"   {label:<30} already have {existing} rows — skipping")
                continue

            df, interval = fetch_intraday(ticker, release_date, release_time)

            if df is None or df.empty:
                print(f"   {label:<30} no data available")
                continue

            rows_saved = save_prices(conn, event_id, ticker, df, release_dt)
            print(f"   {label:<30} {rows_saved} rows saved ({interval} bars)")

            # Be polite to Yahoo Finance — don't hammer the API
            time.sleep(0.5)

        total_rows += 1
        print()

    # Summary
    cursor.execute("SELECT COUNT(*) FROM macro_events")
    n_events = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM market_prices")
    n_prices = cursor.fetchone()[0]

    cursor.execute("""
        SELECT e.event_type, COUNT(DISTINCT e.id), COUNT(p.id)
        FROM macro_events e
        LEFT JOIN market_prices p ON p.event_id = e.id
        GROUP BY e.event_type
    """)
    by_type = cursor.fetchall()

    print("── Summary ───────────────────────────────────────────")
    print(f"  {'Type':<8} {'Events':>8} {'Price rows':>12}")
    print(f"  {'-'*8} {'-'*8} {'-'*12}")
    for event_type, n_ev, n_pr in by_type:
        print(f"  {event_type:<8} {n_ev:>8} {n_pr:>12,}")
    print(f"\n  Total: {n_events} events, {n_prices:,} price rows")

    conn.close()
    print("\n✓ Done! Restart app.py and visit http://localhost:5000\n")


if __name__ == "__main__":
    main()
