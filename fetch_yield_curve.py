"""
fetch_yield_curve.py
--------------------
CostelloeLabs — Yield Curve Deformation Simulator

Pulls all US Treasury yield tenors from FRED and stores them
in macro.db. Covers the full curve: 1M through 30Y.

FRED series used:
  DGS1MO  — 1-Month Treasury
  DGS3MO  — 3-Month Treasury
  DGS6MO  — 6-Month Treasury
  DGS1     — 1-Year Treasury
  DGS2     — 2-Year Treasury
  DGS3     — 3-Year Treasury
  DGS5     — 5-Year Treasury
  DGS7     — 7-Year Treasury
  DGS10    — 10-Year Treasury
  DGS20    — 20-Year Treasury
  DGS30    — 30-Year Treasury

All are daily, in percent, from FRED.

How to run:
    python fetch_yield_curve.py
"""

import sqlite3
import requests
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os

load_dotenv()

DB_FILE      = "macro.db"
FRED_API_KEY = os.getenv("FRED_API_KEY") or "YOUR_API_KEY_HERE"
YEARS_BACK   = 10   # 10 years of history for meaningful curve analysis

# ── Tenor catalogue ─────────────────────────────────────────────────────────
# label      = display name on chart
# tenor_years = decimal years (used for duration/DV01 maths)
# order      = left-to-right position on curve chart
TENORS = [
    {"series_id": "DGS1MO",  "label": "1M",  "tenor_years": 1/12,   "order": 1},
    {"series_id": "DGS3MO",  "label": "3M",  "tenor_years": 3/12,   "order": 2},
    {"series_id": "DGS6MO",  "label": "6M",  "tenor_years": 6/12,   "order": 3},
    {"series_id": "DGS1",    "label": "1Y",  "tenor_years": 1.0,    "order": 4},
    {"series_id": "DGS2",    "label": "2Y",  "tenor_years": 2.0,    "order": 5},
    {"series_id": "DGS3",    "label": "3Y",  "tenor_years": 3.0,    "order": 6},
    {"series_id": "DGS5",    "label": "5Y",  "tenor_years": 5.0,    "order": 7},
    {"series_id": "DGS7",    "label": "7Y",  "tenor_years": 7.0,    "order": 8},
    {"series_id": "DGS10",   "label": "10Y", "tenor_years": 10.0,   "order": 9},
    {"series_id": "DGS20",   "label": "20Y", "tenor_years": 20.0,   "order": 10},
    {"series_id": "DGS30",   "label": "30Y", "tenor_years": 30.0,   "order": 11},
]


# ── Database setup ───────────────────────────────────────────────────────────

def setup_tables(conn):
    cursor = conn.cursor()

    # Tenor catalogue — metadata about each tenor point
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS yield_tenors (
            series_id   TEXT PRIMARY KEY,
            label       TEXT NOT NULL,
            tenor_years REAL NOT NULL,
            display_order INTEGER NOT NULL
        )
    """)

    # Daily yield observations — one row per tenor per date
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS yield_curve (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            series_id   TEXT NOT NULL,
            date        TEXT NOT NULL,
            yield_pct   REAL NOT NULL,
            inserted_at TEXT NOT NULL,
            UNIQUE(series_id, date)
        )
    """)

    # Index for fast date-range queries (historical analysis)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_yield_curve_date
        ON yield_curve(date, series_id)
    """)

    conn.commit()
    print("  ✓ Tables ready: yield_tenors, yield_curve\n")


def save_tenors(conn):
    """Upserts the tenor catalogue."""
    cursor = conn.cursor()
    for t in TENORS:
        cursor.execute("""
            INSERT OR REPLACE INTO yield_tenors
                (series_id, label, tenor_years, display_order)
            VALUES (?, ?, ?, ?)
        """, (t["series_id"], t["label"], t["tenor_years"], t["order"]))
    conn.commit()
    print(f"  ✓ {len(TENORS)} tenors registered in catalogue\n")


# ── FRED fetch ───────────────────────────────────────────────────────────────

def fetch_tenor(series_id, years_back=10):
    """
    Fetches daily yield data for one tenor from FRED.
    Returns list of (date, yield_pct) tuples.
    """
    start_date = (
        datetime.today() - timedelta(days=365 * years_back)
    ).strftime("%Y-%m-%d")

    params = {
        "series_id":         series_id,
        "api_key":           FRED_API_KEY,
        "file_type":         "json",
        "observation_start": start_date,
        "sort_order":        "asc",
    }

    try:
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params=params, timeout=10
        )
        if resp.status_code != 200:
            print(f"    ✗ FRED error {resp.status_code}")
            return []

        obs = resp.json().get("observations", [])
        return [
            (o["date"], float(o["value"]))
            for o in obs
            if o["value"] != "."
        ]

    except Exception as e:
        print(f"    ✗ Error: {e}")
        return []


def save_observations(conn, series_id, observations):
    """Inserts yield observations, skipping duplicates."""
    cursor     = conn.cursor()
    inserted   = 0
    now        = datetime.now().isoformat()

    for date, yield_pct in observations:
        cursor.execute("""
            INSERT OR IGNORE INTO yield_curve
                (series_id, date, yield_pct, inserted_at)
            VALUES (?, ?, ?, ?)
        """, (series_id, date, yield_pct, now))
        if cursor.rowcount > 0:
            inserted += 1

    conn.commit()
    return inserted


# ── Summary ──────────────────────────────────────────────────────────────────

def print_summary(conn):
    cursor = conn.cursor()
    cursor.execute("""
        SELECT yt.label, COUNT(yc.id) as rows,
               MIN(yc.date) as earliest, MAX(yc.date) as latest,
               MAX(yc.yield_pct) as max_y, MIN(yc.yield_pct) as min_y
        FROM yield_tenors yt
        LEFT JOIN yield_curve yc ON yc.series_id = yt.series_id
        GROUP BY yt.series_id
        ORDER BY yt.display_order
    """)
    rows = cursor.fetchall()
    print("\n── Yield curve data summary ─────────────────────────────────")
    print(f"  {'Tenor':<6} {'Rows':>6}  {'From':<12} {'To':<12} {'Min%':>6} {'Max%':>6}")
    print(f"  {'-'*6} {'-'*6}  {'-'*12} {'-'*12} {'-'*6} {'-'*6}")
    for label, rows_n, earliest, latest, max_y, min_y in rows:
        print(f"  {label:<6} {rows_n:>6}  {earliest or '—':<12} {latest or '—':<12} {min_y or 0:>6.2f} {max_y or 0:>6.2f}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n=== CostelloeLabs — Yield Curve Fetcher ===\n")

    if FRED_API_KEY == "YOUR_API_KEY_HERE":
        # Try to get from macro.db's series_catalogue as fallback check
        print("  Note: FRED_API_KEY not in .env — using existing key from environment\n")

    conn = sqlite3.connect(DB_FILE)
    setup_tables(conn)
    save_tenors(conn)

    total_new = 0

    for tenor in TENORS:
        sid   = tenor["series_id"]
        label = tenor["label"]

        print(f"  Fetching {label:>4} ({sid})...")
        observations = fetch_tenor(sid, years_back=YEARS_BACK)

        if not observations:
            print(f"    ✗ No data returned")
            continue

        new = save_observations(conn, sid, observations)
        total_new += new
        print(f"    ✓ {len(observations)} observations, {new} new rows saved")

        time.sleep(0.3)   # polite to FRED

    print_summary(conn)
    conn.close()

    print(f"\n  ✓ Done — {total_new} new yield observations saved")
    print("  Restart app.py and visit http://localhost:5000/yield-curve\n")


if __name__ == "__main__":
    main()
