"""
fetch_macro.py
--------------
Step 5 of Real Time Reactions — Costello Labs

Fetches all 5 macro series from FRED and saves them into macro.db.
Builds on fetch_rates.py — same database, same table, just more series.

Series fetched:
  FEDFUNDS  — Fed Funds Rate          (monthly)
  CPIAUCSL  — CPI                     (monthly)
  PAYEMS    — Non-Farm Payrolls        (monthly)
  DGS10     — 10Y Treasury Yield      (daily)
  UNRATE    — Unemployment Rate        (monthly)
  MANEMP    — Manufacturing Employment (monthly, best PMI proxy on FRED)

How to run:
  python fetch_macro.py

Requirements:
  pip install requests
"""

import sqlite3
import requests
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
FRED_API_KEY = "f7619c4dc4477fdbbe78f6e037c00035"   # <-- your FRED key
DB_FILE      = "macro.db"
YEARS_BACK   = 5

# ─────────────────────────────────────────────
# SERIES CATALOGUE
# This is the single source of truth for every
# series we want to track. To add a new one in
# future, just add a line here — nothing else
# needs to change.
#
# Keys:
#   series_id   — FRED's code for the series
#   name        — human readable label
#   frequency   — just for our reference/display
#   unit        — what the number represents
# ─────────────────────────────────────────────
SERIES_CATALOGUE = [
    {
        "series_id": "FEDFUNDS",
        "name":      "Fed Funds Rate",
        "frequency": "Monthly",
        "unit":      "Percent",
    },
    {
        "series_id": "CPIAUCSL",
        "name":      "CPI — All Urban Consumers",
        "frequency": "Monthly",
        "unit":      "Index (1982-84=100)",
    },
    {
        "series_id": "PAYEMS",
        "name":      "Non-Farm Payrolls",
        "frequency": "Monthly",
        "unit":      "Thousands of Persons",
    },
    {
        "series_id": "DGS10",
        "name":      "10Y Treasury Yield",
        "frequency": "Daily",
        "unit":      "Percent",
    },
    {
        "series_id": "UNRATE",
        "name":      "Unemployment Rate",
        "frequency": "Monthly",
        "unit":      "Percent",
    },
    {
        "series_id": "MANEMP",
        "name":      "Manufacturing Employment (PMI Proxy)",
        "frequency": "Monthly",
        "unit":      "Thousands of Persons",
    },
]


# ─────────────────────────────────────────────
# DATABASE — create / upgrade
# ─────────────────────────────────────────────
def setup_database():
    """
    Creates macro.db if it doesn't exist.
    Also creates a second table: series_catalogue.

    series_catalogue stores metadata about each series
    (name, unit, frequency) so our Flask API can return
    that info to the browser without hardcoding it there.

    This is a good habit: keep metadata close to the data.
    """
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # Main data table — same as before
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interest_rates (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            series_id   TEXT    NOT NULL,
            series_name TEXT    NOT NULL,
            date        TEXT    NOT NULL,
            value       REAL    NOT NULL,
            inserted_at TEXT    NOT NULL,
            UNIQUE(series_id, date)
        )
    """)

    # New: metadata table
    # We'll INSERT OR REPLACE so re-running the script
    # updates any name/unit changes automatically.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS series_catalogue (
            series_id   TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            frequency   TEXT NOT NULL,
            unit        TEXT NOT NULL,
            last_synced TEXT
        )
    """)

    conn.commit()
    print(f"✓ Database '{DB_FILE}' ready\n")
    return conn


# ─────────────────────────────────────────────
# FRED API — fetch one series
# ─────────────────────────────────────────────
def fetch_series(series_id, years_back=5):
    """
    Calls the FRED API for a single series.
    Returns a list of (date, value) tuples.

    FRED returns observations like:
      [{"date": "2020-01-01", "value": "1.58"}, ...]

    We skip any observation where value == "."
    (FRED uses "." to mean "no data for this period")
    """
    start_date = (
        datetime.today() - timedelta(days=365 * years_back)
    ).strftime("%Y-%m-%d")

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id":         series_id,
        "api_key":           FRED_API_KEY,
        "file_type":         "json",
        "observation_start": start_date,
        "sort_order":        "asc",
    }

    response = requests.get(url, params=params, timeout=10)

    if response.status_code != 200:
        raise Exception(
            f"FRED API error {response.status_code} for {series_id}: {response.text}"
        )

    observations = response.json().get("observations", [])

    return [
        (obs["date"], float(obs["value"]))
        for obs in observations
        if obs["value"] != "."
    ]


# ─────────────────────────────────────────────
# DATABASE — save observations
# ─────────────────────────────────────────────
def save_observations(conn, series_id, series_name, observations):
    """
    Inserts observations into interest_rates.
    INSERT OR IGNORE means duplicates are silently skipped
    — safe to run every day as a scheduled refresh.
    """
    cursor = conn.cursor()
    inserted_at = datetime.now().isoformat()
    new_rows = 0

    for date, value in observations:
        cursor.execute("""
            INSERT OR IGNORE INTO interest_rates
                (series_id, series_name, date, value, inserted_at)
            VALUES (?, ?, ?, ?, ?)
        """, (series_id, series_name, date, value, inserted_at))

        if cursor.rowcount > 0:
            new_rows += 1

    conn.commit()
    return new_rows


# ─────────────────────────────────────────────
# DATABASE — save metadata
# ─────────────────────────────────────────────
def save_catalogue_entry(conn, series):
    """
    Upserts a row into series_catalogue.
    INSERT OR REPLACE overwrites if the series_id already exists.
    """
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO series_catalogue
            (series_id, name, frequency, unit, last_synced)
        VALUES (?, ?, ?, ?, ?)
    """, (
        series["series_id"],
        series["name"],
        series["frequency"],
        series["unit"],
        datetime.now().isoformat()
    ))
    conn.commit()


# ─────────────────────────────────────────────
# SUMMARY — print what's in the DB
# ─────────────────────────────────────────────
def print_summary(conn):
    """
    Queries the DB and prints a table showing how many
    rows we have for each series and the latest date.
    """
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            ir.series_id,
            sc.name,
            COUNT(*)        AS row_count,
            MIN(ir.date)    AS earliest,
            MAX(ir.date)    AS latest
        FROM interest_rates ir
        LEFT JOIN series_catalogue sc ON sc.series_id = ir.series_id
        GROUP BY ir.series_id
        ORDER BY ir.series_id
    """)
    rows = cursor.fetchall()

    print("\n── Database summary ─────────────────────────────────────────")
    print(f"  {'Series':<12} {'Name':<35} {'Rows':>6}  {'Earliest':<12} {'Latest'}")
    print(f"  {'-'*12} {'-'*35} {'-'*6}  {'-'*12} {'-'*12}")
    for series_id, name, count, earliest, latest in rows:
        name_str = (name or "")[:34]
        print(f"  {series_id:<12} {name_str:<35} {count:>6}  {earliest:<12} {latest}")
    print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n=== Real Time Reactions — Macro Data Fetcher ===\n")

    if FRED_API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: Set your FRED API key on line 37 of this file.")
        print("  Get one free at https://fred.stlouisfed.org\n")
        return

    conn = setup_database()

    total_new = 0

    for series in SERIES_CATALOGUE:
        sid  = series["series_id"]
        name = series["name"]

        print(f"Fetching: {name} ({sid})")

        try:
            observations = fetch_series(sid, years_back=YEARS_BACK)
            new_rows     = save_observations(conn, sid, name, observations)
            save_catalogue_entry(conn, series)

            print(f"  ✓ {len(observations)} observations from FRED, {new_rows} new rows saved")
            total_new += new_rows

        except Exception as e:
            # Don't crash the whole script if one series fails
            # Log the error and continue to the next series
            print(f"  ✗ Failed: {e}")

        print()

    print_summary(conn)
    conn.close()

    print(f"✓ Done — {total_new} total new rows added to '{DB_FILE}'")
    print("  Next: restart app.py and visit http://localhost:5000\n")


if __name__ == "__main__":
    main()
