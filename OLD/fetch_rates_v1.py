"""
fetch_rates.py
--------------
Step 2 of Real Time Reactions — Costello Labs

What this script does:
  1. Creates a local SQLite database called macro.db
  2. Creates a table called 'interest_rates' if it doesn't exist
  3. Calls the FRED API to pull the Fed Funds Rate (monthly, last 5 years)
  4. Saves each data point into the database
  5. Prints a summary so you can see it worked

How to run:
  python fetch_rates.py

Requirements:
  pip install requests
"""

import sqlite3
import requests
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# CONFIGURATION — put your FRED API key here
# Get one free at: https://fred.stlouisfed.org
# ─────────────────────────────────────────────
FRED_API_KEY = "f7619c4dc4477fdbbe78f6e037c00035"   # <-- replace this
DB_FILE      = "macro.db"            # SQLite database file (created automatically)

# FRED series we want
# FEDFUNDS = Effective Federal Funds Rate (monthly average)
SERIES_ID    = "FEDFUNDS"
SERIES_NAME  = "Fed Funds Rate"


# ─────────────────────────────────────────────
# STEP 1 — Create the database and table
# ─────────────────────────────────────────────
def create_database():
    """
    sqlite3.connect() creates macro.db if it doesn't exist yet.
    We then create a table to store our rate data.
    
    The table columns are:
      - id          : auto-incrementing row number (primary key)
      - series_id   : the FRED code e.g. 'FEDFUNDS' — so we can store multiple series later
      - series_name : human readable name
      - date        : the date of the observation (TEXT in SQLite)
      - value       : the actual rate value (REAL = decimal number)
      - inserted_at : timestamp so we know when we fetched it
    
    'IF NOT EXISTS' means running this script twice won't break anything.
    """
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interest_rates (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            series_id   TEXT    NOT NULL,
            series_name TEXT    NOT NULL,
            date        TEXT    NOT NULL,
            value       REAL    NOT NULL,
            inserted_at TEXT    NOT NULL,
            UNIQUE(series_id, date)   -- prevents duplicate rows if you run script twice
        )
    """)

    conn.commit()
    print(f"✓ Database '{DB_FILE}' ready")
    return conn


# ─────────────────────────────────────────────
# STEP 2 — Fetch data from FRED API
# ─────────────────────────────────────────────
def fetch_from_fred(series_id, years_back=5):
    """
    Calls the FRED API and returns a list of (date, value) tuples.
    
    The FRED API returns JSON that looks like:
    {
      "observations": [
        {"date": "2020-01-01", "value": "1.58"},
        {"date": "2020-02-01", "value": "1.58"},
        ...
      ]
    }
    
    We calculate the start date as today minus N years.
    '.' means 'no data available' in FRED — we skip those.
    """
    start_date = (datetime.today() - timedelta(days=365 * years_back)).strftime("%Y-%m-%d")

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id":       series_id,
        "api_key":         FRED_API_KEY,
        "file_type":       "json",
        "observation_start": start_date,
        "sort_order":      "asc",
    }

    print(f"  Calling FRED API for series: {series_id}...")
    response = requests.get(url, params=params)

    # Check the request succeeded (HTTP 200 = OK)
    if response.status_code != 200:
        raise Exception(f"FRED API error {response.status_code}: {response.text}")

    data = response.json()
    observations = data.get("observations", [])

    # Filter out any '.' (missing data) and convert to (date, float) pairs
    results = []
    for obs in observations:
        if obs["value"] != ".":
            results.append((obs["date"], float(obs["value"])))

    print(f"  ✓ Received {len(results)} observations from FRED")
    return results


# ─────────────────────────────────────────────
# STEP 3 — Save data into the database
# ─────────────────────────────────────────────
def save_to_database(conn, series_id, series_name, observations):
    """
    Inserts each (date, value) into the interest_rates table.
    
    'INSERT OR IGNORE' means if a row with that series_id + date
    already exists (from a previous run), we skip it silently.
    This makes the script safe to run repeatedly.
    """
    cursor = conn.cursor()
    inserted_at = datetime.now().isoformat()
    inserted_count = 0

    for date, value in observations:
        cursor.execute("""
            INSERT OR IGNORE INTO interest_rates
                (series_id, series_name, date, value, inserted_at)
            VALUES
                (?, ?, ?, ?, ?)
        """, (series_id, series_name, date, value, inserted_at))

        if cursor.rowcount > 0:  # rowcount = 1 if inserted, 0 if ignored
            inserted_count += 1

    conn.commit()
    print(f"  ✓ Inserted {inserted_count} new rows into interest_rates table")
    return inserted_count


# ─────────────────────────────────────────────
# STEP 4 — Print a preview of what's in the DB
# ─────────────────────────────────────────────
def preview_database(conn):
    """
    Queries the last 10 rows so you can see it worked.
    This is the same query you'd run in a DB viewer like DB Browser for SQLite.
    """
    cursor = conn.cursor()
    cursor.execute("""
        SELECT date, value
        FROM interest_rates
        WHERE series_id = ?
        ORDER BY date DESC
        LIMIT 10
    """, (SERIES_ID,))

    rows = cursor.fetchall()

    print("\n  Last 10 readings in database:")
    print(f"  {'Date':<14} {'Rate (%)'}")
    print(f"  {'-'*14} {'-'*10}")
    for date, value in rows:
        print(f"  {date:<14} {value:.2f}%")

    # Also show total row count
    cursor.execute("SELECT COUNT(*) FROM interest_rates WHERE series_id = ?", (SERIES_ID,))
    total = cursor.fetchone()[0]
    print(f"\n  Total rows stored for {SERIES_ID}: {total}")


# ─────────────────────────────────────────────
# MAIN — tie it all together
# ─────────────────────────────────────────────
def main():
    print("\n=== Real Time Reactions — Data Fetcher ===\n")

    # Guard: remind user to set their API key
    if FRED_API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: You need to set your FRED API key!")
        print("  1. Go to https://fred.stlouisfed.org")
        print("  2. Create a free account")
        print("  3. Copy your API key into this script (line 24)")
        return

    # Run the pipeline
    conn = create_database()

    print(f"\nFetching: {SERIES_NAME} ({SERIES_ID})")
    observations = fetch_from_fred(SERIES_ID, years_back=5)
    save_to_database(conn, SERIES_ID, SERIES_NAME, observations)

    print("\nDatabase preview:")
    preview_database(conn)

    conn.close()
    print(f"\n✓ Done! Your data is saved in '{DB_FILE}'")
    print("  Next step: we'll build a Flask web server to serve this data to a browser.\n")


if __name__ == "__main__":
    main()
