"""
app.py  (upgraded for Step 5)
------------------------------
Step 5 of Real Time Reactions — Costello Labs

New endpoints added:
  GET /api/catalogue        → list of all series in the DB
  GET /api/series?id=DGS10  → data for a specific series

The original GET / and GET /api/rates still work unchanged.

How to run:
  python app.py
"""

import sqlite3
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
DB_FILE = "macro.db"


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def query_db(sql, params=()):
    """
    A reusable helper that opens the DB, runs a query,
    and returns all rows as a list of dicts.

    Previously we repeated the connect/cursor/close
    pattern in every function. This keeps it DRY
    (Don't Repeat Yourself).
    """
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/rates")
def api_rates():
    """
    Original endpoint — kept for backwards compatibility.
    Returns Fed Funds Rate data exactly as before.
    """
    rows = query_db("""
        SELECT date, value
        FROM interest_rates
        WHERE series_id = 'FEDFUNDS'
        ORDER BY date ASC
    """)
    return jsonify({
        "series_id":   "FEDFUNDS",
        "series_name": "Fed Funds Rate",
        "count":       len(rows),
        "data":        rows
    })


@app.route("/api/catalogue")
def api_catalogue():
    """
    NEW — returns the list of all available series.
    The browser uses this to build the series-switcher dropdown.

    Example response:
    [
      {"series_id": "FEDFUNDS", "name": "Fed Funds Rate",   "frequency": "Monthly", "unit": "Percent"},
      {"series_id": "CPIAUCSL", "name": "CPI ...",           "frequency": "Monthly", "unit": "Index ..."},
      ...
    ]
    """
    rows = query_db("""
        SELECT series_id, name, frequency, unit, last_synced
        FROM series_catalogue
        ORDER BY series_id
    """)
    return jsonify(rows)


@app.route("/api/series")
def api_series():
    """
    NEW — returns data for any series by its FRED code.

    Usage:  GET /api/series?id=DGS10
            GET /api/series?id=CPIAUCSL

    If no ?id= is provided, defaults to FEDFUNDS.

    request.args is a dictionary of URL query parameters.
    e.g. for /api/series?id=DGS10, request.args = {"id": "DGS10"}
    """
    series_id = request.args.get("id", "FEDFUNDS").upper()

    # Fetch the data rows
    rows = query_db("""
        SELECT date, value
        FROM interest_rates
        WHERE series_id = ?
        ORDER BY date ASC
    """, (series_id,))

    # Fetch the metadata for this series
    meta = query_db("""
        SELECT name, frequency, unit
        FROM series_catalogue
        WHERE series_id = ?
    """, (series_id,))

    if not rows:
        return jsonify({"error": f"No data found for series '{series_id}'"}), 404

    series_name = meta[0]["name"] if meta else series_id
    unit        = meta[0]["unit"] if meta else ""
    frequency   = meta[0]["frequency"] if meta else ""

    return jsonify({
        "series_id":   series_id,
        "series_name": series_name,
        "frequency":   frequency,
        "unit":        unit,
        "count":       len(rows),
        "data":        rows
    })


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== Real Time Reactions — Web Server ===")
    print("  http://localhost:5000")
    print("  http://localhost:5000/api/catalogue")
    print("  http://localhost:5000/api/series?id=DGS10")
    print("  http://localhost:5000/api/series?id=CPIAUCSL")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=True)
