"""
app.py
------
Step 3 of Real Time Reactions — Costello Labs

What this script does:
  1. Starts a local web server on http://localhost:5000
  2. Serves two routes:
       GET /          → returns the HTML page (your chart)
       GET /api/rates → returns the rate data as JSON
  3. Reads data from macro.db (created in Step 2)

How to run:
  pip install flask
  python app.py

Then open your browser and go to:
  http://localhost:5000
"""

import sqlite3
import json
from flask import Flask, jsonify, render_template

# ─────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────
app = Flask(__name__)   # Flask app — __name__ tells Flask where to find templates/

DB_FILE   = "macro.db"  # same file created by fetch_rates.py
SERIES_ID = "FEDFUNDS"


# ─────────────────────────────────────────────
# HELPER — read from the database
# ─────────────────────────────────────────────
def get_rates_from_db():
    """
    Opens macro.db and returns all interest rate rows as a list of dicts.

    We use row_factory so each row behaves like a dictionary, e.g.:
      row["date"]  → "2024-01-01"
      row["value"] → 5.33

    This makes it very easy to convert to JSON later.
    """
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row   # makes rows dict-like

    cursor = conn.cursor()
    cursor.execute("""
        SELECT date, value
        FROM interest_rates
        WHERE series_id = ?
        ORDER BY date ASC
    """, (SERIES_ID,))

    rows = cursor.fetchall()
    conn.close()

    # Convert to plain list of dicts so Flask can serialise to JSON
    return [{"date": row["date"], "value": row["value"]} for row in rows]


# ─────────────────────────────────────────────
# ROUTE 1 — the HTML page
# ─────────────────────────────────────────────
@app.route("/")
def index():
    """
    When someone visits http://localhost:5000 they get this.
    render_template() looks inside the /templates folder for index.html.
    """
    return render_template("index.html")


# ─────────────────────────────────────────────
# ROUTE 2 — the JSON API endpoint
# ─────────────────────────────────────────────
@app.route("/api/rates")
def api_rates():
    """
    When the browser (or anyone) calls http://localhost:5000/api/rates
    they get back a JSON response like:

    {
      "series_id": "FEDFUNDS",
      "series_name": "Fed Funds Rate",
      "count": 60,
      "data": [
        {"date": "2020-01-01", "value": 1.58},
        {"date": "2020-02-01", "value": 1.58},
        ...
      ]
    }

    This is the bridge between your database and your browser chart.
    The chart in index.html calls this endpoint to get its data.
    """
    try:
        rates = get_rates_from_db()
        return jsonify({
            "series_id":   SERIES_ID,
            "series_name": "Fed Funds Rate",
            "count":       len(rates),
            "data":        rates
        })
    except Exception as e:
        # Always return proper error JSON — never let the server crash silently
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────
# MAIN — start the server
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== Real Time Reactions — Web Server ===")
    print("  Starting on http://localhost:5000")
    print("  API endpoint: http://localhost:5000/api/rates")
    print("  Press Ctrl+C to stop\n")

    # debug=True means:
    #   - the server restarts automatically when you edit app.py
    #   - you see detailed error messages in the browser
    #   - NEVER use debug=True in production (Step 8 we'll turn this off)
    app.run(debug=True)
