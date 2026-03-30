"""
app.py  (upgraded for Step 6)
------------------------------
Step 6 of Real Time Reactions — Costello Labs

New endpoints:
  GET /api/events               → list of all macro events
  GET /api/events?type=CPI      → filter by event type
  GET /api/reaction?event_id=1  → price reaction data for one event

How to run:
  python app.py
"""

import sqlite3
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
DB_FILE = "macro.db"


def query_db(sql, params=()):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]


# ── existing routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/rates")
def api_rates():
    rows = query_db("""
        SELECT date, value FROM interest_rates
        WHERE series_id = 'FEDFUNDS' ORDER BY date ASC
    """)
    return jsonify({"series_id": "FEDFUNDS", "series_name": "Fed Funds Rate",
                    "count": len(rows), "data": rows})


@app.route("/api/catalogue")
def api_catalogue():
    rows = query_db("""
        SELECT series_id, name, frequency, unit, last_synced
        FROM series_catalogue ORDER BY series_id
    """)
    return jsonify(rows)


@app.route("/api/series")
def api_series():
    series_id = request.args.get("id", "FEDFUNDS").upper()
    rows = query_db("""
        SELECT date, value FROM interest_rates
        WHERE series_id = ? ORDER BY date ASC
    """, (series_id,))
    meta = query_db("""
        SELECT name, frequency, unit FROM series_catalogue
        WHERE series_id = ?
    """, (series_id,))
    if not rows:
        return jsonify({"error": f"No data found for series '{series_id}'"}), 404
    return jsonify({
        "series_id":   series_id,
        "series_name": meta[0]["name"] if meta else series_id,
        "frequency":   meta[0]["frequency"] if meta else "",
        "unit":        meta[0]["unit"] if meta else "",
        "count":       len(rows),
        "data":        rows
    })


# ── NEW: events list ───────────────────────────────────────────────────────

@app.route("/api/events")
def api_events():
    """
    Returns all macro events, optionally filtered by type.

    GET /api/events            → all events
    GET /api/events?type=CPI   → only CPI events
    GET /api/events?type=NFP   → only NFP events

    Response includes surprise (actual - forecast) which is the key
    number for understanding why markets moved.
    """
    event_type = request.args.get("type", "").upper()

    if event_type:
        rows = query_db("""
            SELECT id, event_type, event_name, release_date, release_time,
                   actual, forecast, surprise, unit
            FROM macro_events
            WHERE event_type = ?
            ORDER BY release_date DESC
        """, (event_type,))
    else:
        rows = query_db("""
            SELECT id, event_type, event_name, release_date, release_time,
                   actual, forecast, surprise, unit
            FROM macro_events
            ORDER BY release_date DESC
        """)

    return jsonify(rows)


# ── NEW: reaction data ─────────────────────────────────────────────────────

@app.route("/api/reaction")
def api_reaction():
    """
    Returns intraday price reactions for a specific event.

    GET /api/reaction?event_id=1

    Returns:
    {
      "event": { id, event_type, release_date, actual, forecast, surprise, ... },
      "assets": {
        "SPY":      [{ minutes_from_event, price_pct_change }, ...],
        "EURUSD=X": [...],
        "TLT":      [...],
        "^VIX":     [...],
        "DX-Y.NYB": [...]
      }
    }

    price_pct_change is % change from the price at t=0 (moment of release).
    This normalises all assets onto the same scale for the chart.
    """
    event_id = request.args.get("event_id")

    if not event_id:
        return jsonify({"error": "event_id parameter required"}), 400

    # Get the event metadata
    event = query_db("""
        SELECT id, event_type, event_name, release_date, release_time,
               actual, forecast, surprise, unit
        FROM macro_events WHERE id = ?
    """, (event_id,))

    if not event:
        return jsonify({"error": f"Event {event_id} not found"}), 404

    # Get all price data for this event, grouped by ticker
    prices = query_db("""
        SELECT ticker, minutes_from_event, price_close, price_pct_change
        FROM market_prices
        WHERE event_id = ?
        ORDER BY ticker, minutes_from_event
    """, (event_id,))

    # Group prices by ticker into a dict
    # { "SPY": [{minutes, pct_change}, ...], "TLT": [...], ... }
    assets = {}
    for row in prices:
        ticker = row["ticker"]
        if ticker not in assets:
            assets[ticker] = []
        assets[ticker].append({
            "minutes": row["minutes_from_event"],
            "price":   row["price_close"],
            "pct":     row["price_pct_change"],
        })

    return jsonify({
        "event":  event[0],
        "assets": assets,
    })


# ── NEW: event types list ──────────────────────────────────────────────────

@app.route("/api/event-types")
def api_event_types():
    """
    Returns the distinct event types available.
    Used by the UI to build the filter tabs (CPI / NFP / FOMC).
    """
    rows = query_db("""
        SELECT event_type, COUNT(*) as count
        FROM macro_events
        GROUP BY event_type
        ORDER BY event_type
    """)
    return jsonify(rows)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== Real Time Reactions — Web Server ===")
    print("  http://localhost:5000")
    print("  http://localhost:5000/api/events")
    print("  http://localhost:5000/api/events?type=CPI")
    print("  http://localhost:5000/api/reaction?event_id=1")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=True)
