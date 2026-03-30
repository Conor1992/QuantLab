"""
app.py — CostelloeLabs Real Time Reactions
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

@app.route("/api/catalogue")
def api_catalogue():
    rows = query_db("SELECT series_id, name, frequency, unit, last_synced FROM series_catalogue ORDER BY series_id")
    return jsonify(rows)

@app.route("/api/series")
def api_series():
    series_id = request.args.get("id", "FEDFUNDS").upper()
    rows = query_db("SELECT date, value FROM interest_rates WHERE series_id = ? ORDER BY date ASC", (series_id,))
    meta = query_db("SELECT name, frequency, unit FROM series_catalogue WHERE series_id = ?", (series_id,))
    if not rows:
        return jsonify({"error": f"No data for '{series_id}'"}), 404
    return jsonify({
        "series_id":   series_id,
        "series_name": meta[0]["name"] if meta else series_id,
        "frequency":   meta[0]["frequency"] if meta else "",
        "unit":        meta[0]["unit"] if meta else "",
        "count":       len(rows),
        "data":        rows
    })


# ── events ─────────────────────────────────────────────────────────────────

@app.route("/api/events")
def api_events():
    """All macro events, optional ?type=CPI filter."""
    event_type = request.args.get("type", "").upper()
    if event_type:
        rows = query_db("""
            SELECT id, event_type, event_name, release_date, release_time,
                   actual, forecast, surprise, unit
            FROM macro_events WHERE event_type = ?
            ORDER BY release_date DESC
        """, (event_type,))
    else:
        rows = query_db("""
            SELECT id, event_type, event_name, release_date, release_time,
                   actual, forecast, surprise, unit
            FROM macro_events ORDER BY release_date DESC
        """)
    return jsonify(rows)

@app.route("/api/event-types")
def api_event_types():
    rows = query_db("SELECT event_type, COUNT(*) as count FROM macro_events GROUP BY event_type ORDER BY event_type")
    return jsonify(rows)


# ── NEW: daily market reaction for one event ───────────────────────────────

@app.route("/api/reaction")
def api_reaction():
    """
    Returns the daily % move for all assets on the day of an event.

    GET /api/reaction?event_id=1

    Response:
    {
      "event":   { id, event_type, release_date, actual, forecast, surprise, ... },
      "assets": [
        { "ticker": "SPY", "label": "S&P 500", "pct_change": -1.2, "open": 520.1, "close": 513.8 },
        ...
      ]
    }
    """
    event_id = request.args.get("event_id")
    if not event_id:
        return jsonify({"error": "event_id parameter required"}), 400

    event = query_db("""
        SELECT id, event_type, event_name, release_date, release_time,
               actual, forecast, surprise, unit
        FROM macro_events WHERE id = ?
    """, (event_id,))

    if not event:
        return jsonify({"error": f"Event {event_id} not found"}), 404

    assets = query_db("""
        SELECT ticker, label, asset_type, date,
               open, close, high, low, pct_change
        FROM market_reactions
        WHERE event_id = ?
        ORDER BY ticker
    """, (event_id,))

    return jsonify({
        "event":  event[0],
        "assets": assets,
    })


# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== CostelloeLabs — Real Time Reactions ===")
    print("  http://localhost:5000")
    print("  http://localhost:5000/api/events")
    print("  http://localhost:5000/api/reaction?event_id=1")
    print("  Ctrl+C to stop\n")
    app.run(debug=True)
