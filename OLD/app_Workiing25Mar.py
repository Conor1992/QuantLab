"""
app.py — CostelloeLabs Real Time Reactions
Step 7 (upgraded): AI explanations saved to DB + served to recruiters
"""

import os
import sqlite3
import anthropic
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, Response, stream_with_context

load_dotenv()

app = Flask(__name__)
DB_FILE = "macro.db"


def query_db(sql, params=()):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def execute_db(sql, params=()):
    conn = sqlite3.connect(DB_FILE)
    conn.execute(sql, params)
    conn.commit()
    conn.close()


# ── Create explanations table on startup ──────────────────────────────────

def setup_explanations_table():
    """
    Creates a table to store AI explanations.
    One row per event — if regenerated, we overwrite it.
    This means recruiters always see the saved explanation instantly,
    no API call needed.
    """
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ai_explanations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id     INTEGER NOT NULL UNIQUE,
            explanation  TEXT    NOT NULL,
            model        TEXT    NOT NULL,
            generated_at TEXT    NOT NULL,
            FOREIGN KEY (event_id) REFERENCES macro_events(id)
        )
    """)
    conn.commit()
    conn.close()

setup_explanations_table()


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

@app.route("/api/events")
def api_events():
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

@app.route("/api/reaction")
def api_reaction():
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
        FROM market_reactions WHERE event_id = ?
        ORDER BY ticker
    """, (event_id,))
    return jsonify({"event": event[0], "assets": assets})


# ── NEW: check if explanation already saved ────────────────────────────────

@app.route("/api/explanation")
def api_explanation():
    """
    Returns a saved explanation if one exists for this event.
    The browser checks this first before offering the generate button.

    GET /api/explanation?event_id=1

    Returns:
      { "exists": true,  "explanation": "...", "generated_at": "..." }
      { "exists": false }
    """
    event_id = request.args.get("event_id")
    if not event_id:
        return jsonify({"exists": False})

    rows = query_db("""
        SELECT explanation, model, generated_at
        FROM ai_explanations WHERE event_id = ?
    """, (event_id,))

    if rows:
        return jsonify({
            "exists":       True,
            "explanation":  rows[0]["explanation"],
            "model":        rows[0]["model"],
            "generated_at": rows[0]["generated_at"],
        })
    return jsonify({"exists": False})


# ── AI prompt builder ──────────────────────────────────────────────────────

def build_prompt(event, assets):
    evt          = event
    surprise_val = evt.get("surprise", 0) or 0
    surprise_dir = "beat" if surprise_val > 0 else "missed" if surprise_val < 0 else "met"
    surprise_sign = "+" if surprise_val > 0 else ""

    asset_lines = []
    for a in assets:
        pct   = a["pct_change"]
        arrow = "▲" if pct >= 0 else "▼"
        asset_lines.append(
            f"  {a['label']:<20} {arrow} {pct:+.2f}%  (open {a['open']:.2f} → close {a['close']:.2f})"
        )
    asset_text = "\n".join(asset_lines)

    return f"""You are a concise macro markets analyst. Explain the market reaction below in plain English.

EVENT
-----
Type:     {evt['event_type']} — {evt['event_name']}
Date:     {evt['release_date']} at {evt['release_time']} ET
Actual:   {evt['actual']} {evt['unit']}
Forecast: {evt['forecast']} {evt['unit']}
Surprise: {surprise_sign}{surprise_val} ({surprise_dir} expectations)

MARKET MOVES ON RELEASE DAY (open → close % change)
----------------------------------------------------
{asset_text}

INSTRUCTIONS
------------
Write 3–4 short paragraphs explaining:
1. What the data print meant (was it inflationary? deflationary? good/bad for growth?)
2. Why each asset moved the way it did given the surprise
3. The key market narrative in one sentence at the end

Be specific, use the numbers, keep it under 200 words.
Do not add disclaimers. Do not say "as an AI". Write like a Bloomberg analyst note."""


# ── AI explain endpoint — streams AND saves ────────────────────────────────

@app.route("/api/explain")
def api_explain():
    """
    Streams a Claude explanation AND saves the full text to the DB
    once streaming is complete.

    Flow:
      1. Stream chunks to browser via SSE (so text appears live)
      2. Accumulate all chunks into full_text
      3. On [DONE], save full_text to ai_explanations table
      4. Next time this event is loaded, /api/explanation returns it instantly
         — no API call needed, free for recruiters to read
    """
    event_id = request.args.get("event_id")
    if not event_id:
        return jsonify({"error": "event_id required"}), 400

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set in .env file"}), 500

    event = query_db("""
        SELECT id, event_type, event_name, release_date, release_time,
               actual, forecast, surprise, unit
        FROM macro_events WHERE id = ?
    """, (event_id,))
    if not event:
        return jsonify({"error": f"Event {event_id} not found"}), 404

    assets = query_db("""
        SELECT ticker, label, asset_type, date, open, close, high, low, pct_change
        FROM market_reactions WHERE event_id = ?
        ORDER BY ticker
    """, (event_id,))
    if not assets:
        return jsonify({"error": "No market reaction data for this event."}), 404

    prompt = build_prompt(event[0], assets)
    model  = "claude-sonnet-4-6"

    def generate():
        full_text = []

        try:
            client = anthropic.Anthropic(api_key=api_key)

            with client.messages.stream(
                model=model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}]
            ) as stream:
                for chunk in stream.text_stream:
                    full_text.append(chunk)
                    safe = chunk.replace("\n", "||")
                    yield f"data: {safe}\n\n"

            # ── Save to database once complete ──
            # INSERT OR REPLACE means if this event already has an explanation,
            # we overwrite it with the new one (regenerate always saves fresh)
            complete_text = "".join(full_text)
            conn = sqlite3.connect(DB_FILE)
            conn.execute("""
                INSERT OR REPLACE INTO ai_explanations
                    (event_id, explanation, model, generated_at)
                VALUES (?, ?, ?, ?)
            """, (event_id, complete_text, model, datetime.now().isoformat()))
            conn.commit()
            conn.close()

            yield "data: [DONE]\n\n"

        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key. Check your .env file.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== CostelloeLabs — Real Time Reactions ===")
    print("  http://localhost:5000")
    print("  http://localhost:5000/api/explanation?event_id=1  (check if saved)")
    print("  http://localhost:5000/api/explain?event_id=1       (generate + save)")
    print("  Ctrl+C to stop\n")
    app.run(debug=True)
