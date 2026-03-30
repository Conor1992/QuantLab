"""
app.py — CostelloeLabs Quant Lab
All five apps: RTR, Yield Curve, Vol Surface, Factor Analyzer, (Correlations TBD)
"""

import os
import json
import sqlite3
import smtplib
import anthropic
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, Response, stream_with_context
from flask_cors import CORS

load_dotenv()

app = Flask(__name__)

CORS(app, origins=[
    "https://costelloelabs.com",
    "https://www.costelloelabs.com",
    "http://localhost:5173",
    "http://localhost:3000",
])

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL")
SQLITE_FILE  = "macro.db"
USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    import psycopg2.extras

def get_conn():
    if USE_POSTGRES:
        url = DATABASE_URL.replace("postgres://", "postgresql://", 1)
        return psycopg2.connect(url)
    return sqlite3.connect(SQLITE_FILE)

def query_db(sql, params=()):
    if USE_POSTGRES:
        sql = sql.replace("?", "%s")
    conn = get_conn()
    try:
        if USE_POSTGRES:
            cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        else:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
        cur.execute(sql, params)
        rows = cur.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

def execute_db(sql, params=()):
    if USE_POSTGRES:
        sql = sql.replace("?", "%s")
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────
# SCHEMA — creates all tables on startup
# ─────────────────────────────────────────────
def setup_db():
    conn = get_conn()
    cur  = conn.cursor()
    auto = "SERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    t    = "TEXT"

    tables = [
        f"""CREATE TABLE IF NOT EXISTS series_catalogue (
            series_id {t} PRIMARY KEY, name {t} NOT NULL,
            frequency {t} NOT NULL, unit {t} NOT NULL, last_synced {t})""",
        f"""CREATE TABLE IF NOT EXISTS interest_rates (
            id {auto}, series_id {t} NOT NULL, series_name {t} NOT NULL,
            date {t} NOT NULL, value REAL NOT NULL, inserted_at {t} NOT NULL,
            UNIQUE(series_id, date))""",
        f"""CREATE TABLE IF NOT EXISTS macro_events (
            id {auto}, event_type {t} NOT NULL, event_name {t} NOT NULL,
            release_date {t} NOT NULL, release_time {t} NOT NULL,
            actual REAL, forecast REAL, surprise REAL, unit {t},
            UNIQUE(event_type, release_date))""",
        f"""CREATE TABLE IF NOT EXISTS market_reactions (
            id {auto}, event_id INTEGER NOT NULL, ticker {t} NOT NULL,
            label {t} NOT NULL, asset_type {t} NOT NULL, date {t} NOT NULL,
            open REAL, close REAL, high REAL, low REAL, pct_change REAL,
            UNIQUE(event_id, ticker))""",
        f"""CREATE TABLE IF NOT EXISTS ai_explanations (
            id {auto}, event_id INTEGER NOT NULL UNIQUE,
            explanation {t} NOT NULL, model {t} NOT NULL, generated_at {t} NOT NULL)""",
        f"""CREATE TABLE IF NOT EXISTS access_requests (
            id {auto}, name {t} NOT NULL, email {t} NOT NULL,
            company {t}, role {t}, reason {t},
            status {t} NOT NULL DEFAULT 'pending',
            requested_at {t} NOT NULL, approved_at {t})""",
        f"""CREATE TABLE IF NOT EXISTS yield_tenors (
            series_id {t} PRIMARY KEY, label {t} NOT NULL,
            tenor_years REAL NOT NULL, display_order INTEGER NOT NULL)""",
        f"""CREATE TABLE IF NOT EXISTS yield_curve (
            id {auto}, series_id {t} NOT NULL, date {t} NOT NULL,
            yield_pct REAL NOT NULL, inserted_at {t} NOT NULL,
            UNIQUE(series_id, date))""",
        f"""CREATE TABLE IF NOT EXISTS yield_curve_analyses (
            id {auto}, analysis_type {t} NOT NULL,
            curve_date {t} NOT NULL, compare_date {t}, deformation {t},
            explanation {t} NOT NULL, model {t} NOT NULL, generated_at {t} NOT NULL,
            UNIQUE(analysis_type, curve_date, compare_date))""",
        f"""CREATE TABLE IF NOT EXISTS option_snapshots (
            id {auto}, ticker {t} NOT NULL, label {t} NOT NULL,
            spot_price REAL NOT NULL, fetch_date {t} NOT NULL,
            expiry_count INTEGER, total_contracts INTEGER, inserted_at {t} NOT NULL,
            UNIQUE(ticker, fetch_date))""",
        f"""CREATE TABLE IF NOT EXISTS option_contracts (
            id {auto}, snapshot_id INTEGER NOT NULL, ticker {t} NOT NULL,
            fetch_date {t} NOT NULL, expiry_date {t} NOT NULL, dte INTEGER NOT NULL,
            strike REAL NOT NULL, option_type {t} NOT NULL, moneyness REAL NOT NULL,
            bid REAL, ask REAL, mid REAL, volume INTEGER, open_interest INTEGER,
            implied_vol REAL, iv_source {t}, is_clean INTEGER DEFAULT 1,
            UNIQUE(ticker, fetch_date, expiry_date, strike, option_type))""",
        f"""CREATE TABLE IF NOT EXISTS vol_surface_analyses (
            id {auto}, ticker {t} NOT NULL, fetch_date {t} NOT NULL,
            analysis_type {t} NOT NULL, explanation {t} NOT NULL,
            model {t} NOT NULL, generated_at {t} NOT NULL,
            UNIQUE(ticker, fetch_date, analysis_type))""",
        f"""CREATE TABLE IF NOT EXISTS factor_analyses (
            id {auto}, ticker {t}, company_name {t}, sector {t},
            analysis_date {t}, years INTEGER, r_squared REAL,
            alpha_annual REAL, alpha_pvalue REAL, results_json {t},
            inserted_at {t}, UNIQUE(ticker, analysis_date, years))""",
        f"""CREATE TABLE IF NOT EXISTS factor_explanations (
            id {auto}, analysis_id INTEGER UNIQUE,
            explanation {t}, model {t}, generated_at {t})""",
        f"""CREATE TABLE IF NOT EXISTS correlation_pairs (
            pair_id {t} PRIMARY KEY, asset_a {t} NOT NULL, asset_b {t} NOT NULL,
            label {t} NOT NULL, description {t})""",
        f"""CREATE TABLE IF NOT EXISTS correlation_series (
            id {auto}, pair_id {t} NOT NULL, date {t} NOT NULL,
            corr_30d REAL, corr_90d REAL, zscore_30d REAL, zscore_90d REAL,
            sign_flip_30 INTEGER DEFAULT 0, sign_flip_90 INTEGER DEFAULT 0,
            is_anomaly INTEGER DEFAULT 0, anomaly_type {t}, inserted_at {t} NOT NULL,
            UNIQUE(pair_id, date))""",
        f"""CREATE TABLE IF NOT EXISTS correlation_anomalies (
            id {auto}, pair_id {t} NOT NULL, detected_date {t} NOT NULL,
            corr_30d REAL, corr_90d REAL, zscore_30d REAL, zscore_90d REAL,
            anomaly_type {t} NOT NULL, resolved INTEGER DEFAULT 0, inserted_at {t} NOT NULL)""",
        f"""CREATE TABLE IF NOT EXISTS correlation_explanations (
            id {auto}, snapshot_date {t} NOT NULL UNIQUE,
            explanation {t} NOT NULL, model {t} NOT NULL, generated_at {t} NOT NULL)""",
    ]

    for sql in tables:
        try:
            cur.execute(sql)
        except Exception as e:
            print(f"  Table warning: {e}")

    conn.commit()
    conn.close()

setup_db()


# ─────────────────────────────────────────────
# EMAIL HELPER
# ─────────────────────────────────────────────
def send_email(to_addr, subject, html_body):
    gmail_user = os.getenv("GMAIL_USER")
    gmail_pass = os.getenv("GMAIL_APP_PASS")
    if not gmail_user or not gmail_pass:
        print("  Warning: GMAIL_USER or GMAIL_APP_PASS not set — email not sent")
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = gmail_user
    msg["To"]      = to_addr
    msg.attach(MIMEText(html_body, "html"))
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(gmail_user, gmail_pass)
            server.sendmail(gmail_user, to_addr, msg.as_string())
        return True
    except Exception as e:
        print(f"  Email error: {e}")
        return False


# ─────────────────────────────────────────────
# ACCESS ROUTES
# ─────────────────────────────────────────────
@app.route("/api/request-access", methods=["POST"])
def api_request_access():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data received"}), 400
    name    = data.get("name", "").strip()
    email   = data.get("email", "").strip()
    company = data.get("company", "").strip()
    role    = data.get("role", "").strip()
    reason  = data.get("reason", "").strip()
    if not name or not email:
        return jsonify({"error": "Name and email are required"}), 400
    execute_db("""
        INSERT INTO access_requests (name,email,company,role,reason,status,requested_at)
        VALUES (?,?,?,?,?,'pending',?)
    """, (name, email, company, role, reason, datetime.now().isoformat()))
    send_email(
        to_addr="costelloeconor@gmail.com",
        subject=f"[Quant Lab] New access request from {name} — {company or 'No company'}",
        html_body=f"""<div style="font-family:Arial,sans-serif;max-width:600px;padding:32px;">
          <h2 style="color:#1a4a3a">New Access Request</h2>
          <p><strong>Name:</strong> {name}</p>
          <p><strong>Email:</strong> {email}</p>
          <p><strong>Company:</strong> {company or '—'}</p>
          <p><strong>Role:</strong> {role or '—'}</p>
          <p><strong>Reason:</strong> {reason or '—'}</p>
          <a href="https://app.costelloelabs.com/dashboard" style="background:#1a4a3a;color:#fff;padding:10px 20px;border-radius:4px;text-decoration:none;display:inline-block;margin-top:16px">View Dashboard →</a>
        </div>"""
    )
    return jsonify({"success": True, "message": "Request received"})


# ─────────────────────────────────────────────
# PAGE ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("landing.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/yield-curve")
def yield_curve_page():
    return render_template("yield_curve.html")

@app.route("/vol-surface")
def vol_surface_page():
    return render_template("vol_surface.html")

@app.route("/correlations")
def correlations_page():
    return render_template("correlations.html")

@app.route("/health")
def health():
    return jsonify({"status": "ok", "db": "postgres" if USE_POSTGRES else "sqlite"})


# ─────────────────────────────────────────────
# RTR API ROUTES
# ─────────────────────────────────────────────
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
        rows = query_db("""SELECT id, event_type, event_name, release_date, release_time,
                   actual, forecast, surprise, unit FROM macro_events
                   WHERE event_type = ? ORDER BY release_date DESC""", (event_type,))
    else:
        rows = query_db("""SELECT id, event_type, event_name, release_date, release_time,
                   actual, forecast, surprise, unit FROM macro_events ORDER BY release_date DESC""")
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
    event = query_db("""SELECT id, event_type, event_name, release_date, release_time,
               actual, forecast, surprise, unit FROM macro_events WHERE id = ?""", (event_id,))
    if not event:
        return jsonify({"error": f"Event {event_id} not found"}), 404
    assets = query_db("""SELECT ticker, label, asset_type, date, open, close, high, low, pct_change
               FROM market_reactions WHERE event_id = ? ORDER BY ticker""", (event_id,))
    return jsonify({"event": event[0], "assets": assets})

@app.route("/api/explanation")
def api_explanation():
    event_id = request.args.get("event_id")
    if not event_id:
        return jsonify({"exists": False})
    rows = query_db("SELECT explanation, model, generated_at FROM ai_explanations WHERE event_id = ?", (event_id,))
    if rows:
        return jsonify({"exists": True, "explanation": rows[0]["explanation"],
                        "model": rows[0]["model"], "generated_at": rows[0]["generated_at"]})
    return jsonify({"exists": False})

@app.route("/api/explain")
def api_explain():
    event_id = request.args.get("event_id")
    if not event_id:
        return jsonify({"error": "event_id required"}), 400
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    event = query_db("""SELECT id, event_type, event_name, release_date, release_time,
               actual, forecast, surprise, unit FROM macro_events WHERE id = ?""", (event_id,))
    if not event:
        return jsonify({"error": f"Event {event_id} not found"}), 404
    assets = query_db("""SELECT ticker, label, asset_type, date, open, close, high, low, pct_change
               FROM market_reactions WHERE event_id = ? ORDER BY ticker""", (event_id,))
    if not assets:
        return jsonify({"error": "No market reaction data for this event."}), 404

    evt = event[0]
    surprise_val  = evt.get("surprise", 0) or 0
    surprise_dir  = "beat" if surprise_val > 0 else "missed" if surprise_val < 0 else "met"
    surprise_sign = "+" if surprise_val > 0 else ""
    asset_lines   = [f"  {a['label']:<20} {'▲' if a['pct_change'] >= 0 else '▼'} {a['pct_change']:+.2f}%  (open {a['open']:.2f} → close {a['close']:.2f})" for a in assets]
    prompt = f"""You are a concise macro markets analyst. Explain the market reaction below in plain English.

EVENT: {evt['event_type']} — {evt['event_name']} on {evt['release_date']}
Actual: {evt['actual']} {evt['unit']} | Forecast: {evt['forecast']} {evt['unit']} | Surprise: {surprise_sign}{surprise_val} ({surprise_dir})

MARKET MOVES:
{chr(10).join(asset_lines)}

Write 3 sharp sentences: (1) what the print meant, (2) why each asset moved, (3) the one-line narrative. Under 80 words. Bloomberg terminal style. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full_text = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]) as stream:
                for chunk in stream.text_stream:
                    full_text.append(chunk)
                    yield f"data: {chunk.replace(chr(10), '||')}\n\n"
            complete = "".join(full_text)
            save_sql = "INSERT OR REPLACE INTO ai_explanations (event_id, explanation, model, generated_at) VALUES (?,?,?,?)" if not USE_POSTGRES else "INSERT INTO ai_explanations (event_id, explanation, model, generated_at) VALUES (%s,%s,%s,%s) ON CONFLICT (event_id) DO UPDATE SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at"
            conn = get_conn()
            conn.cursor().execute(save_sql, (event_id, complete, model, datetime.now().isoformat()))
            conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────
# YIELD CURVE API ROUTES
# ─────────────────────────────────────────────
@app.route("/api/yield-curve/tenors")
def api_yield_tenors():
    rows = query_db("SELECT series_id, label, tenor_years, display_order FROM yield_tenors ORDER BY display_order")
    return jsonify(rows)

@app.route("/api/yield-curve/latest")
def api_yield_latest():
    rows = query_db("""SELECT date, COUNT(*) as n FROM yield_curve
        GROUP BY date HAVING n >= 8 ORDER BY date DESC LIMIT 1""")
    if not rows:
        return jsonify({"error": "No yield curve data. Run fetch_yield_curve.py first."}), 404
    latest_date = rows[0]["date"]
    curve = query_db("""SELECT yt.label, yt.tenor_years, yt.display_order, yc.yield_pct, yc.date
        FROM yield_curve yc JOIN yield_tenors yt ON yt.series_id = yc.series_id
        WHERE yc.date = ? ORDER BY yt.display_order""", (latest_date,))
    return jsonify({"date": latest_date, "curve": curve})

@app.route("/api/yield-curve/date")
def api_yield_date():
    target_date = request.args.get("d")
    if not target_date:
        return jsonify({"error": "d parameter required (YYYY-MM-DD)"}), 400
    rows = query_db("""SELECT date, COUNT(*) as n,
               ABS(julianday(date) - julianday(?)) as diff
        FROM yield_curve GROUP BY date HAVING n >= 8 ORDER BY diff ASC LIMIT 1""", (target_date,))
    if not rows:
        return jsonify({"error": "No data near that date"}), 404
    actual_date = rows[0]["date"]
    curve = query_db("""SELECT yt.label, yt.tenor_years, yt.display_order, yc.yield_pct, yc.date
        FROM yield_curve yc JOIN yield_tenors yt ON yt.series_id = yc.series_id
        WHERE yc.date = ? ORDER BY yt.display_order""", (actual_date,))
    return jsonify({"date": actual_date, "requested": target_date, "curve": curve})

@app.route("/api/yield-curve/history")
def api_yield_history():
    years = int(request.args.get("years", 5))
    start = (datetime.today() - timedelta(days=365*years)).strftime("%Y-%m-%d")
    rows_2y  = query_db("SELECT date, yield_pct FROM yield_curve WHERE series_id = 'DGS2' AND date >= ? ORDER BY date ASC", (start,))
    rows_10y = query_db("SELECT date, yield_pct FROM yield_curve WHERE series_id = 'DGS10' AND date >= ? ORDER BY date ASC", (start,))
    map_2y   = {r["date"]: r["yield_pct"] for r in rows_2y}
    map_10y  = {r["date"]: r["yield_pct"] for r in rows_10y}
    dates    = sorted(set(map_2y.keys()) & set(map_10y.keys()))
    spread   = [{"date": d, "spread": round(map_10y[d] - map_2y[d], 4)} for d in dates]
    return jsonify({"two_year": rows_2y, "ten_year": rows_10y, "spread_2s10s": spread})

@app.route("/api/yield-curve/explain", methods=["POST"])
def api_yield_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500

    data          = request.get_json()
    analysis_type = data.get("analysis_type", "curve")
    curve         = data.get("curve", [])
    compare_curve = data.get("compare_curve")
    curve_date    = data.get("curve_date", "latest")
    compare_date  = data.get("compare_date")
    shift         = data.get("shift", {})
    force_new     = data.get("force_new", False)

    if not curve:
        return jsonify({"error": "No curve data provided"}), 400

    if not force_new:
        cached = query_db("""SELECT explanation, model, generated_at FROM yield_curve_analyses
            WHERE analysis_type = ? AND curve_date = ?
            AND (compare_date = ? OR (compare_date IS NULL AND ? = ''))
            ORDER BY generated_at DESC LIMIT 1""",
            (analysis_type, curve_date, compare_date or "", compare_date or ""))
        if cached:
            def stream_cached():
                text = cached[0]["explanation"]; chunk = ""
                for w in text.split(" "):
                    chunk += w + " "
                    if len(chunk) > 30: yield f"data: {chunk.replace(chr(10), '||')}\n\n"; chunk = ""
                if chunk: yield f"data: {chunk.replace(chr(10), '||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(stream_cached()), mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def fmt_curve(c):
        return "\n".join(f"  {p['label']:<5} {p['yield_pct']:.3f}%" for p in c)

    def calc_spreads(c):
        y = {p["label"]: p["yield_pct"] for p in c}
        s = {}
        if "2Y" in y and "10Y" in y: s["2s10s"] = round((y["10Y"] - y["2Y"]) * 100, 1)
        if "3M" in y and "10Y" in y: s["3m10y"] = round((y["10Y"] - y["3M"]) * 100, 1)
        if "2Y" in y and "30Y" in y: s["2s30s"] = round((y["30Y"] - y["2Y"]) * 100, 1)
        return s

    active_shifts = {k: v for k, v in shift.items() if abs(v) > 0.01}
    shift_desc = ", ".join(f"{k} {v:+.0f}bps" for k, v in active_shifts.items()) or "none"

    if analysis_type == "comparison" and compare_curve:
        curr_spreads = calc_spreads(curve)
        comp_spreads = calc_spreads(compare_curve)
        curr_y = {p["label"]: p["yield_pct"] for p in curve}
        comp_y = {p["label"]: p["yield_pct"] for p in compare_curve}
        common = [p["label"] for p in curve if p["label"] in comp_y]
        moves  = "\n".join(f"  {t:<5} {comp_y[t]:.3f}% -> {curr_y[t]:.3f}%  ({(curr_y[t]-comp_y[t])*100:+.0f}bps)" for t in common)
        prompt = f"""You are a fixed income strategist. Compare these two US Treasury yield curves.

CURRENT ({curve_date}):
{fmt_curve(curve)}
Spreads: 2s10s={curr_spreads.get('2s10s','?')}bps  3m10y={curr_spreads.get('3m10y','?')}bps

HISTORICAL ({compare_date}):
{fmt_curve(compare_curve)}
Spreads: 2s10s={comp_spreads.get('2s10s','?')}bps  3m10y={comp_spreads.get('3m10y','?')}bps

MOVES SINCE {compare_date}:
{moves}

Write 4 bullet points (2 sentences each): historical context, tenor moves, spread dynamics, portfolio implications. Under 120 words. Rates desk style. Numbers only, no padding. No disclaimers."""
    else:
        spreads = calc_spreads(curve)
        spread_lines = "\n".join(f"  {k}: {v:+.1f}bps" for k, v in spreads.items())
        prompt = f"""You are a fixed income strategist. Analyse the US Treasury yield curve.

DATE: {curve_date}

YIELD CURVE:
{fmt_curve(curve)}

KEY SPREADS:
{spread_lines}

DEFORMATION APPLIED: {shift_desc}

Write 4 bullet points (2 sentences each): curve shape & signal, spread interpretation, deformation scenario, cross-asset implication. Under 120 words. Use every number given. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full_text = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]) as stream:
                for chunk in stream.text_stream:
                    full_text.append(chunk)
                    yield f"data: {chunk.replace(chr(10), '||')}\n\n"
            complete = "".join(full_text)
            conn = get_conn(); cur = conn.cursor()
            if USE_POSTGRES:
                cur.execute("""INSERT INTO yield_curve_analyses
                    (analysis_type,curve_date,compare_date,deformation,explanation,model,generated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (analysis_type,curve_date,compare_date)
                    DO UPDATE SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at""",
                    (analysis_type, curve_date, compare_date, shift_desc, complete, model, datetime.now().isoformat()))
            else:
                cur.execute("""INSERT OR REPLACE INTO yield_curve_analyses
                    (analysis_type,curve_date,compare_date,deformation,explanation,model,generated_at)
                    VALUES (?,?,?,?,?,?,?)""",
                    (analysis_type, curve_date, compare_date, shift_desc, complete, model, datetime.now().isoformat()))
            conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────
# VOL SURFACE API ROUTES
# ─────────────────────────────────────────────
@app.route("/api/vol/tickers")
def api_vol_tickers():
    rows = query_db("""SELECT DISTINCT ticker, label, spot_price, fetch_date, total_contracts
        FROM option_snapshots ORDER BY fetch_date DESC, ticker""")
    return jsonify(rows)

@app.route("/api/vol/surface")
def api_vol_surface():
    ticker     = request.args.get("ticker", "XLE").upper()
    opt_type   = request.args.get("type", "call").lower()
    fetch_date = request.args.get("date", "")
    if not fetch_date:
        rows = query_db("SELECT fetch_date FROM option_snapshots WHERE ticker = ? ORDER BY fetch_date DESC LIMIT 1", (ticker,))
        if not rows:
            return jsonify({"error": f"No data for {ticker}. Run fetch_options.py first."}), 404
        fetch_date = rows[0]["fetch_date"]
    snap = query_db("SELECT spot_price FROM option_snapshots WHERE ticker = ? AND fetch_date = ?", (ticker, fetch_date))
    spot = snap[0]["spot_price"] if snap else None
    contracts = query_db("""SELECT expiry_date, dte, strike, moneyness, implied_vol,
               bid, ask, mid, volume, open_interest, is_clean, iv_source
        FROM option_contracts WHERE ticker = ? AND fetch_date = ? AND option_type = ?
        ORDER BY dte ASC, moneyness ASC""", (ticker, fetch_date, opt_type))
    if not contracts:
        return jsonify({"error": f"No {opt_type} data for {ticker} on {fetch_date}"}), 404
    expiries = {}
    for c in contracts:
        key = c["expiry_date"]
        if key not in expiries:
            expiries[key] = {"expiry": key, "dte": c["dte"], "contracts": []}
        expiries[key]["contracts"].append({
            "strike": c["strike"], "moneyness": c["moneyness"],
            "iv": c["implied_vol"], "iv_pct": round(c["implied_vol"] * 100, 2),
            "bid": c["bid"], "ask": c["ask"], "mid": c["mid"],
            "volume": c["volume"], "oi": c["open_interest"], "clean": c["is_clean"],
        })
    all_ivs = [c["implied_vol"] for c in contracts if c["is_clean"]]
    clean_count = sum(1 for c in contracts if c["is_clean"])
    return jsonify({
        "ticker": ticker, "fetch_date": fetch_date, "option_type": opt_type, "spot": spot,
        "total": len(contracts), "clean": clean_count,
        "avg_iv": round(sum(all_ivs)/len(all_ivs)*100, 2) if all_ivs else None,
        "expiries": list(expiries.values()),
    })

@app.route("/api/vol/explain", methods=["POST"])
def api_vol_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data          = request.get_json()
    ticker        = data.get("ticker", "")
    fetch_date    = data.get("fetch_date", "")
    spot          = data.get("spot", 0)
    avg_iv        = data.get("avg_iv", 0)
    expiries      = data.get("expiries", [])
    analysis_type = data.get("analysis_type", "surface")
    label         = data.get("label", ticker)
    force_new     = data.get("force_new", False)

    if not force_new:
        cached = query_db("""SELECT explanation, model, generated_at FROM vol_surface_analyses
            WHERE ticker=? AND fetch_date=? AND analysis_type=? ORDER BY generated_at DESC LIMIT 1""",
            (ticker, fetch_date, analysis_type))
        if cached:
            def stream_cached():
                text = cached[0]["explanation"]; chunk = ""
                for w in text.split(" "):
                    chunk += w + " "
                    if len(chunk) > 30: yield f"data: {chunk.replace(chr(10), '||')}\n\n"; chunk = ""
                if chunk: yield f"data: {chunk.replace(chr(10), '||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(stream_cached()), mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    expiry_lines = "\n".join(
        f"  {e['expiry']} ({e['dte']}d)  ATM IV: {e.get('atm_iv', 0):.1f}%  Skew: {e.get('skew', 0):.1f}%  Contracts: {e.get('contracts', 0)}"
        for e in expiries
    )
    if len(expiries) >= 2:
        front_iv = expiries[0].get('atm_iv', 0)
        back_iv  = expiries[-1].get('atm_iv', 0)
        term_str = "backwardation (front IV > back)" if front_iv > back_iv else "contango (vol term structure upward sloping)"
    else:
        term_str = "insufficient expiries"

    prompt = f"""You are a derivatives strategist specialising in energy options. Analyse this vol surface for {label} ({ticker}).

DATE: {fetch_date}  |  SPOT: ${spot:.2f}  |  AVG IV: {avg_iv:.1f}%  |  TERM STRUCTURE: {term_str}

EXPIRY BREAKDOWN:
{expiry_lines}

Write 4 bullet points (2 sentences each): IV level, term structure, skew, strategy implication. Under 120 words. Energy desk style. Every number counts. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full_text = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]) as stream:
                for chunk in stream.text_stream:
                    full_text.append(chunk)
                    yield f"data: {chunk.replace(chr(10), '||')}\n\n"
            complete = "".join(full_text)
            conn = get_conn(); cur = conn.cursor()
            if USE_POSTGRES:
                cur.execute("""INSERT INTO vol_surface_analyses (ticker,fetch_date,analysis_type,explanation,model,generated_at)
                    VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (ticker,fetch_date,analysis_type)
                    DO UPDATE SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at""",
                    (ticker, fetch_date, analysis_type, complete, model, datetime.now().isoformat()))
            else:
                cur.execute("""INSERT OR REPLACE INTO vol_surface_analyses
                    (ticker,fetch_date,analysis_type,explanation,model,generated_at) VALUES (?,?,?,?,?,?)""",
                    (ticker, fetch_date, analysis_type, complete, model, datetime.now().isoformat()))
            conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────
# FACTOR ANALYZER API ROUTES
# ─────────────────────────────────────────────
@app.route("/factor-analyzer")
def factor_analyzer_page():
    return render_template("factor_analyzer.html")


@app.route("/api/factors/analyse", methods=["POST"])
def api_factors_analyse():
    data      = request.get_json()
    ticker    = data.get("ticker", "").upper().strip()
    years     = int(data.get("years", 2))
    force_new = data.get("force_new", False)
    if not ticker:
        return jsonify({"error": "ticker required"}), 400
    today = datetime.now().strftime("%Y-%m-%d")
    if not force_new:
        cached = query_db("""SELECT id, results_json, inserted_at FROM factor_analyses
            WHERE ticker=? AND analysis_date=? AND years=? ORDER BY inserted_at DESC LIMIT 1""",
            (ticker, today, years))
        if cached:
            r = json.loads(cached[0]["results_json"])
            r["cached"] = True; r["cached_at"] = cached[0]["inserted_at"]
            r["analysis_id"] = cached[0]["id"]
            return jsonify(r)
    try:
        from fetch_factors import analyse_ticker
        conn = get_conn()
        results = analyse_ticker(ticker, years, conn)
        conn.close()
        saved = query_db("""SELECT id FROM factor_analyses
            WHERE ticker=? AND analysis_date=? AND years=? ORDER BY inserted_at DESC LIMIT 1""",
            (ticker, today, years))
        results["cached"] = False
        results["analysis_id"] = saved[0]["id"] if saved else None
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/factors/recent")
def api_factors_recent():
    rows = query_db("""SELECT DISTINCT ticker, company_name, sector,
               MAX(analysis_date) as last_date, r_squared, alpha_annual
        FROM factor_analyses GROUP BY ticker ORDER BY last_date DESC LIMIT 12""")
    return jsonify(rows)

@app.route("/api/factors/explain", methods=["POST"])
def api_factors_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data = request.get_json()
    analysis_id = data.get("analysis_id")
    results     = data.get("results", {})
    force_new   = data.get("force_new", False)
    if not results:
        return jsonify({"error": "results required"}), 400

    if analysis_id and not force_new:
        cached = query_db("""SELECT explanation, model, generated_at FROM factor_explanations
            WHERE analysis_id=? ORDER BY generated_at DESC LIMIT 1""", (analysis_id,))
        if cached:
            def sc():
                text = cached[0]["explanation"]; chunk = ""
                for w in text.split(" "):
                    chunk += w + " "
                    if len(chunk) > 30: yield f"data: {chunk.replace(chr(10), '||')}\n\n"; chunk = ""
                if chunk: yield f"data: {chunk.replace(chr(10), '||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(sc()), mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    fl = {"market": "Market Beta", "value": "Value (HML)", "size": "Size (SMB)", "momentum": "Momentum", "lowvol": "Low Volatility"}
    loadings   = results.get("loadings", {})
    t_stats    = results.get("t_stats", {})
    p_values   = results.get("p_values", {})
    r2         = results.get("r_squared", 0)
    alpha      = results.get("alpha_annual", 0)
    alpha_pval = results.get("alpha_pvalue", 1)
    idio       = results.get("residual_std", 0)
    ticker     = results.get("ticker", "")
    company    = results.get("company_name", ticker)
    sector     = results.get("sector", "")
    years      = results.get("years", 2)
    flines = "\n".join(
        f"  {fl.get(f,f):<18} β={v:+.4f}  t={t_stats.get(f,0):+.2f}  p={p_values.get(f,1):.4f}{'***' if p_values.get(f,1)<0.001 else '**' if p_values.get(f,1)<0.01 else '*' if p_values.get(f,1)<0.05 else ''}"
        for f, v in loadings.items()
    )
    sig = [f for f, p in p_values.items() if p < 0.05]
    prompt = f"""You are a quantitative equity analyst. Explain this factor analysis in plain English.

STOCK: {company} ({ticker}) — {sector}  |  {years}yr analysis

FACTOR LOADINGS:
{flines}

MODEL FIT: R²={r2:.4f} ({r2*100:.1f}% explained)  Alpha={alpha*100:+.2f}%/yr (p={alpha_pval:.4f})  Idio Vol={idio*100:.2f}%/yr
Significant factors: {', '.join(fl.get(f,f) for f in sig) or 'None'}

Write 4 bullet points (2 sentences each): factor character, alpha quality, R² interpretation, one-line summary. Under 120 words. Quant note style. Use the betas and p-values. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]) as s:
                for chunk in s.text_stream:
                    full.append(chunk)
                    yield f"data: {chunk.replace(chr(10), '||')}\n\n"
            complete = "".join(full)
            if analysis_id:
                conn = get_conn(); cur = conn.cursor()
                if USE_POSTGRES:
                    cur.execute("""INSERT INTO factor_explanations (analysis_id,explanation,model,generated_at)
                        VALUES (%s,%s,%s,%s) ON CONFLICT (analysis_id) DO UPDATE
                        SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at""",
                        (analysis_id, complete, model, datetime.now().isoformat()))
                else:
                    cur.execute("""INSERT OR REPLACE INTO factor_explanations
                        (analysis_id,explanation,model,generated_at) VALUES (?,?,?,?)""",
                        (analysis_id, complete, model, datetime.now().isoformat()))
                conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────
# CORRELATIONS API ROUTES
# ─────────────────────────────────────────────

@app.route("/api/correlations/pairs")
def api_corr_pairs():
    """Returns all pair metadata."""
    rows = query_db("""
        SELECT cp.pair_id, cp.asset_a, cp.asset_b, cp.label, cp.description,
               cs.corr_30d, cs.corr_90d, cs.zscore_30d, cs.zscore_90d,
               cs.is_anomaly, cs.anomaly_type, cs.date as latest_date
        FROM correlation_pairs cp
        LEFT JOIN correlation_series cs ON cs.pair_id = cp.pair_id
            AND cs.date = (SELECT MAX(date) FROM correlation_series WHERE pair_id = cp.pair_id)
        ORDER BY cp.pair_id
    """)
    return jsonify(rows)


@app.route("/api/correlations/series")
def api_corr_series():
    """
    Returns full time series for one pair.
    GET /api/correlations/series?pair=spy_tlt&days=365
    """
    pair_id = request.args.get("pair", "spy_tlt")
    days    = int(request.args.get("days", 365))
    start   = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")

    rows = query_db("""
        SELECT date, corr_30d, corr_90d, zscore_30d, zscore_90d,
               sign_flip_30, sign_flip_90, is_anomaly, anomaly_type
        FROM correlation_series
        WHERE pair_id = ? AND date >= ?
        ORDER BY date ASC
    """, (pair_id, start))

    if not rows:
        return jsonify({"error": f"No data for {pair_id}. Run fetch_correlations.py first."}), 404

    return jsonify({
        "pair_id": pair_id,
        "days":    days,
        "count":   len(rows),
        "series":  rows,
        "anomaly_count": sum(1 for r in rows if r["is_anomaly"]),
    })


@app.route("/api/correlations/anomalies")
def api_corr_anomalies():
    """Returns all currently flagged anomalies."""
    rows = query_db("""
        SELECT ca.pair_id, cp.label, cp.asset_a, cp.asset_b,
               ca.detected_date, ca.corr_30d, ca.corr_90d,
               ca.zscore_30d, ca.zscore_90d, ca.anomaly_type
        FROM correlation_anomalies ca
        JOIN correlation_pairs cp ON cp.pair_id = ca.pair_id
        WHERE ca.resolved = 0
        ORDER BY ca.detected_date DESC
        LIMIT 20
    """)
    return jsonify(rows)


@app.route("/api/correlations/heatmap")
def api_corr_heatmap():
    """
    Returns latest correlation matrix across all assets for heatmap display.
    """
    rows = query_db("""
        SELECT pair_id, corr_30d, corr_90d, is_anomaly
        FROM correlation_series cs
        WHERE date = (SELECT MAX(date) FROM correlation_series WHERE pair_id = cs.pair_id)
    """)
    return jsonify(rows)


@app.route("/api/correlations/explain", methods=["POST"])
def api_corr_explain():
    """
    Streams Claude explanation of current correlation anomalies.
    Saves to correlation_explanations table.

    POST { pairs: [{pair_id, label, corr_30d, corr_90d, zscore_30d, zscore_90d, anomaly_type}],
           snapshot_date, force_new }
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500

    data          = request.get_json()
    pairs         = data.get("pairs", [])
    snapshot_date = data.get("snapshot_date", datetime.now().strftime("%Y-%m-%d"))
    force_new     = data.get("force_new", False)

    if not pairs:
        return jsonify({"error": "pairs required"}), 400

    # Check cache
    if not force_new:
        cached = query_db("""
            SELECT explanation, model, generated_at FROM correlation_explanations
            WHERE snapshot_date = ? ORDER BY generated_at DESC LIMIT 1
        """, (snapshot_date,))
        if cached:
            def stream_cached():
                text = cached[0]["explanation"]; chunk = ""
                for w in text.split(" "):
                    chunk += w + " "
                    if len(chunk) > 30: yield f"data: {chunk.replace(chr(10),'||')}\n\n"; chunk = ""
                if chunk: yield f"data: {chunk.replace(chr(10),'||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(stream_cached()), mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # Build prompt
    anomalies = [p for p in pairs if p.get("is_anomaly")]
    normal    = [p for p in pairs if not p.get("is_anomaly")]

    all_lines = "\n".join(
        f"  {p['label']:<28} 30d={p.get('corr_30d',0):+.3f}  90d={p.get('corr_90d',0):+.3f}"
        f"  Z(30)={p.get('zscore_30d',0):+.1f}σ  Z(90)={p.get('zscore_90d',0):+.1f}σ"
        f"{'  ⚠ '+p['anomaly_type'] if p.get('is_anomaly') and p.get('anomaly_type') else ''}"
        for p in pairs
    )

    anomaly_detail = ""
    if anomalies:
        anomaly_detail = "\n\nFLAGGED ANOMALIES:\n" + "\n".join(
            f"  {a['label']}: {a.get('anomaly_type','')}"
            for a in anomalies
        )

    prompt = f"""You are a cross-asset macro strategist. Analyse the current correlation matrix and flag any regime shifts.

DATE: {snapshot_date}

CROSS-ASSET CORRELATIONS (30-day and 90-day rolling):
{all_lines}
{anomaly_detail}

CONTEXT:
- SPY/TLT normally negative (-0.4 to -0.6) — turns positive in stagflation
- SPY/VIX normally strongly negative (-0.6 to -0.8) — breakdown = vol dislocation
- XLE/CL=F normally highly positive (+0.6 to +0.8) — breakdown = sector decoupling
- GLD/DXY normally negative — both rising = global stress signal
- Z-score flags: current correlation vs 252-day rolling mean/std

Write 4 bullet points (2 sentences each): regime assessment, key anomalies, macro explanation, what to watch. Under 120 words. Cross-asset desk style. Cite correlation numbers. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full_text = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]) as stream:
                for chunk in stream.text_stream:
                    full_text.append(chunk)
                    yield f"data: {chunk.replace(chr(10), '||')}\n\n"

            complete = "".join(full_text)
            conn = get_conn(); cur = conn.cursor()
            if USE_POSTGRES:
                cur.execute("""
                    INSERT INTO correlation_explanations (snapshot_date,explanation,model,generated_at)
                    VALUES (%s,%s,%s,%s)
                    ON CONFLICT (snapshot_date) DO UPDATE
                    SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at
                """, (snapshot_date, complete, model, datetime.now().isoformat()))
            else:
                cur.execute("""
                    INSERT OR REPLACE INTO correlation_explanations
                    (snapshot_date,explanation,model,generated_at) VALUES (?,?,?,?)
                """, (snapshot_date, complete, model, datetime.now().isoformat()))
            conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
@app.route("/momentum")
def momentum_page():
    return render_template("momentum.html")


@app.route("/api/momentum/run", methods=["POST"])
def api_momentum_run():
    """
    Runs the momentum backtest (or returns cached result from today).
    POST { force_new: false }
    """
    data      = request.get_json() or {}
    force_new = data.get("force_new", False)
    today     = datetime.now().strftime("%Y-%m-%d")

    if not force_new:
        cached = query_db("""
            SELECT id, results_json, inserted_at FROM momentum_runs
            WHERE run_date = ? ORDER BY inserted_at DESC LIMIT 1
        """, (today,))
        if cached:
            r = json.loads(cached[0]["results_json"])
            r["cached"]    = True
            r["run_id"]    = cached[0]["id"]
            r["cached_at"] = cached[0]["inserted_at"]
            return jsonify(r)

    try:
        from fetch_momentum import run_backtest, setup_tables as mt_setup
        conn = get_conn()
        cur  = conn.cursor()
        for sql in [
            """CREATE TABLE IF NOT EXISTS momentum_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT NOT NULL,
                params_json TEXT NOT NULL, results_json TEXT NOT NULL,
                inserted_at TEXT NOT NULL, UNIQUE(run_date))""",
            """CREATE TABLE IF NOT EXISTS momentum_explanations (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL UNIQUE,
                explanation TEXT NOT NULL, model TEXT NOT NULL, generated_at TEXT NOT NULL)"""
        ]:
            try: cur.execute(sql)
            except: pass
        conn.commit()
        results = run_backtest(conn)
        conn.close()
        results["cached"] = False
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/momentum/latest")
def api_momentum_latest():
    """Returns the most recent backtest result from DB."""
    rows = query_db("""
        SELECT id, run_date, results_json, inserted_at
        FROM momentum_runs ORDER BY run_date DESC LIMIT 1
    """)
    if not rows:
        return jsonify({"error": "No backtest run yet. Click Run Backtest."}), 404
    r = json.loads(rows[0]["results_json"])
    r["run_id"]    = rows[0]["id"]
    r["cached"]    = True
    r["cached_at"] = rows[0]["inserted_at"]
    return jsonify(r)


@app.route("/api/momentum/explain", methods=["POST"])
def api_momentum_explain():
    """Streams Claude explanation of the momentum strategy results."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500

    data      = request.get_json()
    run_id    = data.get("run_id")
    results   = data.get("results", {})
    force_new = data.get("force_new", False)

    if not results:
        return jsonify({"error": "results required"}), 400

    # Check cache
    if run_id and not force_new:
        cached = query_db("""
            SELECT explanation, model, generated_at FROM momentum_explanations
            WHERE run_id=? ORDER BY generated_at DESC LIMIT 1
        """, (run_id,))
        if cached:
            def sc():
                text = cached[0]["explanation"]; chunk = ""
                for w in text.split(" "):
                    chunk += w + " "
                    if len(chunk) > 30: yield f"data: {chunk.replace(chr(10),'||')}\n\n"; chunk = ""
                if chunk: yield f"data: {chunk.replace(chr(10),'||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(sc()), mimetype="text/event-stream",
                headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

    s = results.get("strategy", {})
    b = results.get("benchmark", {})
    p = results.get("params", {})

    prompt = f"""You are a quantitative portfolio manager writing a strategy research note.
Explain the performance of this momentum strategy in plain English.

STRATEGY: {p.get('lookback_months',12)}-{p.get('skip_months',1)} Month Momentum
UNIVERSE: 10 S&P 500 sector ETFs
CONSTRUCTION: Long top {p.get('long_n',3)} sectors, Short bottom {p.get('short_n',3)} sectors, monthly rebalance
PERIOD: {s.get('n_months',0)} months (~{round(s.get('n_months',0)/12,1)} years)

PERFORMANCE vs BENCHMARK (SPY):
  Metric              Strategy      SPY
  Total Return        {s.get('total_return',0):+.1f}%         {b.get('total_return',0):+.1f}%
  CAGR                {s.get('cagr',0):+.1f}%          {b.get('cagr',0):+.1f}%
  Annual Volatility   {s.get('annual_vol',0):.1f}%          {b.get('annual_vol',0):.1f}%
  Sharpe Ratio        {s.get('sharpe',0):.3f}          {b.get('sharpe',0):.3f}
  Sortino Ratio       {s.get('sortino',0):.3f}          {b.get('sortino',0):.3f}
  Max Drawdown        {s.get('max_drawdown',0):.1f}%         {b.get('max_drawdown',0):.1f}%
  Calmar Ratio        {s.get('calmar',0):.3f}          {b.get('calmar',0):.3f}
  Hit Rate            {s.get('hit_rate',0):.1f}%          {b.get('hit_rate',0):.1f}%
  Avg Monthly Win     {s.get('avg_win',0):+.2f}%         {b.get('avg_win',0):+.2f}%
  Avg Monthly Loss    {s.get('avg_loss',0):+.2f}%         {b.get('avg_loss',0):+.2f}%
  Monthly Turnover    {s.get('turnover',0):.1f}%          —

Write 5 bullet points (2-3 sentences each):
1. SIGNAL — what 12-1 momentum is and why we skip the last month
2. RETURNS — CAGR and alpha vs SPY with the key numbers
3. RISK — Sharpe, Sortino, max drawdown and what they tell us
4. TRADES — hit rate, avg win/loss, turnover cost implications
5. VERDICT — one sharp sentence on whether it is worth running and when it breaks

Under 200 words total. Use every number given. No fluff. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=700,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    full.append(chunk)
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            complete = "".join(full)
            if run_id:
                conn = get_conn(); cur = conn.cursor()
                if USE_POSTGRES:
                    cur.execute("""INSERT INTO momentum_explanations (run_id,explanation,model,generated_at)
                        VALUES (%s,%s,%s,%s) ON CONFLICT (run_id) DO UPDATE
                        SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at""",
                        (run_id,complete,model,datetime.now().isoformat()))
                else:
                    cur.execute("""INSERT OR REPLACE INTO momentum_explanations
                        (run_id,explanation,model,generated_at) VALUES (?,?,?,?)""",
                        (run_id,complete,model,datetime.now().isoformat()))
                conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# MOMENTUM V2 ROUTES
# ─────────────────────────────────────────────

@app.route("/momentum-v2")
def momentum_v2_page():
    return render_template("momentum_v2.html")


@app.route("/api/momentum-v2/run", methods=["POST"])
def api_momentum_v2_run():
    data      = request.get_json() or {}
    force_new = data.get("force_new", False)
    today     = datetime.now().strftime("%Y-%m-%d")
    if not force_new:
        rows = query_db("SELECT universe, results_json FROM momentum_v2_runs WHERE run_date=? ORDER BY universe", (today,))
        if len(rows) >= 2:
            sector_row = next((r for r in rows if r["universe"]=="sector"), None)
            broad_row  = next((r for r in rows if r["universe"]=="broad"),  None)
            if sector_row and broad_row:
                return jsonify({"cached":True,"sector":json.loads(sector_row["results_json"]),"broad":json.loads(broad_row["results_json"])})
    try:
        from fetch_momentum_v2 import run_enhanced_backtest
        conn = get_conn(); cur = conn.cursor()
        for sql in [
            "CREATE TABLE IF NOT EXISTS momentum_v2_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT NOT NULL, universe TEXT NOT NULL, results_json TEXT NOT NULL, inserted_at TEXT NOT NULL, UNIQUE(run_date, universe))",
            "CREATE TABLE IF NOT EXISTS momentum_v2_explanations (id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT NOT NULL UNIQUE, explanation TEXT NOT NULL, model TEXT NOT NULL, generated_at TEXT NOT NULL)"
        ]:
            try: cur.execute(sql)
            except: pass
        conn.commit()
        results = run_enhanced_backtest(conn)
        conn.close()
        return jsonify({"cached":False,"sector":results["sector"],"broad":results["broad"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/momentum-v2/latest")
def api_momentum_v2_latest():
    date_rows = query_db("SELECT MAX(run_date) as d FROM momentum_v2_runs")
    if not date_rows or not date_rows[0]["d"]:
        return jsonify({"error": "No enhanced backtest run yet."}), 404
    latest = date_rows[0]["d"]
    rows = query_db("SELECT universe, results_json FROM momentum_v2_runs WHERE run_date=?", (latest,))
    result = {"cached": True}
    for r in rows:
        result[r["universe"]] = json.loads(r["results_json"])
    return jsonify(result)


@app.route("/api/momentum-v2/explain", methods=["POST"])
def api_momentum_v2_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error":"ANTHROPIC_API_KEY not set"}), 500
    data      = request.get_json()
    run_date  = data.get("run_date", datetime.now().strftime("%Y-%m-%d"))
    sector    = data.get("sector", {})
    broad     = data.get("broad", {})
    force_new = data.get("force_new", False)
    if not force_new:
        cached = query_db("SELECT explanation, model, generated_at FROM momentum_v2_explanations WHERE run_date=? ORDER BY generated_at DESC LIMIT 1", (run_date,))
        if cached:
            def sc():
                text=cached[0]["explanation"]; chunk=""
                for w in text.split(" "):
                    chunk+=w+" "
                    if len(chunk)>30: yield f"data: {chunk.replace(chr(10),'||')}\n\n"; chunk=""
                if chunk: yield f"data: {chunk.replace(chr(10),'||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(sc()), mimetype="text/event-stream", headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
    ss=sector.get("strategy",{}); sb=sector.get("benchmark",{})
    bs=broad.get("strategy",{});  flat=sector.get("flat_months",0); active=sector.get("active_months",0)
    prompt=f"""You are a quantitative portfolio manager writing a strategy research note.
Compare two enhanced momentum strategies vs SPY.

ENHANCEMENTS: (1) Vol-adjusted signal: momentum / trailing 21-day realised vol  (2) Crash filter: flat when SPY < 10-month SMA
CRASH FILTER: {flat} months flat out of {flat+active} total ({round(flat/(flat+active)*100,1) if flat+active>0 else 0}% of time)

SECTOR (10 ETFs): CAGR={ss.get('cagr',0):+.1f}% Sharpe={ss.get('sharpe',0):.3f} Sortino={ss.get('sortino',0):.3f} MaxDD={ss.get('max_drawdown',0):.1f}% Calmar={ss.get('calmar',0):.3f} HitRate={ss.get('hit_rate',0):.1f}%
BROAD  (20 ETFs): CAGR={bs.get('cagr',0):+.1f}% Sharpe={bs.get('sharpe',0):.3f} Sortino={bs.get('sortino',0):.3f} MaxDD={bs.get('max_drawdown',0):.1f}% Calmar={bs.get('calmar',0):.3f} HitRate={bs.get('hit_rate',0):.1f}%
SPY BENCHMARK:    CAGR={sb.get('cagr',0):+.1f}% Sharpe={sb.get('sharpe',0):.3f} MaxDD={sb.get('max_drawdown',0):.1f}%

Write 5 bullet points (2-3 sentences each):
1. ENHANCEMENTS — why vol-adjusted signal and crash filter improve the strategy
2. SECTOR — performance vs SPY, key numbers, is it worth the complexity?
3. BROAD — does the 20-asset universe help or add noise?
4. CRASH FILTER — what {flat} flat months tells us, cost vs benefit
5. RISKS — momentum crashes, crowding, what to add next

Under 200 words total. Every number matters. No disclaimers."""
    model="claude-sonnet-4-6"
    def generate():
        full=[]
        try:
            client=anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model,max_tokens=700,messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    full.append(chunk); yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            complete="".join(full)
            conn=get_conn(); cur=conn.cursor()
            if USE_POSTGRES:
                cur.execute("INSERT INTO momentum_v2_explanations (run_date,explanation,model,generated_at) VALUES (%s,%s,%s,%s) ON CONFLICT (run_date) DO UPDATE SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at",(run_date,complete,model,datetime.now().isoformat()))
            else:
                cur.execute("INSERT OR REPLACE INTO momentum_v2_explanations (run_date,explanation,model,generated_at) VALUES (?,?,?,?)",(run_date,complete,model,datetime.now().isoformat()))
            conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError: yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e: yield f"data: [ERROR] {str(e)}\n\n"
    return Response(stream_with_context(generate()), mimetype="text/event-stream", headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# MONTE CARLO ROUTES
# ─────────────────────────────────────────────

@app.route("/monte-carlo")
def monte_carlo_page():
    return render_template("monte_carlo.html")


@app.route("/api/mc/params")
def api_mc_params():
    """Estimates drift and vol from real data for a ticker."""
    ticker = request.args.get("ticker", "SPY").upper()
    try:
        from monte_carlo import estimate_params
        params = estimate_params(ticker, years=2)
        return jsonify(params)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/mc/run", methods=["POST"])
def api_mc_run():
    """
    Runs the Monte Carlo simulation.
    POST {
        ticker: "SPY",          // optional — if provided pulls real params
        S0: 500, mu: 12.0,      // manual overrides (pct values)
        sigma: 18.0,
        T: 1.0,                 // years
        n_paths: 5000,
        K: null,                // strike (null = ATM)
        r: 5.0,                 // risk-free rate %
        option_type: "call",
        initial_portfolio: 10000,
        lambda_j: 0.75,
        mu_j: -10.0,            // pct
        sigma_j: 15.0,          // pct
    }
    """
    data = request.get_json() or {}

    ticker             = data.get("ticker", None)
    S0                 = data.get("S0", None)
    mu                 = float(data["mu"]) / 100 if "mu" in data and data["mu"] is not None else None
    sigma              = float(data["sigma"]) / 100 if "sigma" in data and data["sigma"] is not None else None
    T                  = float(data.get("T", 1.0))
    n_paths            = min(int(data.get("n_paths", 5000)), 10000)
    K                  = float(data["K"]) if data.get("K") else None
    r                  = float(data.get("r", 5.0)) / 100
    option_type        = data.get("option_type", "call")
    initial_portfolio  = float(data.get("initial_portfolio", 10000))
    lambda_j           = float(data.get("lambda_j", 0.75))
    mu_j               = float(data.get("mu_j", -10.0)) / 100
    sigma_j            = float(data.get("sigma_j", 15.0)) / 100

    try:
        from monte_carlo import run_simulation
        result = run_simulation(
            ticker=ticker, S0=S0, mu=mu, sigma=sigma,
            T=T, n_paths=n_paths, K=K, r=r,
            option_type=option_type,
            initial_portfolio=initial_portfolio,
            lambda_j=lambda_j, mu_j=mu_j, sigma_j=sigma_j,
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/mc/explain", methods=["POST"])
def api_mc_explain():
    """Streams Claude explanation of the Monte Carlo results."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500

    data   = request.get_json()
    result = data.get("result", {})
    if not result:
        return jsonify({"error": "result required"}), 400

    p      = result.get("params", {})
    gs     = result.get("gbm_stats", {})
    ms     = result.get("merton_stats", {})
    opt    = result.get("options", {})
    var_g  = result.get("var", {}).get("gbm", {})
    var_m  = result.get("var", {}).get("merton", {})
    ticker = result.get("ticker", "")
    pi     = result.get("params_info") or {}

    prompt = f"""You are a quantitative analyst explaining Monte Carlo simulation results to a finance professional.

ASSET: {pi.get('name', ticker)} ({ticker})
PARAMETERS: S0=${p.get('S0',0):.2f}  μ={p.get('mu',0):.1f}%/yr  σ={p.get('sigma',0):.1f}%/yr
HORIZON: {p.get('T',1):.1f} year(s)  |  {p.get('n_paths',0):,} simulated paths
JUMP PARAMS: λ={p.get('lambda_j',0)} jumps/yr  avg jump={p.get('mu_j',0):.1f}%  jump σ={p.get('sigma_j',0):.1f}%

TERMINAL PRICE DISTRIBUTION:
              GBM          Merton Jump
  Mean:     ${gs.get('mean',0):.2f}        ${ms.get('mean',0):.2f}
  5th pct:  ${gs.get('p5',0):.2f}        ${ms.get('p5',0):.2f}
  95th pct: ${gs.get('p95',0):.2f}        ${ms.get('p95',0):.2f}
  Skewness: {gs.get('skewness',0):.3f}         {ms.get('skewness',0):.3f}
  Kurtosis: {gs.get('kurtosis',0):.3f}         {ms.get('kurtosis',0):.3f}
  Prob loss:{gs.get('prob_loss',0):.1f}%          {ms.get('prob_loss',0):.1f}%

OPTION PRICING (K=${opt.get('K',0):.2f}, T={opt.get('T',0):.1f}yr):
  Black-Scholes call:  ${opt.get('bs_call',0):.4f}
  GBM MC call:         ${opt.get('gbm_call_mc',0):.4f}  (±{opt.get('gbm_call_se',0):.4f} SE)
  Merton MC call:      ${opt.get('merton_call_mc',0):.4f}  (±{opt.get('merton_call_se',0):.4f} SE)

VALUE AT RISK (${p.get('initial_portfolio',10000):,.0f} portfolio):
              GBM          Merton Jump
  VaR 95%:  {var_g.get('0.95',{}).get('var',0):.1f}%           {var_m.get('0.95',{}).get('var',0):.1f}%
  CVaR 95%: {var_g.get('0.95',{}).get('cvar',0):.1f}%           {var_m.get('0.95',{}).get('cvar',0):.1f}%
  VaR 99%:  {var_g.get('0.99',{}).get('var',0):.1f}%           {var_m.get('0.99',{}).get('var',0):.1f}%
  CVaR 99%: {var_g.get('0.99',{}).get('cvar',0):.1f}%           {var_m.get('0.99',{}).get('cvar',0):.1f}%

Write 5 bullet points (2-3 sentences each):
1. GBM — what it is, what mu and sigma mean, why log-normal
2. DISTRIBUTION — prob of loss, 5th/95th pct, skew interpretation  
3. JUMP DIFFUSION — what Merton adds, how VaR/CVaR differs from GBM
4. OPTIONS — why GBM MC converges to BS, why Merton diverges, what it implies
5. LIMITS — what this model misses in 2-3 sentences

Under 200 words total. Cite every number given. No disclaimers."""

    model = "claude-sonnet-4-6"

    def generate():
        full = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=700,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    full.append(chunk)
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})



# ─────────────────────────────────────────────
# VOL TARGETING ROUTES
# ─────────────────────────────────────────────

@app.route("/vol-targeting")
def vol_targeting_page():
    return render_template("vol_targeting.html")


@app.route("/api/vol-target/run", methods=["POST"])
def api_vol_target_run():
    data      = request.get_json() or {}
    force_new = data.get("force_new", False)
    today     = datetime.now().strftime("%Y-%m-%d")
    if not force_new:
        cached = query_db("SELECT id, results_json, inserted_at FROM vol_target_runs WHERE run_date=? ORDER BY inserted_at DESC LIMIT 1", (today,))
        if cached:
            r = json.loads(cached[0]["results_json"])
            r["cached"] = True; r["run_id"] = cached[0]["id"]
            return jsonify(r)
    try:
        from fetch_vol_target import run_vol_targeting, setup_tables as vt_setup
        conn = get_conn(); cur = conn.cursor()
        for sql in [
            "CREATE TABLE IF NOT EXISTS vol_target_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT NOT NULL UNIQUE, results_json TEXT NOT NULL, inserted_at TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS vol_target_explanations (id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT NOT NULL UNIQUE, explanation TEXT NOT NULL, model TEXT NOT NULL, generated_at TEXT NOT NULL)"
        ]:
            try: cur.execute(sql)
            except: pass
        conn.commit()
        result = run_vol_targeting(conn)
        conn.close()
        result["cached"] = False
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/vol-target/latest")
def api_vol_target_latest():
    rows = query_db("SELECT id, run_date, results_json FROM vol_target_runs ORDER BY run_date DESC LIMIT 1")
    if not rows:
        return jsonify({"error": "No run yet"}), 404
    r = json.loads(rows[0]["results_json"])
    r["cached"] = True; r["run_id"] = rows[0]["id"]
    return jsonify(r)


@app.route("/api/vol-target/explain", methods=["POST"])
def api_vol_target_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data      = request.get_json()
    run_date  = data.get("run_date", datetime.now().strftime("%Y-%m-%d"))
    result    = data.get("result", {})
    force_new = data.get("force_new", False)
    if not result: return jsonify({"error": "result required"}), 400

    if not force_new:
        cached = query_db("SELECT explanation, model, generated_at FROM vol_target_explanations WHERE run_date=? LIMIT 1", (run_date,))
        if cached:
            def sc():
                text=cached[0]["explanation"]; chunk=""
                for w in text.split(" "):
                    chunk+=w+" "
                    if len(chunk)>30: yield f"data: {chunk.replace(chr(10),'||')}\n\n"; chunk=""
                if chunk: yield f"data: {chunk.replace(chr(10),'||')}\n\n"
                yield f"data: [CACHED]|{cached[0]['generated_at']}|{cached[0]['model']}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(sc()), mimetype="text/event-stream",
                headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

    p    = result.get("params", {})
    fast = result.get("fast", {})
    slow = result.get("slow", {})
    fp   = fast.get("portfolio", {}); fb = fast.get("buyhold", {})
    sp   = slow.get("portfolio", {}); sb = slow.get("buyhold", {})
    rc_f = fast.get("risk_contrib", {}); rc_s = slow.get("risk_contrib", {})
    cur_f= fast.get("current", {})

    # Current positions summary
    pos_lines = "\n".join(
        f"  {v['name']:<18} vol={v.get('current_vol','?'):.1f}%  size={v.get('size_pct','?'):.1f}%  risk_contrib={v.get('risk_contrib','?'):.1f}%"
        for v in cur_f.values() if isinstance(v, dict)
    )

    prompt = f"""You are a quantitative portfolio manager explaining a volatility targeting model.

STRATEGY: Vol Target = {p.get('vol_target',10):.0f}% annualised per asset. Position = Vol Target / Realised Vol. Capped at {p.get('max_leverage',1.5):.1f}x.
ASSETS: SPY (S&P 500), TLT (Long Bonds), GLD (Gold), EFA (International)
PERIOD: {p.get('years',5)} years

CURRENT POSITIONS (21-day window):
{pos_lines}

PERFORMANCE — 21-DAY WINDOW (FAST):
  Vol Target: CAGR={fp.get('ann_return',0):.1f}%  Sharpe={fp.get('sharpe',0):.3f}  MaxDD={fp.get('max_drawdown',0):.1f}%  Calmar={fp.get('calmar',0):.3f}
  Buy & Hold: CAGR={fb.get('ann_return',0):.1f}%  Sharpe={fb.get('sharpe',0):.3f}  MaxDD={fb.get('max_drawdown',0):.1f}%

PERFORMANCE — 63-DAY WINDOW (SLOW):
  Vol Target: CAGR={sp.get('ann_return',0):.1f}%  Sharpe={sp.get('sharpe',0):.3f}  MaxDD={sp.get('max_drawdown',0):.1f}%  Calmar={sp.get('calmar',0):.3f}
  Buy & Hold: CAGR={sb.get('ann_return',0):.1f}%  Sharpe={sb.get('sharpe',0):.3f}  MaxDD={sb.get('max_drawdown',0):.1f}%

RISK CONTRIBUTIONS (fast window): {', '.join(f'{k}={v:.1f}%' for k,v in rc_f.items())}

Write 5 bullet points (2-3 sentences each):
1. MECHANIC — explain position = vol_target / realised_vol in plain English. What happens in a crash vs a calm market?
2. CURRENT POSITIONS — interpret today's position sizes. Which assets are getting more/less exposure and why?
3. FAST vs SLOW WINDOW — how does 21-day vs 63-day change behaviour? Which has better risk-adjusted returns and why?
4. vs BUY & HOLD — is vol targeting improving Sharpe and reducing drawdown? What is the cost in returns?
5. REAL-WORLD USE — how do Bridgewater and CTAs use this? What does this model still miss (transaction costs, gap risk, crowding)?

Under 200 words. Use every number given. No disclaimers."""

    model = "claude-sonnet-4-6"
    def generate():
        full=[]
        try:
            client=anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model,max_tokens=500,messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    full.append(chunk); yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            complete="".join(full)
            conn=get_conn(); cur=conn.cursor()
            if USE_POSTGRES:
                cur.execute("INSERT INTO vol_target_explanations (run_date,explanation,model,generated_at) VALUES (%s,%s,%s,%s) ON CONFLICT (run_date) DO UPDATE SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at",(run_date,complete,model,datetime.now().isoformat()))
            else:
                cur.execute("INSERT OR REPLACE INTO vol_target_explanations (run_date,explanation,model,generated_at) VALUES (?,?,?,?)",(run_date,complete,model,datetime.now().isoformat()))
            conn.commit(); conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError: yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e: yield f"data: [ERROR] {str(e)}\n\n"
    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# TIME SERIES ROUTES
# ─────────────────────────────────────────────

@app.route("/time-series")
def time_series_page():
    return render_template("time_series.html")


@app.route("/api/ts/run", methods=["POST"])
def api_ts_run():
    data    = request.get_json() or {}
    pair_id = data.get("pair_id", "gld_slv")
    try:
        from fetch_timeseries import run_all, sanitise
        result = run_all(pair_id)
        return jsonify(sanitise(result))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ts/explain", methods=["POST"])
def api_ts_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500

    data    = request.get_json()
    section = data.get("section", "garch")
    result  = data.get("result", {})

    PROMPTS = {
        "garch": f"""You are a quant teaching GARCH to a finance student. Be concise and specific.
GARCH(1,1) fitted on SPY daily returns:
  omega={result.get('garch',{}).get('omega',0):.2e}
  alpha={result.get('garch',{}).get('alpha',0):.4f} (news impact)
  beta={result.get('garch',{}).get('beta',0):.4f} (vol persistence)
  persistence (alpha+beta)={result.get('garch',{}).get('persistence',0):.4f}
  long-run vol={result.get('garch',{}).get('long_run_vol',0):.1f}%
  current vol={result.get('garch',{}).get('current_vol',0):.1f}%
  21-day forecast={result.get('garch',{}).get('forecast_21d',0):.1f}%

Write 3 bullet points (2 sentences each):
1. What GARCH models and why persistence matters
2. What alpha and beta mean — interpret these specific numbers
3. What the current vol and forecast tell us right now
Under 120 words. Plain English. No disclaimers.""",

        "har_rv": f"""You are a quant teaching HAR-RV to a finance student.
HAR-RV fitted on SPY realised vol:
  beta_d={result.get('har_rv',{}).get('beta_d',0):.4f} (daily lag)
  beta_w={result.get('har_rv',{}).get('beta_w',0):.4f} (weekly avg)
  beta_m={result.get('har_rv',{}).get('beta_m',0):.4f} (monthly avg)
  R²={result.get('har_rv',{}).get('r_squared',0):.4f}
  current RV={result.get('har_rv',{}).get('current_rv',0):.1f}%
  21d forecast={result.get('har_rv',{}).get('forecast_21d',0):.1f}%

Write 3 bullet points (2 sentences each):
1. What HAR-RV models and why it uses three time horizons
2. What these specific beta coefficients mean — which horizon dominates?
3. How the forecast compares to current vol and what it signals
Under 120 words. Plain English. No disclaimers.""",

        "coint": f"""You are a quant teaching cointegration to a finance student.
Engle-Granger test on {result.get('pair',{}).get('label','the pair')}:
  hedge ratio beta={result.get('coint',{}).get('beta',0):.4f}
  ADF t-statistic={result.get('coint',{}).get('adf_t',0):.4f}
  half-life={result.get('coint',{}).get('half_life','?')} days
  result: {result.get('coint',{}).get('coint_result','?')}

Write 3 bullet points (2 sentences each):
1. What cointegration means in plain English — why it differs from correlation
2. How to read the ADF test result — is this pair cointegrated?
3. What the half-life means for trading — how long should we hold positions?
Under 120 words. Plain English. No disclaimers.""",

        "zscore": f"""You are a quant teaching statistical arbitrage to a finance student.
Z-score mean reversion strategy on {result.get('pair',{}).get('label','the pair')}:
  entry threshold: ±{result.get('zscore',{}).get('entry_z',2.0)} z-score
  exit threshold: ±{result.get('zscore',{}).get('exit_z',0.5)} z-score
  total return={result.get('zscore',{}).get('total_return',0):.1f}%
  Sharpe={result.get('zscore',{}).get('sharpe',0):.3f}
  number of trades={result.get('zscore',{}).get('n_trades',0)}

Write 3 bullet points (2 sentences each):
1. How the z-score strategy works — entry, exit, long vs short spread
2. What the Kalman filter adds vs a fixed hedge ratio
3. Interpret the performance — is this a good strategy? What are the risks?
Under 120 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["garch"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

# ─────────────────────────────────────────────
# BAYESIAN ML ROUTES
# ─────────────────────────────────────────────

@app.route("/bayesian-ml")
def bayesian_ml_page():
    return render_template("bayesian_ml.html")


@app.route("/api/bayes/run", methods=["POST"])
def api_bayes_run():
    data    = request.get_json() or {}
    ticker  = data.get("ticker", "SPY").upper()
    pair_id = data.get("pair_id", "spy_qqq")
    try:
        from fetch_bayesian import run_bayesian, sanitise
        result = run_bayesian(ticker, pair_id)
        return jsonify(sanitise(result))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/bayes/explain", methods=["POST"])
def api_bayes_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data    = request.get_json()
    section = data.get("section", "sharpe")
    result  = data.get("result", {})
    ss      = result.get("sharpe_summary", {})
    rs      = result.get("rolling_sharpe", {})
    reg     = result.get("regimes", {})
    pr      = result.get("pairs", {})
    ticker  = result.get("ticker", "SPY")
    pair    = result.get("pair", {})

    PROMPTS = {
        "sharpe": f"""You are a quant teaching Bayesian inference to a finance student.

Bayesian Sharpe estimation on {ticker}:
  Classical Sharpe (point estimate): {result.get('sharpe_classical', 0):.3f}
  Posterior mean Sharpe: {ss.get('mean', 0):.3f}
  80% credible interval: [{ss.get('ci_10', 0):.3f}, {ss.get('ci_90', 0):.3f}]
  95% credible interval: [{ss.get('ci_2_5', 0):.3f}, {ss.get('ci_97_5', 0):.3f}]
  P(Sharpe > 0): {ss.get('prob_positive', 0)*100:.1f}%
  MCMC acceptance rate: {result.get('acceptance_rate', 0):.2%}

Write 3 bullet points (2 sentences each):
1. Why Bayesian gives a distribution not a point — what does the credible interval tell us that a single number cannot?
2. Interpret these specific numbers — is {ticker} likely to have a positive Sharpe? How confident are we?
3. What P(Sharpe > 0) = {ss.get('prob_positive',0)*100:.1f}% means for a practitioner allocating capital
Under 130 words. Plain English. No disclaimers.""",

        "rolling": f"""You are a quant teaching regime detection to a finance student.

Rolling Bayesian Sharpe on {ticker} (252-day window, monthly step):
  Bull regime (Sharpe > 0.5): {reg.get('bull_pct', 0):.1f}% of periods
  Neutral regime: {reg.get('neutral_pct', 0):.1f}% of periods
  Bear regime (Sharpe < -0.2): {reg.get('bear_pct', 0):.1f}% of periods

Write 3 bullet points (2 sentences each):
1. What rolling Bayesian Sharpe shows that a single number misses — why does the regime matter?
2. Interpret the regime breakdown — what does {reg.get('bull_pct',0):.1f}% bull time tell us about {ticker}?
3. How to use this in practice — would you size positions differently based on the current regime?
Under 130 words. Plain English. No disclaimers.""",

        "pairs": f"""You are a quant teaching Bayesian pairs trading to a finance student.

Bayesian vs Fixed pairs strategy on {pair.get('label', 'the pair')}:
  Fixed z-score return: {pr.get('ret_fixed', 0):.1f}%,  Sharpe: {pr.get('sharpe_fixed', 0):.3f}
  Bayesian-scaled return: {pr.get('ret_bayes', 0):.1f}%, Sharpe: {pr.get('sharpe_bayes', 0):.3f}

Write 3 bullet points (2 sentences each):
1. How Bayesian position sizing differs from fixed — what does P(revert) add to the trade decision?
2. Compare the results — does Bayesian sizing improve risk-adjusted returns? Why or why not?
3. Key limitation: what does this model still miss (transaction costs, prior sensitivity, regime breaks)?
Under 130 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["sharpe"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# RANDOM FOREST ROUTES
# ─────────────────────────────────────────────

@app.route("/random-forest")
def random_forest_page():
    return render_template("random_forest.html")


@app.route("/api/rf/run", methods=["POST"])
def api_rf_run():
    try:
        from fetch_random_forest import run_rf_strategy
        result = run_rf_strategy("japan")
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/rf/explain", methods=["POST"])
def api_rf_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data    = request.get_json()
    section = data.get("section", "forest")
    result  = data.get("result", {})
    sm      = result.get("strategy_metrics", {})
    bm      = result.get("benchmark_metrics", {})
    fi      = result.get("feature_importance", [])
    label   = result.get("universe_label", "the market")

    top_feats = ", ".join(f["label"] for f in fi[:3]) if fi else "unknown"
    bot_feats = ", ".join(f["label"] for f in fi[-2:]) if fi else "unknown"

    PROMPTS = {
        "forest": f"""You are a quant teaching Jansen Chapter 11 (ML for Algorithmic Trading) to a finance student.

Jansen's Random Forest long/short strategy on {label}:
  Trees: {result.get('n_trees',20)}, Max depth: {result.get('max_depth',3)}
  Universe: {len(result.get('available_tickers',[]))} Japan ADRs/ETFs
  Long: {result.get('long_n','top 20%')} / Short: {result.get('short_n','bottom 20%')}
  Training window: {result.get('train_window',24)} months (walk-forward)

Strategy vs EWJ Benchmark:
  CAGR: {sm.get('cagr',0):.1f}% vs {bm.get('cagr',0):.1f}%
  Sharpe: {sm.get('sharpe',0):.3f} vs {bm.get('sharpe',0):.3f}
  Max DD: {sm.get('max_drawdown',0):.1f}% vs {bm.get('max_drawdown',0):.1f}%
  Hit rate: {sm.get('hit_rate',0):.1f}%

Top features: {top_feats}

Write 3 bullet points (2 sentences each):
1. Why Jansen chose random forests for cross-sectional equity prediction — non-linearity, interaction effects, robustness to noise
2. Is this strategy adding alpha over EWJ? Interpret the Sharpe and hit rate specifically.
3. Feature importance: why might {fi[0]['label'] if fi else 'momentum'} rank highest — what does Jansen's book say about which features matter for Japanese stocks?
Under 130 words. Plain English. No disclaimers.""",

        "features": f"""You are a quant teaching Jansen Chapter 11 feature engineering to a finance student.

Jansen's 5 features, ranked by permutation importance on {label}:
{chr(10).join(f"  {i+1}. {f['label']}: {f['importance']:.6f}" for i,f in enumerate(fi))}

Write 3 bullet points (2 sentences each):
1. Jansen's rationale for using 3 momentum horizons (1m, 3m, 12m) — what different trader behaviour does each capture?
2. Interpret the actual ranking — does momentum dominate as Jansen predicts, or does volatility/liquidity surprise?
3. Why cross-sectional normalisation of features matters — what goes wrong if you skip it?
Under 130 words. Plain English. No disclaimers.""",

        "strategy": f"""You are a quant teaching Jansen Chapter 11 portfolio construction to a finance student.

Jansen's long/short construction on {label}:
  Long top 20%, short bottom 20%, monthly rebalance, walk-forward {result.get('train_window',24)}m window
  Total return: {sm.get('total_return',0):.1f}% | Sharpe: {sm.get('sharpe',0):.3f} | Hit rate: {sm.get('hit_rate',0):.1f}%
  Benchmark CAGR: {bm.get('cagr',0):.1f}%

Write 3 bullet points (2 sentences each):
1. Jansen on walk-forward validation — why is it the correct methodology and what does data leakage look like in practice?
2. Why Jansen uses long/short (not long-only) — what does market neutrality give you and what does it cost?
3. What Jansen explicitly warns about: transaction costs, short borrow, market impact — how would these affect these backtest results in live trading?
Under 130 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["forest"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# GANS ROUTES
# ─────────────────────────────────────────────

@app.route("/gans")
def gans_page():
    return render_template("gans.html")


@app.route("/api/gans/run", methods=["POST"])
def api_gans_run():
    try:
        from fetch_gans import run_gans
        result = run_gans()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/gans/explain", methods=["POST"])
def api_gans_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data    = request.get_json()
    section = data.get("section", "overview")
    result  = data.get("result", {})
    rs  = result.get("real_stats", {})
    fs  = result.get("fingen_stats", {})
    ws  = result.get("wgan_stats", {})
    rc  = result.get("regime_counts", {})

    PROMPTS = {
        "overview": f"""You are a quant teaching GANs to a finance student.

Four GANs trained on SPY daily returns ({result.get('n_real',1000)} observations, {result.get('n_epochs',300)} epochs):
  FinGAN — standard adversarial training
  WGAN   — Wasserstein loss with weight clipping
  CGAN   — conditioned on regime (bull/bear/crash)
  TimeGAN — sequential multi-asset generator

Real SPY stats:  mean={rs.get('mean',0):.4f}%  std={rs.get('std',0):.3f}%  skew={rs.get('skewness',0):.3f}  kurt={rs.get('kurtosis',0):.3f}  VaR95={rs.get('var_95',0):.3f}%
FinGAN stats:    std={fs.get('std',0):.3f}%  skew={fs.get('skewness',0):.3f}  kurt={fs.get('kurtosis',0):.3f}  VaR95={fs.get('var_95',0):.3f}%
WGAN stats:      std={ws.get('std',0):.3f}%  skew={ws.get('skewness',0):.3f}  kurt={ws.get('kurtosis',0):.3f}  VaR95={ws.get('var_95',0):.3f}%

Write 3 bullet points (2 sentences each):
1. What a GAN is doing — generator vs discriminator — and why adversarial training makes it work
2. Compare the synthetic distributions to real — which model better captures skewness and fat tails?
3. What these synthetic returns are useful for — data augmentation, stress testing, privacy preservation
Under 130 words. Plain English. No disclaimers.""",

        "wgan": f"""You are a quant explaining why WGAN improves on vanilla GAN.

WGAN trained on SPY returns:
  Real VaR 95%:  {rs.get('var_95',0):.3f}%
  WGAN VaR 95%:  {ws.get('var_95',0):.3f}%
  Real kurtosis: {rs.get('kurtosis',0):.3f}
  WGAN kurtosis: {ws.get('kurtosis',0):.3f}

Write 3 bullet points (2 sentences each):
1. The mode collapse problem in vanilla GAN and why it's catastrophic for financial data
2. What the Wasserstein distance measures and why it gives more stable gradients than cross-entropy
3. Weight clipping — what it does and what WGAN-GP (gradient penalty) fixes next
Under 130 words. Plain English. No disclaimers.""",

        "cgan": f"""You are a quant teaching conditional GANs for scenario generation.

Regime distribution in SPY data:
  Bull (VIX<20, trend positive): {rc.get('bull',0)} days ({rc.get('bull',0)/(result.get('n_real',1) or 1)*100:.1f}%)
  Bear (VIX>25, trend negative): {rc.get('bear',0)} days ({rc.get('bear',0)/(result.get('n_real',1) or 1)*100:.1f}%)
  Crash (VIX>35 or -7% in 5 days): {rc.get('crash',0)} days ({rc.get('crash',0)/(result.get('n_real',1) or 1)*100:.1f}%)

Write 3 bullet points (2 sentences each):
1. Why conditioning matters — what does generating "crash scenarios on demand" enable that unconditional GAN cannot?
2. How the one-hot regime encoding works — how does the model learn regime-specific patterns?
3. Practical application — how would a risk manager use synthetic crash scenarios for stress testing?
Under 130 words. Plain English. No disclaimers.""",

        "timegan": f"""You are a quant explaining TimeGAN for multi-asset time series.

TimeGAN trained on SPY+TLT+GLD sequences (window={result.get('seq_len',20)} days):

Write 3 bullet points (2 sentences each):
1. Why temporal structure matters — what does autocorrelation in returns tell us and why preserving it is hard?
2. What TimeGAN adds over single-step GANs — how does generating full sequences capture vol clustering?
3. Multi-asset generation challenge — why generating correlated returns across SPY, TLT and GLD simultaneously is the hard part
Under 130 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["overview"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# BOOSTING ROUTES
# ─────────────────────────────────────────────

@app.route("/boosting")
def boosting_page():
    return render_template("boosting.html")


@app.route("/api/boosting/run", methods=["POST"])
def api_boosting_run():
    try:
        from fetch_boosting import run_boosting
        result = run_boosting()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/boosting/explain", methods=["POST"])
def api_boosting_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data    = request.get_json()
    section = data.get("section", "overview")
    result  = data.get("result", {})
    models  = result.get("models", {})
    shap_r  = result.get("shap", [])
    hp      = result.get("hp_grid", {})

    def ms(key):
        return models.get(key, {}).get("metrics", {})

    top_shap = shap_r[0]["label"] if shap_r else "momentum"

    PROMPTS = {
        "overview": f"""You are a quant teaching gradient boosting to a finance student.

Three boosting models trained on US sector ETFs (7 features including VIX and yield slope):

XGBoost:  CAGR={ms("xgboost").get("cagr",0):.1f}%  Sharpe={ms("xgboost").get("sharpe",0):.3f}  MaxDD={ms("xgboost").get("max_drawdown",0):.1f}%
LightGBM: CAGR={ms("lightgbm").get("cagr",0):.1f}%  Sharpe={ms("lightgbm").get("sharpe",0):.3f}  MaxDD={ms("lightgbm").get("max_drawdown",0):.1f}%
AdaBoost: CAGR={ms("adaboost").get("cagr",0):.1f}%  Sharpe={ms("adaboost").get("sharpe",0):.3f}  MaxDD={ms("adaboost").get("max_drawdown",0):.1f}%

Write 3 bullet points (2 sentences each):
1. What gradient boosting is — how it differs from bagging (random forest): sequential correction of residuals vs parallel ensemble
2. Why XGBoost dominated Kaggle competitions — regularisation, column subsampling, and handling of sparse data
3. Compare the three results — which model performs best risk-adjusted and why might that be?
Under 130 words. Plain English. No disclaimers.""",

        "shap": f"""You are a quant explaining SHAP values to a finance student.

XGBoost SHAP feature importance on US sector ETFs:
{chr(10).join(f"  {i+1}. {f['label']}: {f['shap']:.6f}" for i,f in enumerate(shap_r)) if shap_r else "  Not available"}

Top feature: {top_shap}

Write 3 bullet points (2 sentences each):
1. What SHAP values are — unified framework for model explainability, game-theoretic Shapley values
2. Interpret the top 2-3 features — why does {top_shap} dominate, and what role do the macro features (VIX, yield slope) play?
3. How SHAP differs from permutation importance — and when each is more reliable
Under 130 words. Plain English. No disclaimers.""",

        "hparam": f"""You are a quant teaching hyperparameter tuning to a finance student.

XGBoost grid search: learning_rate × n_estimators on US sector ETF long/short strategy.
Grid: lr=[0.01, 0.05, 0.1, 0.2] × n_trees=[50, 100, 200, 300]

Write 3 bullet points (2 sentences each):
1. The learning rate / n_estimators tradeoff — why small learning rate needs more trees and vice versa
2. The bias-variance tradeoff in boosting — how more trees reduces bias but can overfit, how regularisation helps
3. How to properly tune boosting hyperparameters in a financial time series context — why standard cross-validation is wrong and what to do instead
Under 130 words. Plain English. No disclaimers.""",

        "macro": f"""You are a quant explaining macro feature engineering to a finance student.

Two macro features added to the 5 momentum/vol features:
  VIX level    — CBOE Volatility Index (fear gauge)
  Yield slope  — 10-year minus 2-year Treasury yield (recession indicator)

Write 3 bullet points (2 sentences each):
1. Why VIX level matters for cross-sectional equity prediction — defensive vs cyclical sector rotation when vol spikes
2. What the yield curve slope predicts — economic cycle, sector rotation (financials vs utilities in flat vs steep curves)
3. Why macro features can add signal that price features miss — and the risk of data mining / spurious correlations
Under 130 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["overview"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# AUTOENCODER ROUTES
# ─────────────────────────────────────────────

@app.route("/autoencoders")
def autoencoders_page():
    return render_template("autoencoders.html")


@app.route("/api/ae/run", methods=["POST"])
def api_ae_run():
    try:
        from fetch_autoencoder import run_autoencoders
        result = run_autoencoders()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ae/explain", methods=["POST"])
def api_ae_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data    = request.get_json()
    section = data.get("section", "overview")
    result  = data.get("result", {})
    m       = result.get("metrics", {})
    fs      = result.get("factor_stats", {})
    n_f     = result.get("n_factors", 3)
    n_a     = result.get("n_assets", 10)
    n_m     = result.get("n_months", 60)

    PROMPTS = {
        "overview": f"""You are a quant teaching autoencoders for asset pricing to a finance student.

Three autoencoder models trained on {n_a} assets × {n_m} monthly returns:

Linear AE (PCA):      Reconstruction R²={m.get("linear",{}).get("recon_r2",0):.4f}  Asset pricing R²={m.get("linear",{}).get("avg_asset_r2",0):.4f}
Nonlinear AE:         Reconstruction R²={m.get("nonlinear",{}).get("recon_r2",0):.4f}  Asset pricing R²={m.get("nonlinear",{}).get("avg_asset_r2",0):.4f}
Conditional AE:       Reconstruction R²={m.get("conditional",{}).get("recon_r2",0):.4f}  Asset pricing R²={m.get("conditional",{}).get("avg_asset_r2",0):.4f}

Write 3 bullet points (2 sentences each):
1. What an autoencoder does — encoder/decoder/bottleneck, and why the bottleneck discovers factors
2. Why linear AE = PCA — and what the nonlinear version can find that PCA misses
3. Interpret the reconstruction R² results — which model compresses returns most faithfully?
Under 130 words. Plain English. No disclaimers.""",

        "conditional": f"""You are a quant explaining conditional autoencoders for asset pricing.

Conditional AE: characteristics-conditioned factor loadings.
Asset pricing R²: Linear={m.get("linear",{}).get("avg_asset_r2",0):.4f}  Nonlinear={m.get("nonlinear",{}).get("avg_asset_r2",0):.4f}  Conditional={m.get("conditional",{}).get("avg_asset_r2",0):.4f}

Write 3 bullet points (2 sentences each):
1. Why static betas (Fama-French) are insufficient — and what time-varying loadings conditioned on characteristics add
2. The key insight from Kelly et al. (2019) — "characteristics are covariances" — what this means in plain English
3. Does conditioning on characteristics improve asset pricing R²? Interpret the gap between conditional and nonlinear.
Under 130 words. Plain English. No disclaimers.""",

        "factors": f"""You are a quant explaining latent risk factors discovered by autoencoders.

{n_f} latent factors extracted. Factor autocorrelations (persistence):
  Linear:      {fs.get("linear",{}).get("autocorr",[0,0,0])}
  Conditional: {fs.get("conditional",{}).get("autocorr",[0,0,0])}

Write 3 bullet points (2 sentences each):
1. What the latent factors represent — are they interpretable as market/value/momentum or purely statistical?
2. Factor persistence (autocorrelation) — what does high autocorrelation in a risk factor imply for portfolio construction?
3. How these data-driven factors compare to Fama-French — advantages and the risk of overfitting to in-sample data
Under 130 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["overview"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


# ─────────────────────────────────────────────
# UNSUPERVISED LEARNING ROUTES
# ─────────────────────────────────────────────

@app.route("/unsupervised")
def unsupervised_page():
    return render_template("unsupervised.html")


@app.route("/api/unsup/run", methods=["POST"])
def api_unsup_run():
    try:
        from fetch_unsupervised import run_unsupervised
        result = run_unsupervised()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/unsup/explain", methods=["POST"])
def api_unsup_explain():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    data    = request.get_json()
    section = data.get("section", "pca")
    result  = data.get("result", {})
    pca_r   = result.get("pca", {})
    km_r    = result.get("kmeans", {})
    db_r    = result.get("dbscan", {})
    m       = result.get("metrics", {})
    n_a     = result.get("n_assets", 10)
    n_m     = result.get("n_months", 60)

    def ms(key): return m.get(key, {})

    PROMPTS = {
        "pca": f"""You are a quant teaching PCA for risk factor discovery to a finance student.

PCA on {n_a} assets × {n_m} monthly returns:
  Variance explained: {pca_r.get("var_explained",[[]])[:5]}
  Factors needed for 80% variance: {pca_r.get("n_factors_80pct","?")}

Write 3 bullet points (2 sentences each):
1. What PCA does to a returns covariance matrix — eigenvectors as risk factors, eigenvalues as factor importance
2. Why the first PC is typically a "market factor" — what does it mean that most assets load positively on PC1?
3. Interpret the number of factors needed for 80% variance — is this cross-asset universe well-diversified or dominated by a single factor?
Under 130 words. Plain English. No disclaimers.""",

        "clustering": f"""You are a quant teaching hierarchical clustering and K-Means to a finance student.

K-Means found {km_r.get("best_k","?")} clusters. DBSCAN found {db_r.get("n_clusters","?")} clusters with {db_r.get("n_noise","?")} outliers.

Write 3 bullet points (2 sentences each):
1. Why cluster assets before building a portfolio — what does Mantegna's correlation distance capture?
2. The difference between K-Means (must assign every asset) and DBSCAN (can label assets as outliers) — when is each appropriate?
3. How clustering informs diversification — assets in the same cluster are substitutes, assets in different clusters add genuine diversification
Under 130 words. Plain English. No disclaimers.""",

        "portfolios": f"""You are a quant explaining portfolio construction methods.

Backtest results ({n_m} months):
  HRP:    Sharpe={ms("hrp").get("sharpe",0):.3f}  CAGR={ms("hrp").get("cagr",0):.1f}%  MaxDD={ms("hrp").get("max_drawdown",0):.1f}%
  MVO:    Sharpe={ms("mvo").get("sharpe",0):.3f}  CAGR={ms("mvo").get("cagr",0):.1f}%  MaxDD={ms("mvo").get("max_drawdown",0):.1f}%
  MinVar: Sharpe={ms("minvar").get("sharpe",0):.3f}  CAGR={ms("minvar").get("cagr",0):.1f}%  MaxDD={ms("minvar").get("max_drawdown",0):.1f}%
  EW:     Sharpe={ms("ew").get("sharpe",0):.3f}  CAGR={ms("ew").get("cagr",0):.1f}%  MaxDD={ms("ew").get("max_drawdown",0):.1f}%

Write 3 bullet points (2 sentences each):
1. Why HRP outperforms MVO in many backtests — matrix inversion instability, estimation error, concentration risk
2. The equal weight puzzle — why does the naive baseline often outperform sophisticated optimisation?
3. Minimum variance vs HRP — both reduce concentration but in different ways; which is more robust out-of-sample?
Under 130 words. Plain English. No disclaimers.""",
    }

    prompt = PROMPTS.get(section, PROMPTS["pca"])
    model  = "claude-sonnet-4-6"

    def generate():
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
                    messages=[{"role":"user","content":prompt}]) as s:
                for chunk in s.text_stream:
                    yield f"data: {chunk.replace(chr(10),'||')}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

if __name__ == "__main__":
    debug = not USE_POSTGRES
    print(f"\n=== CostelloeLabs Quant Lab ({'Production' if USE_POSTGRES else 'Local'}) ===")
    print(f"  http://localhost:5000               -> Landing page")
    print(f"  http://localhost:5000/dashboard     -> Real Time Reactions")
    print(f"  http://localhost:5000/yield-curve   -> Yield Curve Simulator")
    print(f"  http://localhost:5000/vol-surface   -> Option Surface Cleaner")
    print(f"  http://localhost:5000/factor-analyzer -> Factor Analyzer")
    print(f"  http://localhost:5000/correlations  -> Correlation Detector")
    print(f"  http://localhost:5000/momentum      -> Momentum Backtest")
    print(f"  http://localhost:5000/momentum-v2   -> Enhanced Momentum")
    print(f"  http://localhost:5000/monte-carlo   -> Monte Carlo Simulator")
    print(f"  http://localhost:5000/vol-targeting -> Volatility Targeting")
    print(f"  http://localhost:5000/time-series   -> Time Series Models")
    print(f"  http://localhost:5000/bayesian-ml   -> Bayesian ML")
    print(f"  http://localhost:5000/random-forest -> Random Forest")
    print(f"  http://localhost:5000/boosting      -> Boosting Strategies")
    print(f"  http://localhost:5000/unsupervised  -> Risk Factors & Asset Allocation")
    print(f"  http://localhost:5000/autoencoders  -> Autoencoders")
    print(f"  http://localhost:5000/gans          -> GANs")
    print(f"  Ctrl+C to stop\n")
    app.run(debug=debug, host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
            threaded=True)
