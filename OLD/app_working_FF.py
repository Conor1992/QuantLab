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

@app.route("/factor-analyzer")
def factor_analyzer_page():
    return render_template("factor_analyzer.html")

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

Write 3-4 short paragraphs: what the print meant, why each asset moved, one-sentence narrative.
Under 200 words. No disclaimers. Bloomberg analyst style."""

    model = "claude-sonnet-4-6"

    def generate():
        full_text = []
        try:
            client = anthropic.Anthropic(api_key=api_key)
            with client.messages.stream(model=model, max_tokens=400,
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

Write 4 focused paragraphs:
1. What the historical date represented — rate cycle, macro regime, key event
2. The key moves across tenors — which moved most, what drove the shift
3. How spread dynamics changed — steeper/flatter/inverted and what it signals
4. What the duration/DV01 changes mean for a bond portfolio

Specific with bps moves, under 250 words. Morgan Stanley rates desk style. No disclaimers."""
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

Write 3-4 focused paragraphs:
1. Current curve shape — inverted, flat, normal, steep? Historical signal?
2. What spreads say about growth and recession expectations
3. If deformation applied — what market scenario does it represent?
4. One sentence: implications for equities, credit and FX

Specific, use the numbers, under 220 words. Morgan Stanley rates strategist style. No disclaimers."""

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

Write 4 paragraphs:
1. Overall IV level — elevated or subdued vs typical energy vol?
2. Vol term structure — contango or backwardation? What near-term event risk?
3. Skew profile — puts or calls more expensive? What does positioning look like?
4. Options strategy implications — richness/cheapness, any interesting spreads?

Specific with numbers, under 250 words. Energy options desk style. No disclaimers."""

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

Write 4 paragraphs:
1. What the dominant factor exposures reveal about this stock's character
2. The alpha — genuine stock-specific return or noise?
3. R² — systematic vs idiosyncratic risk, diversification implications
4. One-sentence: "In factor terms, {ticker} behaves like a ___"

Specific with numbers, under 220 words. Quant research note style. No disclaimers."""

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
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    debug = not USE_POSTGRES
    print(f"\n=== CostelloeLabs Quant Lab ({'Production' if USE_POSTGRES else 'Local'}) ===")
    print(f"  http://localhost:5000             → Landing page")
    print(f"  http://localhost:5000/dashboard   → Real Time Reactions")
    print(f"  http://localhost:5000/yield-curve → Yield Curve Simulator")
    print(f"  http://localhost:5000/vol-surface  → Option Surface Cleaner")
    print(f"  http://localhost:5000/factor-analyzer → Factor Analyzer")
    print(f"  Ctrl+C to stop\n")
    app.run(debug=debug, host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
