"""
app.py — CostelloeLabs Real Time Reactions
Full production build: access requests + email + dashboard
"""

import os
import sqlite3
import smtplib
import anthropic
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, Response, stream_with_context
from flask_cors import CORS

load_dotenv()

app = Flask(__name__)

# ── CORS — allows your Lovable site to call this API ──────────────────────
# Replace with your actual Lovable/Netlify URL once deployed
CORS(app, origins=[
    "https://costelloelabs.com",
    "https://www.costelloelabs.com",
    "http://localhost:5173",   # Lovable local dev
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
# SCHEMA
# ─────────────────────────────────────────────
def setup_db():
    conn = get_conn()
    cur  = conn.cursor()
    auto = "SERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    text = "TEXT"

    tables = [
        f"""CREATE TABLE IF NOT EXISTS series_catalogue (
            series_id   {text} PRIMARY KEY, name {text} NOT NULL,
            frequency   {text} NOT NULL, unit {text} NOT NULL, last_synced {text})""",
        f"""CREATE TABLE IF NOT EXISTS interest_rates (
            id {auto}, series_id {text} NOT NULL, series_name {text} NOT NULL,
            date {text} NOT NULL, value REAL NOT NULL, inserted_at {text} NOT NULL,
            UNIQUE(series_id, date))""",
        f"""CREATE TABLE IF NOT EXISTS macro_events (
            id {auto}, event_type {text} NOT NULL, event_name {text} NOT NULL,
            release_date {text} NOT NULL, release_time {text} NOT NULL,
            actual REAL, forecast REAL, surprise REAL, unit {text},
            UNIQUE(event_type, release_date))""",
        f"""CREATE TABLE IF NOT EXISTS market_reactions (
            id {auto}, event_id INTEGER NOT NULL, ticker {text} NOT NULL,
            label {text} NOT NULL, asset_type {text} NOT NULL, date {text} NOT NULL,
            open REAL, close REAL, high REAL, low REAL, pct_change REAL,
            UNIQUE(event_id, ticker))""",
        f"""CREATE TABLE IF NOT EXISTS ai_explanations (
            id {auto}, event_id INTEGER NOT NULL UNIQUE,
            explanation {text} NOT NULL, model {text} NOT NULL, generated_at {text} NOT NULL)""",
        # NEW: access requests table
        f"""CREATE TABLE IF NOT EXISTS access_requests (
            id {auto}, name {text} NOT NULL, email {text} NOT NULL,
            company {text}, role {text}, reason {text},
            status {text} NOT NULL DEFAULT 'pending',
            requested_at {text} NOT NULL, approved_at {text})""",
    ]

    for sql in tables:
        cur.execute(sql)
    conn.commit()
    conn.close()

setup_db()


# ─────────────────────────────────────────────
# EMAIL HELPER
# ─────────────────────────────────────────────
def send_email(to_addr, subject, html_body):
    """
    Sends an email via Gmail SMTP.
    Requires two env vars:
      GMAIL_USER     = costelloeconor@gmail.com
      GMAIL_APP_PASS = your Gmail app password (not your normal password)

    To create a Gmail app password:
      myaccount.google.com → Security → 2-Step Verification → App passwords
    """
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
# ACCESS REQUEST ROUTES
# ─────────────────────────────────────────────

@app.route("/api/request-access", methods=["POST"])
def api_request_access():
    """
    Receives a request from the Lovable site form.
    1. Saves to access_requests table
    2. Emails you at costelloeconor@gmail.com
    3. Returns success so the form shows confirmation

    Called from RequestAccessPage.tsx on the Lovable site.
    """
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

    # Save to DB
    execute_db("""
        INSERT INTO access_requests
            (name, email, company, role, reason, status, requested_at)
        VALUES (?, ?, ?, ?, ?, 'pending', ?)
    """, (name, email, company, role, reason, datetime.now().isoformat()))

    # Email YOU
    your_email = "costelloeconor@gmail.com"
    send_email(
        to_addr=your_email,
        subject=f"[RTR] New access request from {name} — {company or 'No company'}",
        html_body=f"""
        <div style="font-family:Arial,sans-serif;max-width:600px;margin:0 auto;padding:32px;">
          <div style="border-bottom:2px solid #b8960c;padding-bottom:16px;margin-bottom:24px;">
            <h2 style="color:#1a4a3a;margin:0;font-size:22px;">New Access Request</h2>
            <p style="color:#999;font-size:12px;margin:4px 0 0;font-family:monospace;">Real Time Reactions — CostelloeLabs</p>
          </div>
          <table style="width:100%;border-collapse:collapse;">
            <tr><td style="padding:8px 0;font-size:11px;color:#999;font-family:monospace;text-transform:uppercase;letter-spacing:.1em;">Name</td><td style="padding:8px 0;font-size:15px;font-weight:700;color:#111;">{name}</td></tr>
            <tr><td style="padding:8px 0;font-size:11px;color:#999;font-family:monospace;text-transform:uppercase;letter-spacing:.1em;">Email</td><td style="padding:8px 0;font-size:15px;color:#111;"><a href="mailto:{email}" style="color:#1a4a3a;">{email}</a></td></tr>
            <tr><td style="padding:8px 0;font-size:11px;color:#999;font-family:monospace;text-transform:uppercase;letter-spacing:.1em;">Company</td><td style="padding:8px 0;font-size:15px;color:#111;">{company or '—'}</td></tr>
            <tr><td style="padding:8px 0;font-size:11px;color:#999;font-family:monospace;text-transform:uppercase;letter-spacing:.1em;">Role</td><td style="padding:8px 0;font-size:15px;color:#111;">{role or '—'}</td></tr>
            <tr><td style="padding:8px 0;font-size:11px;color:#999;font-family:monospace;text-transform:uppercase;letter-spacing:.1em;vertical-align:top;">Reason</td><td style="padding:8px 0;font-size:15px;color:#111;">{reason or '—'}</td></tr>
          </table>
          <div style="margin-top:28px;padding-top:20px;border-top:1px solid #e0e0e0;">
            <p style="color:#555;font-size:13px;margin:0;">To approve, reply directly to this email or share the dashboard link:</p>
            <p style="margin:8px 0 0;"><a href="https://app.costelloelabs.com/dashboard" style="background:#1a4a3a;color:#fff;padding:10px 20px;border-radius:4px;text-decoration:none;font-size:13px;font-weight:600;">View Dashboard →</a></p>
          </div>
        </div>
        """
    )

    return jsonify({"success": True, "message": "Request received"})


@app.route("/api/access-requests")
def api_access_requests():
    """
    Returns all access requests — for your own reference.
    GET /api/access-requests
    Only call this yourself — add a secret key check before deploying if needed.
    """
    rows = query_db("""
        SELECT id, name, email, company, role, reason, status, requested_at
        FROM access_requests
        ORDER BY requested_at DESC
    """)
    return jsonify(rows)


# ─────────────────────────────────────────────
# EXISTING ROUTES (unchanged)
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Public landing page — access request form."""
    return render_template("landing.html")

@app.route("/dashboard")
def dashboard():
    """The full RTR dashboard — share this link with approved recruiters."""
    return render_template("dashboard.html")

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
            FROM macro_events WHERE event_type = ? ORDER BY release_date DESC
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
        SELECT ticker, label, asset_type, date, open, close, high, low, pct_change
        FROM market_reactions WHERE event_id = ? ORDER BY ticker
    """, (event_id,))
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

def build_prompt(event, assets):
    evt           = event
    surprise_val  = evt.get("surprise", 0) or 0
    surprise_dir  = "beat" if surprise_val > 0 else "missed" if surprise_val < 0 else "met"
    surprise_sign = "+" if surprise_val > 0 else ""
    asset_lines   = [
        f"  {a['label']:<20} {'▲' if a['pct_change'] >= 0 else '▼'} {a['pct_change']:+.2f}%  (open {a['open']:.2f} → close {a['close']:.2f})"
        for a in assets
    ]
    return f"""You are a concise macro markets analyst. Explain the market reaction below in plain English.

EVENT: {evt['event_type']} — {evt['event_name']} on {evt['release_date']}
Actual: {evt['actual']} {evt['unit']} | Forecast: {evt['forecast']} {evt['unit']} | Surprise: {surprise_sign}{surprise_val} ({surprise_dir})

MARKET MOVES:
{chr(10).join(asset_lines)}

Write 3-4 short paragraphs: what the print meant, why each asset moved, one-sentence narrative.
Under 200 words. No disclaimers. Bloomberg analyst style."""

@app.route("/api/explain")
def api_explain():
    event_id = request.args.get("event_id")
    if not event_id:
        return jsonify({"error": "event_id required"}), 400
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set"}), 500
    event = query_db("""
        SELECT id, event_type, event_name, release_date, release_time, actual, forecast, surprise, unit
        FROM macro_events WHERE id = ?
    """, (event_id,))
    if not event:
        return jsonify({"error": f"Event {event_id} not found"}), 404
    assets = query_db("SELECT ticker, label, asset_type, date, open, close, high, low, pct_change FROM market_reactions WHERE event_id = ? ORDER BY ticker", (event_id,))
    if not assets:
        return jsonify({"error": "No market reaction data for this event."}), 404
    prompt = build_prompt(event[0], assets)
    model  = "claude-sonnet-4-6"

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
            if USE_POSTGRES:
                save_sql = "INSERT INTO ai_explanations (event_id, explanation, model, generated_at) VALUES (%s,%s,%s,%s) ON CONFLICT (event_id) DO UPDATE SET explanation=EXCLUDED.explanation,model=EXCLUDED.model,generated_at=EXCLUDED.generated_at"
            else:
                save_sql = "INSERT OR REPLACE INTO ai_explanations (event_id, explanation, model, generated_at) VALUES (?,?,?,?)"
            conn = get_conn()
            conn.cursor().execute(save_sql, (event_id, complete, model, datetime.now().isoformat()))
            conn.commit()
            conn.close()
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield "data: [ERROR] Invalid API key.\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/health")
def health():
    return jsonify({"status": "ok", "db": "postgres" if USE_POSTGRES else "sqlite"})

if __name__ == "__main__":
    debug = not USE_POSTGRES
    print(f"\n=== CostelloeLabs RTR ({'Production' if USE_POSTGRES else 'Local'}) ===")
    app.run(debug=debug, host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
