"""
fetch_new_events.py
-------------------
CostelloeLabs — Real Time Reactions

Uses Claude AI to identify recent macro releases (CPI, NFP, FOMC)
and adds any new ones to macro.db automatically.

No more hardcoding dates! Run this monthly to keep your events current.

How to run:
    python fetch_new_events.py

Requirements:
    pip install anthropic python-dotenv
"""

import os
import json
import sqlite3
from datetime import datetime
from dotenv import load_dotenv
import anthropic

load_dotenv()
DB_FILE = "macro.db"


def get_existing_events(conn):
    """Returns set of (event_type, release_date) already in the DB."""
    cursor = conn.cursor()
    cursor.execute("SELECT event_type, release_date FROM macro_events")
    return {(row[0], row[1]) for row in cursor.fetchall()}


def ask_claude_for_events(client, existing_events):
    """
    Asks Claude to return recent macro events as structured JSON.

    We tell Claude:
      - What events we already have (so it doesn't duplicate)
      - What format to return (strict JSON so we can parse it)
      - What data fields we need

    Claude knows the actual/forecast numbers from its training data
    for events up to its knowledge cutoff. For very recent events
    it will estimate or flag uncertainty.
    """
    today = datetime.now().strftime("%Y-%m-%d")

    # Format existing events for the prompt so Claude skips them
    existing_str = "\n".join(
        f"  {etype} on {date}"
        for etype, date in sorted(existing_events, reverse=True)[:20]
    )

    prompt = f"""Today is {today}.

I am building a macro markets dashboard. I need recent US macro economic release data.

EVENTS ALREADY IN MY DATABASE (do not include these):
{existing_str}

Please give me the 15 most recent US macro releases that are NOT in my list above.
Focus on: CPI (US CPI YoY), NFP (Non-Farm Payrolls), FOMC (Fed Rate Decision).

Return ONLY a JSON array. No explanation, no markdown, no code blocks. Just the raw JSON.

Each object must have exactly these fields:
{{
  "event_type":   "CPI" | "NFP" | "FOMC",
  "event_name":   "US CPI YoY" | "Non-Farm Payrolls" | "Fed Rate Decision",
  "release_date": "YYYY-MM-DD",
  "release_time": "08:30" or "14:00" (ET),
  "actual":       number (the released value),
  "forecast":     number (the consensus forecast before release),
  "unit":         "% YoY" | "K" | "%"
}}

Rules:
- release_date must be a past date (before {today})
- actual and forecast must be numbers, not strings
- For CPI: actual/forecast are % YoY (e.g. 3.2)
- For NFP: actual/forecast are thousands of jobs (e.g. 216)
- For FOMC: actual/forecast are the fed funds rate % (e.g. 5.25)
- If you are uncertain about a value, use your best estimate
- Sort by release_date descending (most recent first)"""

    print("  Asking Claude for recent macro events...")

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()

    # Claude sometimes wraps in markdown even when told not to — strip it
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)


def save_events(conn, events, existing):
    """Saves new events to macro_events, skipping any already present."""
    cursor     = conn.cursor()
    saved      = 0
    skipped    = 0

    for evt in events:
        key = (evt["event_type"], evt["release_date"])

        if key in existing:
            skipped += 1
            continue

        # Validate required fields
        required = ["event_type", "event_name", "release_date",
                    "release_time", "actual", "forecast", "unit"]
        if not all(k in evt for k in required):
            print(f"  ⚠ Skipping incomplete event: {evt}")
            continue

        surprise = None
        try:
            surprise = round(float(evt["actual"]) - float(evt["forecast"]), 4)
        except (TypeError, ValueError):
            pass

        cursor.execute("""
            INSERT OR IGNORE INTO macro_events
                (event_type, event_name, release_date, release_time,
                 actual, forecast, surprise, unit)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            evt["event_type"],
            evt["event_name"],
            evt["release_date"],
            evt["release_time"],
            float(evt["actual"]),
            float(evt["forecast"]),
            surprise,
            evt["unit"],
        ))

        if cursor.rowcount > 0:
            surprise_str = f"{surprise:+.2f}" if surprise else "—"
            print(f"  ✓ {evt['event_type']:<6} {evt['release_date']}  "
                  f"actual={evt['actual']} {evt['unit']}  "
                  f"forecast={evt['forecast']}  surprise={surprise_str}")
            saved += 1
        else:
            skipped += 1

    conn.commit()
    return saved, skipped


def print_summary(conn):
    cursor = conn.cursor()
    cursor.execute("""
        SELECT event_type, COUNT(*) as n, MAX(release_date) as latest
        FROM macro_events
        GROUP BY event_type
        ORDER BY event_type
    """)
    print("\n── Database summary ──────────────────────────────")
    print(f"  {'Type':<8} {'Events':>7}  {'Latest date'}")
    print(f"  {'-'*8} {'-'*7}  {'-'*12}")
    for t, n, latest in cursor.fetchall():
        print(f"  {t:<8} {n:>7}  {latest}")


def main():
    print("\n=== CostelloeLabs — AI Event Fetcher ===\n")

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set in .env file")
        return

    conn   = sqlite3.connect(DB_FILE)
    client = anthropic.Anthropic(api_key=api_key)

    # Get what we already have
    existing = get_existing_events(conn)
    print(f"  {len(existing)} events already in database\n")

    # Ask Claude for new events
    try:
        events = ask_claude_for_events(client, existing)
        print(f"  Claude returned {len(events)} events\n")
    except json.JSONDecodeError as e:
        print(f"  ✗ Could not parse Claude's response as JSON: {e}")
        print("  Try running again — Claude occasionally formats differently")
        conn.close()
        return
    except Exception as e:
        print(f"  ✗ Error calling Claude: {e}")
        conn.close()
        return

    # Save new ones
    print("Saving new events:")
    saved, skipped = save_events(conn, events, existing)

    print(f"\n  ✓ {saved} new events added")
    if skipped:
        print(f"  — {skipped} already existed, skipped")

    print_summary(conn)
    conn.close()

    if saved > 0:
        print(f"\n✓ Done! Now run fetch_reactions.py to get market data for the new events.")
        print("  Then restart app.py and hard-refresh your browser.\n")
    else:
        print("\n  Database is already up to date.\n")


if __name__ == "__main__":
    main()
