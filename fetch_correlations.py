"""
fetch_correlations.py
---------------------
CostelloeLabs — Correlation Anomaly Detector

Tracks rolling correlations across 7 cross-asset pairs.
Flags anomalies when:
  1. Z-score of current correlation vs historical mean > 2σ
  2. Correlation sign flips (crosses zero)

Asset pairs:
  SPY vs TLT  — Equities vs Rates
  SPY vs VIX  — Equities vs Volatility
  SPY vs DXY  — Equities vs USD
  SPY vs GLD  — Equities vs Gold
  XLE vs CL=F — Energy Equities vs Oil
  TLT vs DXY  — Rates vs USD
  GLD vs DXY  — Gold vs USD

How to run:
  python fetch_correlations.py
"""

import sqlite3
import time
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

DB_FILE    = "macro.db"
YEARS_BACK = 3       # 3 years of history
WINDOW_SHORT = 30    # 30-day rolling window
WINDOW_LONG  = 90    # 90-day rolling window
ZSCORE_THRESHOLD = 2.0   # flag when |z| > 2

PAIRS = [
    {"id": "spy_tlt",  "asset_a": "SPY",  "asset_b": "TLT",   "label": "Equities vs Rates",    "description": "SPY vs TLT — the classic risk-on/risk-off pair. Negative in normal regimes."},
    {"id": "spy_vix",  "asset_a": "SPY",  "asset_b": "^VIX",  "label": "Equities vs Vol",      "description": "SPY vs VIX — should be strongly negative. Breakdown signals volatility dislocation."},
    {"id": "spy_dxy",  "asset_a": "SPY",  "asset_b": "DX-Y.NYB", "label": "Equities vs USD",   "description": "SPY vs DXY — typically negative (risk-on weakens USD). Sign flip signals dollar stress."},
    {"id": "spy_gld",  "asset_a": "SPY",  "asset_b": "GLD",   "label": "Equities vs Gold",     "description": "SPY vs GLD — low/mixed. High positive = risk-on, high negative = fear."},
    {"id": "xle_cl",   "asset_a": "XLE",  "asset_b": "CL=F",  "label": "Energy Stocks vs Oil", "description": "XLE vs Crude Oil — should be highly positive. Breakdown = energy sector decoupling."},
    {"id": "tlt_dxy",  "asset_a": "TLT",  "asset_b": "DX-Y.NYB", "label": "Rates vs USD",      "description": "TLT vs DXY — flight-to-safety pair. Breakdown signals unusual USD/rates dynamics."},
    {"id": "gld_dxy",  "asset_a": "GLD",  "asset_b": "DX-Y.NYB", "label": "Gold vs USD",       "description": "GLD vs DXY — structurally negative (USD up = gold down). Sign flip = major regime shift."},
]

# Expected regime correlations (for context in AI explanations)
REGIME_CONTEXT = {
    "spy_tlt":  {"normal": -0.5, "stress": +0.3, "note": "turns positive in stagflation or rate shock regimes"},
    "spy_vix":  {"normal": -0.7, "stress": -0.3, "note": "less negative when vol is selling off on good news"},
    "spy_dxy":  {"normal": -0.2, "stress": +0.4, "note": "turns positive in risk-off dollar rallies"},
    "spy_gld":  {"normal":  0.0, "stress": -0.5, "note": "strongly negative in equity crashes as gold bids"},
    "xle_cl":   {"normal": +0.7, "stress": +0.3, "note": "breaks down when energy sector lags crude rally"},
    "tlt_dxy":  {"normal": -0.1, "stress": +0.5, "note": "positive in dollar shortage / global stress events"},
    "gld_dxy":  {"normal": -0.6, "stress": -0.1, "note": "less negative when both rally as safe havens"},
}


# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────

def setup_tables(conn):
    cursor = conn.cursor()

    # Pair catalogue
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS correlation_pairs (
            pair_id     TEXT PRIMARY KEY,
            asset_a     TEXT NOT NULL,
            asset_b     TEXT NOT NULL,
            label       TEXT NOT NULL,
            description TEXT
        )
    """)

    # Daily rolling correlation values
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS correlation_series (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            pair_id      TEXT NOT NULL,
            date         TEXT NOT NULL,
            corr_30d     REAL,
            corr_90d     REAL,
            zscore_30d   REAL,
            zscore_90d   REAL,
            sign_flip_30 INTEGER DEFAULT 0,
            sign_flip_90 INTEGER DEFAULT 0,
            is_anomaly   INTEGER DEFAULT 0,
            anomaly_type TEXT,
            inserted_at  TEXT NOT NULL,
            UNIQUE(pair_id, date)
        )
    """)

    # Saved anomaly snapshots (latest state per pair)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS correlation_anomalies (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            pair_id      TEXT NOT NULL,
            detected_date TEXT NOT NULL,
            corr_30d     REAL,
            corr_90d     REAL,
            zscore_30d   REAL,
            zscore_90d   REAL,
            anomaly_type TEXT NOT NULL,
            resolved     INTEGER DEFAULT 0,
            inserted_at  TEXT NOT NULL
        )
    """)

    # AI explanations for anomalies
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS correlation_explanations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_date TEXT NOT NULL,
            explanation  TEXT NOT NULL,
            model        TEXT NOT NULL,
            generated_at TEXT NOT NULL,
            UNIQUE(snapshot_date)
        )
    """)

    conn.commit()

    # Upsert pair catalogue
    for p in PAIRS:
        cursor.execute("""
            INSERT OR REPLACE INTO correlation_pairs
                (pair_id, asset_a, asset_b, label, description)
            VALUES (?,?,?,?,?)
        """, (p["id"], p["asset_a"], p["asset_b"], p["label"], p["description"]))
    conn.commit()
    print("  ✓ Tables ready\n")


# ─────────────────────────────────────────────
# FETCH PRICES
# ─────────────────────────────────────────────

def fetch_all_prices(years=YEARS_BACK):
    """Downloads all unique tickers needed across all pairs."""
    tickers = list(set(
        t for p in PAIRS for t in [p["asset_a"], p["asset_b"]]
    ))
    start = (datetime.today() - timedelta(days=365*years+30)).strftime("%Y-%m-%d")

    print(f"  Fetching {len(tickers)} tickers: {', '.join(tickers)}")
    prices = {}

    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
            if df.empty:
                print(f"    ✗ No data for {ticker}")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            # Use Close for most, but VIX uses Close directly
            prices[ticker] = df["Close"]
            print(f"    ✓ {ticker}: {len(df)} days")
        except Exception as e:
            print(f"    ✗ {ticker}: {e}")
        time.sleep(0.3)

    return pd.DataFrame(prices).dropna(how="all")


# ─────────────────────────────────────────────
# COMPUTE ROLLING CORRELATIONS
# ─────────────────────────────────────────────

def compute_pair_correlations(prices, pair):
    """
    Computes 30-day and 90-day rolling correlations for one pair.
    Also computes z-score vs trailing 252-day mean/std.
    Flags sign flips and z-score anomalies.
    Returns DataFrame.
    """
    a, b = pair["asset_a"], pair["asset_b"]

    # Handle VIX — use level changes not pct_change (VIX is already a rate)
    if a == "^VIX" or b == "^VIX":
        vix_col = "^VIX" if "^VIX" in prices.columns else None
        if not vix_col:
            print(f"    ✗ VIX not available")
            return None
        ret_a = prices[a].pct_change() if a != "^VIX" else prices[a].diff()
        ret_b = prices[b].pct_change() if b != "^VIX" else prices[b].diff()
    else:
        if a not in prices.columns or b not in prices.columns:
            print(f"    ✗ Missing data for {a} or {b}")
            return None
        ret_a = prices[a].pct_change()
        ret_b = prices[b].pct_change()

    # Align
    df = pd.DataFrame({"a": ret_a, "b": ret_b}).dropna()

    if len(df) < WINDOW_LONG + 30:
        print(f"    ✗ Not enough data ({len(df)} rows)")
        return None

    # Rolling correlations
    df["corr_30d"] = df["a"].rolling(WINDOW_SHORT).corr(df["b"])
    df["corr_90d"] = df["a"].rolling(WINDOW_LONG).corr(df["b"])

    # Z-scores — rolling 252-day mean and std of the 90d correlation
    df["corr_90d_mean"] = df["corr_90d"].rolling(252, min_periods=90).mean()
    df["corr_90d_std"]  = df["corr_90d"].rolling(252, min_periods=90).std()
    df["zscore_90d"]    = (df["corr_90d"] - df["corr_90d_mean"]) / df["corr_90d_std"].replace(0, np.nan)

    df["corr_30d_mean"] = df["corr_30d"].rolling(252, min_periods=60).mean()
    df["corr_30d_std"]  = df["corr_30d"].rolling(252, min_periods=60).std()
    df["zscore_30d"]    = (df["corr_30d"] - df["corr_30d_mean"]) / df["corr_30d_std"].replace(0, np.nan)

    # Sign flips — compare sign today vs 5 days ago
    df["sign_flip_30"] = (
        (df["corr_30d"].shift(5) * df["corr_30d"] < 0) &
        df["corr_30d"].notna() & df["corr_30d"].shift(5).notna()
    ).astype(int)

    df["sign_flip_90"] = (
        (df["corr_90d"].shift(10) * df["corr_90d"] < 0) &
        df["corr_90d"].notna() & df["corr_90d"].shift(10).notna()
    ).astype(int)

    # Anomaly flag — z-score or sign flip
    df["is_anomaly"] = (
        (df["zscore_30d"].abs() > ZSCORE_THRESHOLD) |
        (df["zscore_90d"].abs() > ZSCORE_THRESHOLD) |
        (df["sign_flip_30"] == 1) |
        (df["sign_flip_90"] == 1)
    ).astype(int)

    # Anomaly type description
    def get_anomaly_type(row):
        types = []
        if pd.notna(row["zscore_30d"]) and abs(row["zscore_30d"]) > ZSCORE_THRESHOLD:
            types.append(f"30d z={row['zscore_30d']:.1f}σ")
        if pd.notna(row["zscore_90d"]) and abs(row["zscore_90d"]) > ZSCORE_THRESHOLD:
            types.append(f"90d z={row['zscore_90d']:.1f}σ")
        if row["sign_flip_30"]: types.append("30d sign flip")
        if row["sign_flip_90"]: types.append("90d sign flip")
        return ", ".join(types) if types else None

    df["anomaly_type"] = df.apply(get_anomaly_type, axis=1)
    df["date"] = df.index.strftime("%Y-%m-%d")

    return df[["date", "corr_30d", "corr_90d", "zscore_30d", "zscore_90d",
               "sign_flip_30", "sign_flip_90", "is_anomaly", "anomaly_type"]].dropna(subset=["corr_90d"])


# ─────────────────────────────────────────────
# SAVE TO DATABASE
# ─────────────────────────────────────────────

def save_pair(conn, pair_id, df):
    cursor    = conn.cursor()
    now       = datetime.now().isoformat()
    saved     = 0
    anomalies = 0

    for _, row in df.iterrows():
        cursor.execute("""
            INSERT OR REPLACE INTO correlation_series
                (pair_id, date, corr_30d, corr_90d, zscore_30d, zscore_90d,
                 sign_flip_30, sign_flip_90, is_anomaly, anomaly_type, inserted_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (
            pair_id,
            row["date"],
            round(float(row["corr_30d"]), 6)  if pd.notna(row["corr_30d"])  else None,
            round(float(row["corr_90d"]), 6)  if pd.notna(row["corr_90d"])  else None,
            round(float(row["zscore_30d"]), 4) if pd.notna(row["zscore_30d"]) else None,
            round(float(row["zscore_90d"]), 4) if pd.notna(row["zscore_90d"]) else None,
            int(row["sign_flip_30"]),
            int(row["sign_flip_90"]),
            int(row["is_anomaly"]),
            row["anomaly_type"],
            now
        ))
        if cursor.rowcount > 0:
            saved += 1
        if row["is_anomaly"]:
            anomalies += 1

    # Save latest anomaly if flagged today
    latest = df.iloc[-1]
    if latest["is_anomaly"]:
        cursor.execute("""
            INSERT OR IGNORE INTO correlation_anomalies
                (pair_id, detected_date, corr_30d, corr_90d, zscore_30d, zscore_90d,
                 anomaly_type, inserted_at)
            VALUES (?,?,?,?,?,?,?,?)
        """, (
            pair_id, latest["date"],
            round(float(latest["corr_30d"]), 6) if pd.notna(latest["corr_30d"]) else None,
            round(float(latest["corr_90d"]), 6) if pd.notna(latest["corr_90d"]) else None,
            round(float(latest["zscore_30d"]), 4) if pd.notna(latest["zscore_30d"]) else None,
            round(float(latest["zscore_90d"]), 4) if pd.notna(latest["zscore_90d"]) else None,
            latest["anomaly_type"], now
        ))

    conn.commit()
    return saved, anomalies


# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────

def print_summary(conn):
    cursor = conn.cursor()
    cursor.execute("""
        SELECT cs.pair_id, cp.label,
               cs.corr_30d, cs.corr_90d, cs.zscore_30d, cs.zscore_90d,
               cs.is_anomaly, cs.anomaly_type
        FROM correlation_series cs
        JOIN correlation_pairs cp ON cp.pair_id = cs.pair_id
        WHERE cs.date = (SELECT MAX(date) FROM correlation_series WHERE pair_id = cs.pair_id)
        ORDER BY cs.pair_id
    """)
    rows = cursor.fetchall()
    print(f"\n── Latest Correlations ─────────────────────────────────────────")
    print(f"  {'Pair':<26} {'30d':>7} {'90d':>7} {'Z(30)':>7} {'Z(90)':>7}  Flag")
    print(f"  {'-'*26} {'-'*7} {'-'*7} {'-'*7} {'-'*7}  ----")
    for row in rows:
        pair_id, label, c30, c90, z30, z90, anom, atype = row
        flag = "⚠ ANOMALY" if anom else "—"
        print(f"  {label:<26} {(c30 or 0):>7.3f} {(c90 or 0):>7.3f} {(z30 or 0):>7.2f} {(z90 or 0):>7.2f}  {flag}")
        if anom and atype:
            print(f"  {'':26}   → {atype}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n=== CostelloeLabs — Correlation Anomaly Detector ===\n")

    conn = sqlite3.connect(DB_FILE)
    setup_tables(conn)

    prices = fetch_all_prices(years=YEARS_BACK)
    if prices.empty:
        print("  ✗ No price data — check internet connection")
        conn.close()
        return

    print(f"\n  Computing rolling correlations for {len(PAIRS)} pairs...\n")
    total_saved = 0

    for pair in PAIRS:
        print(f"  {pair['label']} ({pair['asset_a']} vs {pair['asset_b']})")
        df = compute_pair_correlations(prices, pair)
        if df is None or df.empty:
            print(f"    ✗ Skipped")
            continue
        saved, anomalies = save_pair(conn, pair["id"], df)
        latest = df.iloc[-1]
        c30 = latest["corr_30d"] if pd.notna(latest["corr_30d"]) else 0
        c90 = latest["corr_90d"] if pd.notna(latest["corr_90d"]) else 0
        flag = f"  ⚠  {latest['anomaly_type']}" if latest["is_anomaly"] else ""
        print(f"    ✓ {saved} rows saved  |  Latest: 30d={c30:+.3f}  90d={c90:+.3f}{flag}")
        total_saved += saved

    print_summary(conn)
    conn.close()

    print(f"\n  ✓ Done — {total_saved} correlation observations saved")
    print("  Restart app.py and visit http://localhost:5000/correlations\n")


if __name__ == "__main__":
    main()
