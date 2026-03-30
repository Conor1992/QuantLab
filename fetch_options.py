"""
fetch_options.py
----------------
CostelloeLabs — Option Surface Cleaner & Interpolator

Fetches option chains for energy tickers from Yahoo Finance,
cleans outliers, calculates implied volatility and saves
to macro.db ready for surface fitting.

Tickers:
  CL=F   — WTI Crude Oil futures
  NG=F   — Natural Gas futures
  XLE    — Energy Select Sector ETF (most liquid options)
  XOM    — ExxonMobil (deep liquid single stock)
  CVX    — Chevron

How to run:
  pip install yfinance pandas scipy numpy
  python fetch_options.py
"""

import sqlite3
import time
import math
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, date
from scipy.stats import norm
from scipy.optimize import brentq
from dotenv import load_dotenv

load_dotenv()
DB_FILE = "macro.db"

TICKERS = [
    {"ticker": "XLE",  "label": "Energy ETF (XLE)",         "type": "etf"},
    {"ticker": "XOM",  "label": "ExxonMobil (XOM)",          "type": "stock"},
    {"ticker": "CVX",  "label": "Chevron (CVX)",             "type": "stock"},
    {"ticker": "CL=F", "label": "WTI Crude Oil (CL=F)",      "type": "futures"},
    {"ticker": "NG=F", "label": "Natural Gas (NG=F)",         "type": "futures"},
]

RISK_FREE_RATE = 0.05   # ~current risk free rate


# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────

def setup_tables(conn):
    cursor = conn.cursor()

    # Snapshot metadata — one row per fetch session per ticker
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS option_snapshots (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker       TEXT NOT NULL,
            label        TEXT NOT NULL,
            spot_price   REAL NOT NULL,
            fetch_date   TEXT NOT NULL,
            expiry_count INTEGER,
            total_contracts INTEGER,
            inserted_at  TEXT NOT NULL,
            UNIQUE(ticker, fetch_date)
        )
    """)

    # Raw cleaned option contracts
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS option_contracts (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_id   INTEGER NOT NULL,
            ticker        TEXT NOT NULL,
            fetch_date    TEXT NOT NULL,
            expiry_date   TEXT NOT NULL,
            dte           INTEGER NOT NULL,   -- days to expiry
            strike        REAL NOT NULL,
            option_type   TEXT NOT NULL,      -- 'call' or 'put'
            moneyness     REAL NOT NULL,      -- strike / spot
            bid           REAL,
            ask           REAL,
            mid           REAL,
            volume        INTEGER,
            open_interest INTEGER,
            implied_vol   REAL,              -- cleaned IV (decimal, e.g. 0.35 = 35%)
            iv_source     TEXT,              -- 'yf' or 'calculated'
            is_clean      INTEGER DEFAULT 1, -- 0 = outlier flagged
            FOREIGN KEY (snapshot_id) REFERENCES option_snapshots(id),
            UNIQUE(ticker, fetch_date, expiry_date, strike, option_type)
        )
    """)

    # Saved vol surface explanations
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vol_surface_analyses (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker        TEXT NOT NULL,
            fetch_date    TEXT NOT NULL,
            analysis_type TEXT NOT NULL,   -- 'surface' or 'comparison'
            explanation   TEXT NOT NULL,
            model         TEXT NOT NULL,
            generated_at  TEXT NOT NULL,
            UNIQUE(ticker, fetch_date, analysis_type)
        )
    """)

    conn.commit()
    print("  ✓ Tables ready\n")


# ─────────────────────────────────────────────
# BLACK-SCHOLES IV CALCULATION
# ─────────────────────────────────────────────

def bs_price(S, K, T, r, sigma, option_type='call'):
    """Black-Scholes option price."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    d2 = d1 - sigma*math.sqrt(T)
    if option_type == 'call':
        return S*norm.cdf(d1) - K*math.exp(-r*T)*norm.cdf(d2)
    else:
        return K*math.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)


def calc_iv(market_price, S, K, T, r, option_type='call'):
    """
    Calculates implied volatility by inverting Black-Scholes
    using Brent's method (fast, reliable root finder).
    Returns IV as decimal (0.35 = 35%) or None if no solution.
    """
    if T <= 0 or market_price <= 0:
        return None

    intrinsic = max(0, S-K) if option_type=='call' else max(0, K-S)
    if market_price < intrinsic * 0.99:
        return None   # below intrinsic — arbitrage, skip

    try:
        iv = brentq(
            lambda sigma: bs_price(S, K, T, r, sigma, option_type) - market_price,
            1e-6, 10.0,   # search between 0.001% and 1000% vol
            xtol=1e-6, maxiter=200
        )
        return iv if 0.01 <= iv <= 5.0 else None  # keep 1% - 500%
    except (ValueError, RuntimeError):
        return None


# ─────────────────────────────────────────────
# CHAIN CLEANING
# ─────────────────────────────────────────────

def clean_chain(df, spot, T, r, option_type, debug=False):
    """
    Cleans a raw yfinance option chain.
    Key insight from diagnostic: bid/ask are often ALL zero on Yahoo Finance.
    lastPrice is the only reliable price — we always use it.
    yfinance impliedVolatility returns 0.00001 placeholder — we always recalculate.
    """
    df = df.copy()
    if debug: print(f"      Raw rows: {len(df)}")

    # Use lastPrice as our price source — bid/ask are unreliable on YF
    df['lastPrice'] = pd.to_numeric(df.get('lastPrice', 0), errors='coerce').fillna(0)
    df['bid']       = pd.to_numeric(df.get('bid',       0), errors='coerce').fillna(0)
    df['ask']       = pd.to_numeric(df.get('ask',       0), errors='coerce').fillna(0)

    # Keep any row with a non-zero lastPrice
    df = df[df['lastPrice'] > 0.01].copy()
    if debug: print(f"      After lastPrice filter: {len(df)}")
    if df.empty: return df

    # Mid: use bid/ask if both available, otherwise use lastPrice
    df['mid'] = np.where(
        (df['bid'] > 0) & (df['ask'] > 0),
        (df['bid'] + df['ask']) / 2,
        df['lastPrice']
    )

    # Moneyness filter — keep 0.5x to 1.6x
    df['strike']    = pd.to_numeric(df['strike'], errors='coerce')
    df              = df.dropna(subset=['strike'])
    df['moneyness'] = df['strike'] / spot
    df = df[(df['moneyness'] >= 0.5) & (df['moneyness'] <= 1.6)].copy()
    if debug: print(f"      After moneyness filter: {len(df)}")
    if df.empty: return df

    # Require some volume (YF openInterest is often 0 even for liquid contracts)
    df['volume'] = pd.to_numeric(df.get('volume', 0), errors='coerce').fillna(0)
    df = df[df['volume'] > 0].copy()
    if debug: print(f"      After volume filter: {len(df)}")
    if df.empty: return df

    # Always calculate IV from lastPrice — YF impliedVolatility is a placeholder
    ivs = []
    for _, row in df.iterrows():
        iv = calc_iv(float(row['mid']), spot, float(row['strike']), T, r, option_type)
        ivs.append((iv, 'calculated') if iv else (None, None))

    df['implied_vol'] = [x[0] for x in ivs]
    df['iv_source']   = [x[1] for x in ivs]
    df = df.dropna(subset=['implied_vol']).copy()
    if debug: print(f"      After IV calc: {len(df)}")
    if df.empty: return df

    # Flag statistical outliers (>3σ from median IV)
    median_iv = df['implied_vol'].median()
    std_iv    = df['implied_vol'].std()
    if std_iv > 0:
        df['is_clean'] = ((df['implied_vol'] - median_iv).abs() <= 3 * std_iv).astype(int)
    else:
        df['is_clean'] = 1

    if debug: print(f"      Clean: {df['is_clean'].sum()}  Outliers: {(df['is_clean']==0).sum()}")
    return df


# ─────────────────────────────────────────────
# FETCH ONE TICKER
# ─────────────────────────────────────────────

def fetch_ticker(ticker_info, conn):
    ticker = ticker_info["ticker"]
    label  = ticker_info["label"]
    today  = date.today().isoformat()

    print(f"\n── {label} ({ticker})")

    try:
        t = yf.Ticker(ticker)

        # Get spot price
        hist = t.history(period="2d")
        if hist.empty:
            print(f"   ✗ No price data")
            return 0

        spot = float(hist['Close'].iloc[-1])
        print(f"   Spot: ${spot:.2f}")

        # Get expiry dates
        expiries = t.options
        if not expiries:
            print(f"   ✗ No options available")
            return 0

        # Use up to 6 nearest expiries
        expiries = expiries[:6]
        print(f"   Expiries available: {len(expiries)} — using {len(expiries)}")

        cursor = conn.cursor()

        # Create snapshot record
        cursor.execute("""
            INSERT OR REPLACE INTO option_snapshots
                (ticker, label, spot_price, fetch_date, expiry_count, total_contracts, inserted_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
        """, (ticker, label, spot, today, len(expiries), datetime.now().isoformat()))
        conn.commit()

        cursor.execute("SELECT id FROM option_snapshots WHERE ticker=? AND fetch_date=?", (ticker, today))
        snapshot_id = cursor.fetchone()[0]

        total_saved = 0

        for expiry_str in expiries:
            expiry_dt = datetime.strptime(expiry_str, "%Y-%m-%d").date()
            dte = (expiry_dt - date.today()).days

            if dte < 3:
                continue   # skip expiries in less than 3 days

            T = dte / 365.0

            try:
                chain = t.option_chain(expiry_str)
            except Exception as e:
                print(f"   ✗ Could not fetch {expiry_str}: {e}")
                continue

            exp_saved = 0

            for option_type, df in [('call', chain.calls), ('put', chain.puts)]:
                cleaned = clean_chain(df, spot, T, RISK_FREE_RATE, option_type, debug=True)

                if cleaned.empty:
                    continue

                for _, row in cleaned.iterrows():
                    try:
                        cursor.execute("""
                            INSERT OR IGNORE INTO option_contracts
                                (snapshot_id, ticker, fetch_date, expiry_date, dte,
                                 strike, option_type, moneyness, bid, ask, mid,
                                 volume, open_interest, implied_vol, iv_source, is_clean)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """, (
                            snapshot_id, ticker, today, expiry_str, dte,
                            float(row['strike']), option_type,
                            round(float(row['moneyness']), 4),
                            float(row.get('bid', 0) or 0),
                            float(row.get('ask', 0) or 0),
                            float(row['mid']),
                            int(row.get('volume', 0) or 0),
                            int(row.get('openInterest', 0) or 0),
                            round(float(row['implied_vol']), 6),
                            row['iv_source'],
                            int(row['is_clean'])
                        ))
                        if cursor.rowcount > 0:
                            exp_saved += 1
                    except Exception:
                        continue

            conn.commit()
            total_saved += exp_saved
            clean_count = len(cleaned[cleaned['is_clean']==1]) if not cleaned.empty else 0
            print(f"   {expiry_str} ({dte}d)  — {exp_saved} contracts saved")
            time.sleep(0.3)

        # Update total count on snapshot
        cursor.execute("""
            UPDATE option_snapshots SET total_contracts=? WHERE id=?
        """, (total_saved, snapshot_id))
        conn.commit()

        print(f"   ✓ Total: {total_saved} contracts saved for {ticker}")
        return total_saved

    except Exception as e:
        print(f"   ✗ Error: {e}")
        return 0


# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────

def print_summary(conn):
    cursor = conn.cursor()
    cursor.execute("""
        SELECT os.ticker, os.label, os.spot_price, os.fetch_date,
               COUNT(oc.id) as contracts,
               SUM(CASE WHEN oc.is_clean=1 THEN 1 ELSE 0 END) as clean,
               MIN(oc.implied_vol) as min_iv,
               MAX(oc.implied_vol) as max_iv,
               AVG(oc.implied_vol) as avg_iv
        FROM option_snapshots os
        LEFT JOIN option_contracts oc ON oc.snapshot_id = os.id
        WHERE os.fetch_date = date('now')
        GROUP BY os.ticker
        ORDER BY os.ticker
    """)
    rows = cursor.fetchall()
    if not rows:
        return
    print("\n── Summary ──────────────────────────────────────────────────")
    print(f"  {'Ticker':<8} {'Spot':>8}  {'Total':>7} {'Clean':>7}  {'Min IV':>8} {'Max IV':>8} {'Avg IV':>8}")
    print(f"  {'-'*8} {'-'*8}  {'-'*7} {'-'*7}  {'-'*8} {'-'*8} {'-'*8}")
    for ticker, label, spot, fdate, total, clean, min_iv, max_iv, avg_iv in rows:
        print(f"  {ticker:<8} ${spot:>7.2f}  {total:>7} {clean:>7}  {(min_iv or 0)*100:>7.1f}% {(max_iv or 0)*100:>7.1f}% {(avg_iv or 0)*100:>7.1f}%")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n=== CostelloeLabs — Option Chain Fetcher ===\n")

    conn = sqlite3.connect(DB_FILE)
    setup_tables(conn)

    total = 0
    for ticker_info in TICKERS:
        saved = fetch_ticker(ticker_info, conn)
        total += saved
        time.sleep(1.0)   # pause between tickers

    print_summary(conn)
    conn.close()

    print(f"\n✓ Done — {total} option contracts saved to macro.db")
    print("  Restart app.py and visit http://localhost:5000/vol-surface\n")


if __name__ == "__main__":
    main()
