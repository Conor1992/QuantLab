"""
fetch_vol_target.py
-------------------
CostelloeLabs — Volatility Targeting Model

Scales position size inversely to realised volatility.
Targets a constant annualised risk budget regardless of market conditions.

Position size = Vol Target / Realised Vol

When vol is high  → reduce exposure (smaller position)
When vol is low   → increase exposure (larger position, capped at 1.5x)

This is the core mechanic behind:
  - Risk parity funds (Bridgewater All Weather)
  - Managed futures / CTA strategies
  - Dynamic leverage models

Assets: SPY, TLT, GLD, EFA
Windows: 21-day (fast) and 63-day (standard)
Target vol: 10% annualised per asset (equal risk budget)

All maths from scratch. No libraries.
"""

import sqlite3
import json
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

DB_FILE = "macro.db"

ASSETS = [
    {"ticker": "SPY",  "name": "S&P 500",       "colour": "#1a4a3a"},
    {"ticker": "TLT",  "name": "Long Bonds",     "colour": "#b8960c"},
    {"ticker": "GLD",  "name": "Gold",           "colour": "#c0392b"},
    {"ticker": "EFA",  "name": "Intl Developed", "colour": "#6c3483"},
]

VOL_TARGET   = 0.10   # 10% annualised vol target per asset
MAX_LEVERAGE = 1.5    # cap position at 1.5x (150% exposure)
MIN_LEVERAGE = 0.0    # floor at 0 (no shorting)
WINDOW_FAST  = 21     # 1-month realised vol
WINDOW_SLOW  = 63     # 3-month realised vol
YEARS        = 5      # backtest history


# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────

def setup_tables(conn):
    cur = conn.cursor()
    for sql in [
        """CREATE TABLE IF NOT EXISTS vol_target_runs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date     TEXT NOT NULL UNIQUE,
            results_json TEXT NOT NULL,
            inserted_at  TEXT NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS vol_target_explanations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date     TEXT NOT NULL UNIQUE,
            explanation  TEXT NOT NULL,
            model        TEXT NOT NULL,
            generated_at TEXT NOT NULL)"""
    ]:
        try: cur.execute(sql)
        except: pass
    conn.commit()


# ─────────────────────────────────────────────
# DATA FETCH
# ─────────────────────────────────────────────

def fetch_prices(years=YEARS):
    tickers = [a["ticker"] for a in ASSETS]
    start   = (datetime.today() - timedelta(days=365*years + 90)).strftime("%Y-%m-%d")
    print(f"\n  Fetching {len(tickers)} assets from {start}...")
    prices  = {}
    for t in tickers:
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty: print(f"    ✗ {t}"); continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            prices[t] = df["Close"]
            print(f"    ✓ {t}: {len(df)} days")
        except Exception as e:
            print(f"    ✗ {t}: {e}")
    return pd.DataFrame(prices).dropna(how="all")


# ─────────────────────────────────────────────
# REALISED VOLATILITY — FROM SCRATCH
# ─────────────────────────────────────────────

def realised_vol(returns, window):
    """
    Rolling annualised realised volatility.
    vol(t) = std(log_returns[t-window:t]) * sqrt(252)
    """
    log_ret = np.log(returns + 1)
    vol     = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(log_ret)):
        window_ret = log_ret.iloc[i-window:i].values
        vol.iloc[i] = float(np.std(window_ret, ddof=1) * np.sqrt(252))
    return vol


# ─────────────────────────────────────────────
# POSITION SIZING — FROM SCRATCH
# ─────────────────────────────────────────────

def compute_position_sizes(vol_series, vol_target=VOL_TARGET,
                            max_lev=MAX_LEVERAGE, min_lev=MIN_LEVERAGE):
    """
    Position size = Vol Target / Realised Vol
    Clipped between min and max leverage.

    When realised vol = 10% → position = 1.0 (fully invested)
    When realised vol = 20% → position = 0.5 (half invested)
    When realised vol =  5% → position = 1.5 (capped, 150% invested)
    """
    sizes = vol_target / vol_series.replace(0, np.nan)
    sizes = sizes.clip(lower=min_lev, upper=max_lev)
    return sizes


# ─────────────────────────────────────────────
# STRATEGY RETURNS — FROM SCRATCH
# ─────────────────────────────────────────────

def compute_strategy_returns(prices, position_sizes):
    """
    Daily strategy return = position_size(t-1) * asset_return(t)
    Position is determined one day before, applied the next day.
    """
    asset_returns   = prices.pct_change()
    strategy_returns= position_sizes.shift(1) * asset_returns
    return strategy_returns, asset_returns


# ─────────────────────────────────────────────
# PORTFOLIO CONSTRUCTION — FROM SCRATCH
# ─────────────────────────────────────────────

def build_portfolio(strategy_returns_dict, asset_returns, tickers):
    """
    Equal-weight portfolio of vol-targeted assets.
    Each asset contributes 1/N to the portfolio.
    Also builds equal-weight buy-and-hold for comparison.
    """
    n = len(tickers)
    port_rets = pd.DataFrame(index=asset_returns.index)

    for t, rets in strategy_returns_dict.items():
        port_rets[t] = rets

    port_rets = port_rets.dropna()
    portfolio  = port_rets.mean(axis=1)   # equal-weight mean

    # Buy and hold comparison
    bah_rets   = asset_returns[tickers].dropna()
    bah_rets   = bah_rets.loc[port_rets.index]
    buyhold    = bah_rets.mean(axis=1)

    return portfolio, buyhold, port_rets


# ─────────────────────────────────────────────
# PERFORMANCE METRICS — FROM SCRATCH
# ─────────────────────────────────────────────

def perf_metrics(daily_returns, label=""):
    r = daily_returns.dropna().values
    if len(r) < 10:
        return {}

    # Annualised
    ann_ret = float(np.mean(r) * 252)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252))
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0

    # Sortino
    neg     = r[r < 0]
    d_vol   = float(np.std(neg, ddof=1) * np.sqrt(252)) if len(neg) > 1 else 0
    sortino = ann_ret / d_vol if d_vol > 0 else 0

    # Max drawdown
    cum     = np.cumprod(1 + r)
    peak    = np.maximum.accumulate(cum)
    dd      = cum / peak - 1
    max_dd  = float(np.min(dd))

    # Calmar
    calmar  = ann_ret / abs(max_dd) if max_dd < 0 else 0

    # Total return
    total   = float(np.prod(1 + r) - 1)

    # Hit rate
    hit     = float(np.mean(r > 0))

    return {
        "label":       label,
        "ann_return":  round(ann_ret * 100, 2),
        "ann_vol":     round(ann_vol * 100, 2),
        "sharpe":      round(sharpe, 3),
        "sortino":     round(sortino, 3),
        "max_drawdown":round(max_dd * 100, 2),
        "calmar":      round(calmar, 3),
        "total_return":round(total * 100, 2),
        "hit_rate":    round(hit * 100, 1),
        "n_days":      len(r),
    }


# ─────────────────────────────────────────────
# RISK CONTRIBUTION — FROM SCRATCH
# ─────────────────────────────────────────────

def risk_contributions(port_returns_df, tickers):
    """
    Marginal risk contribution of each asset to portfolio vol.
    RC_i = w_i * Cov(r_i, r_portfolio) / portfolio_vol

    For equal-weight: w_i = 1/N
    """
    n       = len(tickers)
    rets    = port_returns_df[tickers].dropna().values
    cov     = np.cov(rets.T) * 252          # annualised covariance
    w       = np.ones(n) / n
    port_vol= float(np.sqrt(w @ cov @ w))
    mrc     = cov @ w                        # marginal risk contributions
    rc      = w * mrc / port_vol if port_vol > 0 else w * 0
    rc_pct  = rc / rc.sum() * 100 if rc.sum() > 0 else rc * 0

    return {
        t: round(float(rc_pct[i]), 2)
        for i, t in enumerate(tickers)
    }


# ─────────────────────────────────────────────
# SERIES DOWNSAMPLING FOR CHART
# ─────────────────────────────────────────────

def downsample(series, max_points=300):
    """Downsample a series to max_points for chart performance."""
    if len(series) <= max_points:
        return series
    step = len(series) // max_points
    return series.iloc[::step]


# ─────────────────────────────────────────────
# MAIN BACKTEST
# ─────────────────────────────────────────────

def run_vol_targeting(conn=None):
    today = datetime.today().strftime("%Y-%m-%d")

    # Check cache
    if conn:
        cached = conn.execute(
            "SELECT id, results_json FROM vol_target_runs WHERE run_date=?", (today,)
        ).fetchone()
        if cached:
            print(f"\n  ✓ Loaded from cache")
            r = json.loads(cached[1]); r["run_id"] = cached[0]; return r

    print("\n=== CostelloeLabs — Volatility Targeting Model ===")
    prices  = fetch_prices(years=YEARS)
    tickers = [a["ticker"] for a in ASSETS if a["ticker"] in prices.columns]
    names   = {a["ticker"]: a["name"] for a in ASSETS}

    daily_rets = prices[tickers].pct_change()

    results_by_window = {}

    for window_label, window in [("fast", WINDOW_FAST), ("slow", WINDOW_SLOW)]:
        print(f"\n  [{window_label.upper()} — {window}d window]")

        # Realised vol per asset
        vols = {}
        for t in tickers:
            vols[t] = realised_vol(daily_rets[t].dropna(), window)

        # Position sizes
        sizes = {}
        for t in tickers:
            sizes[t] = compute_position_sizes(vols[t])

        # Strategy returns per asset
        strat_rets = {}
        for t in tickers:
            sr, _ = compute_strategy_returns(prices[t], sizes[t])
            strat_rets[t] = sr

        # Portfolio
        portfolio, buyhold, port_df = build_portfolio(strat_rets, daily_rets, tickers)

        # Metrics
        port_metrics = perf_metrics(portfolio, "Vol Target Portfolio")
        bah_metrics  = perf_metrics(buyhold,   "Buy & Hold (EW)")
        per_asset_m  = {t: perf_metrics(strat_rets[t].dropna(), names[t]) for t in tickers}

        # Risk contributions
        rc = risk_contributions(port_df, tickers)

        # Equity curves (indexed to 100)
        port_cum  = (np.cumprod(1 + portfolio.dropna().values) * 100).tolist()
        bah_cum   = (np.cumprod(1 + buyhold.dropna().values)   * 100).tolist()
        dates_cum = [d.strftime("%Y-%m-%d") for d in portfolio.dropna().index]

        # Downsample for charts
        ds_idx = portfolio.dropna().index
        ds_step= max(1, len(ds_idx) // 300)

        # Rolling vol series (annualised %)
        vol_series = {}
        for t in tickers:
            vs = vols[t].dropna()
            vs_ds = downsample(vs, 300)
            vol_series[t] = {
                "dates":  [d.strftime("%Y-%m-%d") for d in vs_ds.index],
                "values": [round(float(v)*100, 2) for v in vs_ds.values],
            }

        # Position size series
        size_series = {}
        for t in tickers:
            sz = sizes[t].dropna()
            sz_ds = downsample(sz, 300)
            size_series[t] = {
                "dates":  [d.strftime("%Y-%m-%d") for d in sz_ds.index],
                "values": [round(float(v), 4) for v in sz_ds.values],
            }

        # Current state
        current = {}
        for t in tickers:
            v = vols[t].dropna()
            s = sizes[t].dropna()
            current[t] = {
                "name":           names[t],
                "current_vol":    round(float(v.iloc[-1])*100, 2) if len(v) else None,
                "current_size":   round(float(s.iloc[-1]), 4) if len(s) else None,
                "size_pct":       round(float(s.iloc[-1])*100, 1) if len(s) else None,
                "risk_contrib":   rc.get(t, 0),
            }

        results_by_window[window_label] = {
            "window":        window,
            "window_label":  f"{window}-day",
            "portfolio":     port_metrics,
            "buyhold":       bah_metrics,
            "per_asset":     per_asset_m,
            "risk_contrib":  rc,
            "equity_curve":  {"dates": dates_cum[::ds_step], "portfolio": port_cum[::ds_step], "buyhold": bah_cum[::ds_step]},
            "vol_series":    vol_series,
            "size_series":   size_series,
            "current":       current,
        }

        # Print summary
        pm = port_metrics; bm = bah_metrics
        print(f"  Portfolio: CAGR={pm['ann_return']:.1f}%  Sharpe={pm['sharpe']:.3f}  MaxDD={pm['max_drawdown']:.1f}%")
        print(f"  Buy&Hold:  CAGR={bm['ann_return']:.1f}%  Sharpe={bm['sharpe']:.3f}  MaxDD={bm['max_drawdown']:.1f}%")
        print(f"  Risk contributions: {', '.join(f'{t}={rc[t]:.1f}%' for t in tickers)}")

    result = {
        "run_date":  today,
        "tickers":   tickers,
        "names":     names,
        "assets":    ASSETS,
        "params":    {"vol_target": VOL_TARGET*100, "max_leverage": MAX_LEVERAGE, "window_fast": WINDOW_FAST, "window_slow": WINDOW_SLOW, "years": YEARS},
        "fast":      results_by_window["fast"],
        "slow":      results_by_window["slow"],
    }

    if conn:
        cur = conn.cursor()
        cur.execute("INSERT OR REPLACE INTO vol_target_runs (run_date,results_json,inserted_at) VALUES (?,?,?)",
                    (today, json.dumps(result), datetime.now().isoformat()))
        conn.commit()
        result["run_id"] = cur.lastrowid
        print(f"\n  ✓ Saved (id={result['run_id']})")

    return result


if __name__ == "__main__":
    conn = sqlite3.connect(DB_FILE)
    setup_tables(conn)
    result = run_vol_targeting(conn)
    conn.close()
    print("\n  Visit http://localhost:5000/vol-targeting\n")
