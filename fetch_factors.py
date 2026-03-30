"""
fetch_factors.py
----------------
CostelloeLabs — Factor Exposure Analyzer

Constructs 5 factor proxies from ETF returns via yfinance,
then runs OLS regression for any stock ticker.

Factor proxies:
  Market  = SPY excess return (SPY - risk-free)
  Value   = IWD - IWF  (Russell 1000 Value minus Growth)
  Size    = IWM - SPY  (Russell 2000 minus S&P 500)
  Momentum= MTUM - SPY (Momentum ETF excess return)
  LowVol  = USMV - SPY (Min Volatility ETF excess return)

How to run:
  pip install yfinance pandas numpy scipy statsmodels
  python fetch_factors.py --ticker AAPL
  python fetch_factors.py --ticker JPM --years 3
"""

import argparse
import sqlite3
import json
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from scipy import stats

DB_FILE = "macro.db"

# ── Factor ETF proxies ────────────────────────────────────────────────────
FACTOR_ETFS = {
    "market":   {"long": "SPY",  "short": None,   "label": "Market Beta",   "colour": "#1a4a3a"},
    "value":    {"long": "IWD",  "short": "IWF",  "label": "Value (HML)",   "colour": "#b8960c"},
    "size":     {"long": "IWM",  "short": "SPY",  "label": "Size (SMB)",    "colour": "#6c3483"},
    "momentum": {"long": "MTUM", "short": "SPY",  "label": "Momentum",      "colour": "#c0392b"},
    "lowvol":   {"long": "USMV", "short": "SPY",  "label": "Low Volatility","colour": "#1a3a6b"},
}

# Approximate daily risk-free rate (3-month T-bill / 252)
RF_DAILY = 0.05 / 252


# ── Database setup ────────────────────────────────────────────────────────

def setup_tables(conn):
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS factor_analyses (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker        TEXT NOT NULL,
            company_name  TEXT,
            sector        TEXT,
            analysis_date TEXT NOT NULL,
            years         INTEGER NOT NULL,
            r_squared     REAL,
            alpha_annual  REAL,
            alpha_pvalue  REAL,
            results_json  TEXT NOT NULL,   -- full regression results as JSON
            inserted_at   TEXT NOT NULL,
            UNIQUE(ticker, analysis_date, years)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS factor_explanations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id  INTEGER NOT NULL UNIQUE,
            explanation  TEXT NOT NULL,
            model        TEXT NOT NULL,
            generated_at TEXT NOT NULL,
            FOREIGN KEY (analysis_id) REFERENCES factor_analyses(id)
        )
    """)

    conn.commit()


# ── Fetch returns ─────────────────────────────────────────────────────────

def fetch_returns(tickers, years=2):
    """Downloads adjusted close prices and computes daily returns."""
    start = (datetime.today() - timedelta(days=365*years+30)).strftime("%Y-%m-%d")

    prices = {}
    for t in tickers:
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty:
                print(f"  ✗ No data for {t}")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            prices[t] = df["Close"]
        except Exception as e:
            print(f"  ✗ Error fetching {t}: {e}")

    if not prices:
        return None

    df = pd.DataFrame(prices).dropna(how="all")
    returns = df.pct_change().dropna()
    return returns


# ── Build factor returns ──────────────────────────────────────────────────

def build_factors(returns):
    """
    Constructs factor return series from ETF long/short portfolios.

    Market = SPY_return - RF
    Value  = IWD_return - IWF_return
    Size   = IWM_return - SPY_return
    Mom    = MTUM_return - SPY_return
    LowVol = USMV_return - SPY_return
    """
    factors = pd.DataFrame(index=returns.index)

    if "SPY" in returns.columns:
        factors["market"]   = returns["SPY"] - RF_DAILY

    if "IWD" in returns.columns and "IWF" in returns.columns:
        factors["value"]    = returns["IWD"] - returns["IWF"]

    if "IWM" in returns.columns and "SPY" in returns.columns:
        factors["size"]     = returns["IWM"] - returns["SPY"]

    if "MTUM" in returns.columns and "SPY" in returns.columns:
        factors["momentum"] = returns["MTUM"] - returns["SPY"]

    if "USMV" in returns.columns and "SPY" in returns.columns:
        factors["lowvol"]   = returns["USMV"] - returns["SPY"]

    return factors.dropna()


# ── OLS Regression ────────────────────────────────────────────────────────

def run_regression(stock_returns, factors):
    """
    Runs OLS: stock_excess_return = α + Σβᵢ·Fᵢ + ε

    Returns dict with:
      - loadings: {factor: beta}
      - t_stats:  {factor: t_statistic}
      - p_values: {factor: p_value}
      - r_squared, adj_r_squared
      - alpha (annualised), alpha p-value
      - residual_std (idiosyncratic vol)
      - total_obs
    """
    # Align on common dates
    common   = stock_returns.index.intersection(factors.index)
    y        = (stock_returns.loc[common] - RF_DAILY).values
    X_df     = factors.loc[common]
    X        = np.column_stack([np.ones(len(y)), X_df.values])
    factor_names = list(X_df.columns)

    # OLS via numpy lstsq
    coeffs, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    y_pred   = X @ coeffs
    y_res    = y - y_pred
    ss_res   = np.sum(y_res**2)
    ss_tot   = np.sum((y - np.mean(y))**2)
    r2       = 1 - ss_res/ss_tot if ss_tot > 0 else 0
    n, k     = len(y), X.shape[1]
    adj_r2   = 1 - (1-r2)*(n-1)/(n-k-1) if n > k+1 else r2

    # Standard errors for t-stats
    sigma2   = ss_res / (n - k)
    cov      = sigma2 * np.linalg.pinv(X.T @ X)
    se       = np.sqrt(np.diag(cov))
    t_stats  = coeffs / se
    p_values = [2 * stats.t.sf(abs(t), df=n-k) for t in t_stats]

    alpha_daily  = coeffs[0]
    alpha_annual = alpha_daily * 252
    alpha_pval   = p_values[0]

    loadings  = {factor_names[i]: round(float(coeffs[i+1]), 6) for i in range(len(factor_names))}
    t_stat_d  = {factor_names[i]: round(float(t_stats[i+1]), 4) for i in range(len(factor_names))}
    p_val_d   = {factor_names[i]: round(float(p_values[i+1]), 6) for i in range(len(factor_names))}

    return {
        "loadings":      loadings,
        "t_stats":       t_stat_d,
        "p_values":      p_val_d,
        "r_squared":     round(float(r2), 6),
        "adj_r_squared": round(float(adj_r2), 6),
        "alpha_daily":   round(float(alpha_daily), 8),
        "alpha_annual":  round(float(alpha_annual), 6),
        "alpha_pvalue":  round(float(alpha_pval), 6),
        "residual_std":  round(float(np.std(y_res) * np.sqrt(252)), 6),
        "total_obs":     int(n),
        "factor_names":  factor_names,
    }


# ── Rolling regression ────────────────────────────────────────────────────

def rolling_regression(stock_returns, factors, window=126):
    """
    Runs rolling OLS with a 126-day (6 month) window.
    Returns DataFrame of rolling factor loadings over time.
    """
    common  = stock_returns.index.intersection(factors.index)
    y_all   = (stock_returns.loc[common] - RF_DAILY)
    X_all   = factors.loc[common]
    factor_names = list(X_all.columns)

    rows = []
    for i in range(window, len(common)+1):
        y = y_all.iloc[i-window:i].values
        X = np.column_stack([np.ones(window), X_all.iloc[i-window:i].values])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            row = {"date": common[i-1].strftime("%Y-%m-%d")}
            for j, f in enumerate(factor_names):
                row[f] = round(float(coeffs[j+1]), 4)
            rows.append(row)
        except Exception:
            continue

    return rows


# ── Get company info ──────────────────────────────────────────────────────

def get_company_info(ticker):
    try:
        t    = yf.Ticker(ticker)
        info = t.info
        return {
            "name":   info.get("longName", ticker),
            "sector": info.get("sector", "Unknown"),
            "market_cap": info.get("marketCap"),
        }
    except Exception:
        return {"name": ticker, "sector": "Unknown", "market_cap": None}


# ── Main analysis function ────────────────────────────────────────────────

def analyse_ticker(ticker, years=2, conn=None):
    """
    Full pipeline: fetch → build factors → regress → save.
    Returns the results dict.
    """
    ticker = ticker.upper()
    today  = datetime.today().strftime("%Y-%m-%d")

    print(f"\n  Analysing {ticker} ({years}yr window)...")

    # All tickers we need
    all_tickers = [ticker, "SPY", "IWD", "IWF", "IWM", "MTUM", "USMV"]

    print("  Fetching returns...")
    returns = fetch_returns(all_tickers, years=years)
    if returns is None or ticker not in returns.columns:
        raise ValueError(f"Could not fetch returns for {ticker}")

    print(f"  Got {len(returns)} daily observations")

    # Build factors
    factors = build_factors(returns)
    stock_r = returns[ticker].loc[factors.index]

    # Drop any remaining NaN
    valid   = stock_r.dropna().index.intersection(factors.dropna().index)
    stock_r = stock_r.loc[valid]
    factors = factors.loc[valid]

    if len(valid) < 60:
        raise ValueError(f"Not enough data: only {len(valid)} observations")

    # OLS regression
    print("  Running OLS regression...")
    result = run_regression(stock_r, factors)

    # Rolling regression
    print("  Computing rolling exposures (126-day window)...")
    rolling = rolling_regression(stock_r, factors)

    # Company info
    info = get_company_info(ticker)

    # Assemble full results
    full_results = {
        **result,
        "ticker":       ticker,
        "company_name": info["name"],
        "sector":       info["sector"],
        "analysis_date": today,
        "years":        years,
        "rolling":      rolling[-252:],   # last year of rolling loadings
    }

    # Save to DB
    if conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO factor_analyses
                (ticker, company_name, sector, analysis_date, years,
                 r_squared, alpha_annual, alpha_pvalue, results_json, inserted_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (
            ticker, info["name"], info["sector"], today, years,
            result["r_squared"], result["alpha_annual"], result["alpha_pvalue"],
            json.dumps(full_results), datetime.now().isoformat()
        ))
        conn.commit()
        print(f"  ✓ Saved to DB (id={cursor.lastrowid})")

    return full_results


# ── Print results ─────────────────────────────────────────────────────────

def print_results(r):
    print(f"\n{'='*55}")
    print(f"  Factor Analysis: {r['ticker']} — {r['company_name']}")
    print(f"  Sector: {r['sector']}   |   {r['years']}yr window   |   n={r['total_obs']}")
    print(f"{'='*55}")
    print(f"\n  R²: {r['r_squared']:.4f}  ({r['r_squared']*100:.1f}% of returns explained)")
    print(f"  Adj R²: {r['adj_r_squared']:.4f}")
    print(f"  Alpha: {r['alpha_annual']*100:+.2f}% annualised  (p={r['alpha_pvalue']:.4f}{'*' if r['alpha_pvalue']<0.05 else ''})")
    print(f"  Idiosyncratic Vol: {r['residual_std']*100:.2f}% annualised")
    print(f"\n  {'Factor':<14} {'Beta':>8}  {'t-stat':>8}  {'p-value':>8}  {'Sig':>4}")
    print(f"  {'-'*14} {'-'*8}  {'-'*8}  {'-'*8}  {'-'*4}")
    for f in r["factor_names"]:
        b = r["loadings"][f]
        t = r["t_stats"][f]
        p = r["p_values"][f]
        sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
        label = FACTOR_ETFS.get(f, {}).get("label", f)
        print(f"  {label:<14} {b:>8.4f}  {t:>8.3f}  {p:>8.4f}  {sig:>4}")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Factor Exposure Analyzer")
    parser.add_argument("--ticker", default="AAPL", help="Stock ticker to analyse")
    parser.add_argument("--years",  default=2, type=int, help="Years of history")
    args = parser.parse_args()

    print(f"\n=== CostelloeLabs — Factor Exposure Analyzer ===")

    conn = sqlite3.connect(DB_FILE)
    setup_tables(conn)

    results = analyse_ticker(args.ticker, args.years, conn)
    print_results(results)
    conn.close()

    print(f"  ✓ Done. Visit http://localhost:5000/factor-analyzer\n")


if __name__ == "__main__":
    main()
