"""
fetch_momentum.py
-----------------
CostelloeLabs — Momentum Backtest Engine

Built entirely from scratch. No backtesting libraries.
No bt, zipline, backtrader, or quantstats.

Strategy:
  Universe  : 10 S&P 500 sector ETFs
  Signal    : 12-1 month momentum (12m return, skip last month)
  Portfolio : Long top 3, Short bottom 3 — equal weight each side
  Rebalance : Monthly (first trading day of each month)
  Benchmark : SPY (buy and hold)

Performance metrics — all hand-rolled:
  Total Return, CAGR, Sharpe Ratio, Sortino Ratio,
  Max Drawdown, Calmar Ratio, Hit Rate, Avg Win/Loss,
  Monthly Turnover, Annualised Volatility

How to run:
  python fetch_momentum.py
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

UNIVERSE = [
    {"ticker": "XLK",  "name": "Technology"},
    {"ticker": "XLF",  "name": "Financials"},
    {"ticker": "XLE",  "name": "Energy"},
    {"ticker": "XLV",  "name": "Healthcare"},
    {"ticker": "XLI",  "name": "Industrials"},
    {"ticker": "XLY",  "name": "Consumer Discretionary"},
    {"ticker": "XLP",  "name": "Consumer Staples"},
    {"ticker": "XLU",  "name": "Utilities"},
    {"ticker": "XLB",  "name": "Materials"},
    {"ticker": "XLRE", "name": "Real Estate"},
]

BENCHMARK   = "SPY"
LOOKBACK    = 12    # months for momentum signal
SKIP_MONTH  = 1     # skip most recent month (reversal effect)
LONG_N      = 3     # number of long positions
SHORT_N     = 3     # number of short positions
YEARS       = 10    # years of backtest history
RF_ANNUAL   = 0.04  # risk-free rate for Sharpe/Sortino


# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────

def setup_tables(conn):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS momentum_runs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date     TEXT NOT NULL,
            params_json  TEXT NOT NULL,
            results_json TEXT NOT NULL,
            inserted_at  TEXT NOT NULL,
            UNIQUE(run_date)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS momentum_explanations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      INTEGER NOT NULL UNIQUE,
            explanation TEXT NOT NULL,
            model       TEXT NOT NULL,
            generated_at TEXT NOT NULL
        )
    """)
    conn.commit()
    print("  ✓ Tables ready")


# ─────────────────────────────────────────────
# DATA FETCH
# ─────────────────────────────────────────────

def fetch_prices(years=YEARS):
    tickers = [t["ticker"] for t in UNIVERSE] + [BENCHMARK]
    start   = (datetime.today() - timedelta(days=365*years + 90)).strftime("%Y-%m-%d")

    print(f"\n  Fetching {len(tickers)} tickers from {start}...")
    prices = {}

    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
            if df.empty:
                print(f"    ✗ {ticker}: no data")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            prices[ticker] = df["Close"]
            print(f"    ✓ {ticker}: {len(df)} days")
        except Exception as e:
            print(f"    ✗ {ticker}: {e}")

    return pd.DataFrame(prices).dropna(how="all")


# ─────────────────────────────────────────────
# STRATEGY ENGINE — ALL FROM SCRATCH
# ─────────────────────────────────────────────

def compute_monthly_returns(prices):
    """Resample daily prices to month-end, compute monthly returns."""
    monthly = prices.resample("ME").last()
    returns = monthly.pct_change()
    return monthly, returns


def compute_momentum_signal(monthly_prices):
    """
    12-1 month momentum signal.
    For each month t:
      signal = price[t-1] / price[t-13] - 1
      (return from 13 months ago to 1 month ago, skipping last month)
    """
    universe_tickers = [t["ticker"] for t in UNIVERSE]
    signals = pd.DataFrame(index=monthly_prices.index, columns=universe_tickers, dtype=float)

    for i in range(len(monthly_prices)):
        if i < LOOKBACK + SKIP_MONTH:
            continue
        current = monthly_prices.iloc[i - SKIP_MONTH]    # price 1 month ago
        past    = monthly_prices.iloc[i - LOOKBACK - SKIP_MONTH]  # price 13 months ago

        for t in universe_tickers:
            if t in current.index and t in past.index:
                if past[t] > 0 and not np.isnan(past[t]) and not np.isnan(current[t]):
                    signals.iloc[i][t] = current[t] / past[t] - 1

    return signals


def build_portfolio_weights(signals, universe_tickers):
    """
    Each month: rank tickers by momentum signal.
    Long top LONG_N, Short bottom SHORT_N, equal weight each side.
    Returns DataFrame of weights (positive = long, negative = short).
    """
    weights = pd.DataFrame(0.0, index=signals.index, columns=universe_tickers)

    for i, date in enumerate(signals.index):
        row = signals.loc[date].dropna()
        if len(row) < LONG_N + SHORT_N:
            continue

        ranked = row.sort_values(ascending=False)
        longs  = ranked.index[:LONG_N].tolist()
        shorts = ranked.index[-SHORT_N:].tolist()

        for t in longs:
            weights.loc[date, t] = 1.0 / LONG_N
        for t in shorts:
            weights.loc[date, t] = -1.0 / SHORT_N

    return weights


def compute_strategy_returns(weights, monthly_returns, universe_tickers):
    """
    Compute strategy P&L from weights and forward returns.
    Weight at month t is applied to return at month t+1.
    """
    strat_returns = []
    dates         = []

    for i in range(len(weights) - 1):
        date        = weights.index[i]
        next_date   = weights.index[i + 1]
        w           = weights.iloc[i]
        r           = monthly_returns.iloc[i + 1]

        if w.abs().sum() == 0:
            continue

        # Portfolio return = sum of weight * asset return
        valid = [t for t in universe_tickers if t in r.index and not np.isnan(r[t])]
        if not valid:
            continue

        port_ret = sum(w[t] * r[t] for t in valid if t in w.index)
        strat_returns.append(port_ret)
        dates.append(next_date)

    return pd.Series(strat_returns, index=dates, name="strategy")


def compute_portfolio_holdings(weights, signals, universe_tickers):
    """
    Returns a list of monthly holdings for display.
    Each entry: {date, longs: [{ticker,name,signal}], shorts: [...]}
    """
    holdings = []
    ticker_names = {t["ticker"]: t["name"] for t in UNIVERSE}

    for i, date in enumerate(signals.index):
        row = signals.loc[date].dropna()
        if len(row) < LONG_N + SHORT_N:
            continue
        ranked = row.sort_values(ascending=False)
        longs  = [{"ticker": t, "name": ticker_names.get(t, t), "signal": round(float(ranked[t]*100), 2)} for t in ranked.index[:LONG_N]]
        shorts = [{"ticker": t, "name": ticker_names.get(t, t), "signal": round(float(ranked[t]*100), 2)} for t in ranked.index[-SHORT_N:]]
        holdings.append({
            "date":   date.strftime("%Y-%m-%d"),
            "longs":  longs,
            "shorts": shorts,
        })

    return holdings[-24:]   # last 24 months


# ─────────────────────────────────────────────
# PERFORMANCE METRICS — ALL FROM SCRATCH
# ─────────────────────────────────────────────

def total_return(returns):
    """Compound total return."""
    return float(np.prod(1 + returns) - 1)


def cagr(returns):
    """Compound Annual Growth Rate."""
    n_years = len(returns) / 12
    if n_years <= 0:
        return 0.0
    return float((1 + total_return(returns)) ** (1 / n_years) - 1)


def annualised_vol(returns):
    """Annualised volatility from monthly returns."""
    return float(np.std(returns, ddof=1) * np.sqrt(12))


def sharpe_ratio(returns, rf_annual=RF_ANNUAL):
    """Sharpe Ratio = (CAGR - RF) / Annual Vol."""
    vol = annualised_vol(returns)
    if vol == 0:
        return 0.0
    return float((cagr(returns) - rf_annual) / vol)


def sortino_ratio(returns, rf_annual=RF_ANNUAL):
    """
    Sortino Ratio = (CAGR - RF) / Downside Vol.
    Downside vol = std of negative returns only.
    """
    rf_monthly     = (1 + rf_annual) ** (1/12) - 1
    excess         = returns - rf_monthly
    downside       = excess[excess < 0]
    downside_vol   = float(np.std(downside, ddof=1) * np.sqrt(12)) if len(downside) > 1 else 0
    if downside_vol == 0:
        return 0.0
    return float((cagr(returns) - rf_annual) / downside_vol)


def max_drawdown(returns):
    """Maximum peak-to-trough drawdown from monthly returns."""
    cumulative = np.cumprod(1 + returns)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdowns   = cumulative / rolling_max - 1
    return float(np.min(drawdowns))


def calmar_ratio(returns):
    """Calmar = CAGR / |Max Drawdown|."""
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    return float(cagr(returns) / mdd)


def hit_rate(returns):
    """Percentage of months with positive return."""
    return float(np.mean(returns > 0))


def avg_win_loss(returns):
    """Average gain in up months and average loss in down months."""
    wins   = returns[returns > 0]
    losses = returns[returns < 0]
    avg_win  = float(np.mean(wins))   if len(wins)   > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    return avg_win, avg_loss


def monthly_turnover(weights, universe_tickers):
    """
    Average monthly portfolio turnover.
    Turnover = sum of absolute weight changes / 2.
    """
    turnovers = []
    for i in range(1, len(weights)):
        prev = weights.iloc[i-1]
        curr = weights.iloc[i]
        if prev.abs().sum() == 0 and curr.abs().sum() == 0:
            continue
        diff = (curr - prev).abs().sum() / 2
        turnovers.append(float(diff))
    return float(np.mean(turnovers)) if turnovers else 0.0


def compute_all_metrics(returns, weights, universe_tickers):
    """Assembles the full performance report dict."""
    returns_arr = returns.values
    avg_win, avg_loss = avg_win_loss(returns_arr)

    # Drawdown series for chart
    cum = np.cumprod(1 + returns_arr)
    rolling_max = np.maximum.accumulate(cum)
    dd_series   = (cum / rolling_max - 1).tolist()

    return {
        "total_return":   round(total_return(returns_arr) * 100, 2),
        "cagr":           round(cagr(returns_arr) * 100, 2),
        "annual_vol":     round(annualised_vol(returns_arr) * 100, 2),
        "sharpe":         round(sharpe_ratio(returns_arr), 3),
        "sortino":        round(sortino_ratio(returns_arr), 3),
        "max_drawdown":   round(max_drawdown(returns_arr) * 100, 2),
        "calmar":         round(calmar_ratio(returns_arr), 3),
        "hit_rate":       round(hit_rate(returns_arr) * 100, 1),
        "avg_win":        round(avg_win * 100, 2),
        "avg_loss":       round(avg_loss * 100, 2),
        "turnover":       round(monthly_turnover(weights, universe_tickers) * 100, 1),
        "n_months":       len(returns_arr),
        "drawdown_series": [round(x * 100, 3) for x in dd_series],
    }


# ─────────────────────────────────────────────
# MAIN BACKTEST RUNNER
# ─────────────────────────────────────────────

def run_backtest(conn=None):
    today = datetime.today().strftime("%Y-%m-%d")

    # Check if we already ran today
    if conn:
        cached = conn.execute(
            "SELECT id, results_json FROM momentum_runs WHERE run_date=?", (today,)
        ).fetchone()
        if cached:
            print(f"\n  ✓ Loaded from cache (run_date={today})")
            r = json.loads(cached[1])
            r["run_id"] = cached[0]
            return r

    print("\n=== CostelloeLabs — Momentum Backtest ===")

    # 1. Fetch prices
    prices = fetch_prices(years=YEARS)
    if prices.empty:
        raise ValueError("No price data fetched")

    universe_tickers = [t["ticker"] for t in UNIVERSE if t["ticker"] in prices.columns]
    missing = [t["ticker"] for t in UNIVERSE if t["ticker"] not in prices.columns]
    if missing:
        print(f"  Warning: missing tickers: {missing}")

    # 2. Monthly prices and returns
    monthly_prices, monthly_returns = compute_monthly_returns(prices)

    # 3. Momentum signals
    print("\n  Computing 12-1 month momentum signals...")
    signals = compute_momentum_signal(monthly_prices[universe_tickers + [BENCHMARK]])

    # 4. Portfolio weights
    print("  Building portfolio weights...")
    weights = build_portfolio_weights(signals, universe_tickers)

    # 5. Strategy returns
    print("  Computing strategy returns...")
    strat_returns = compute_strategy_returns(weights, monthly_returns, universe_tickers)

    # 6. Benchmark returns
    bench_returns = monthly_returns[BENCHMARK].dropna()
    bench_aligned = bench_returns.loc[strat_returns.index]

    # 7. Performance metrics
    print("  Computing performance metrics...")
    strat_metrics = compute_all_metrics(strat_returns, weights, universe_tickers)
    bench_metrics = compute_all_metrics(bench_aligned, weights, universe_tickers)

    # 8. Equity curves (indexed to 100)
    strat_curve = (np.cumprod(1 + strat_returns.values) * 100).tolist()
    bench_curve = (np.cumprod(1 + bench_aligned.values) * 100).tolist()
    dates       = [d.strftime("%Y-%m-%d") for d in strat_returns.index]

    # 9. Monthly holdings (last 24 months)
    holdings = compute_portfolio_holdings(signals, signals, universe_tickers)

    # 10. Monthly returns table
    monthly_ret_table = [
        {"date": d.strftime("%Y-%m-%d"),
         "strategy": round(float(strat_returns.loc[d]) * 100, 2),
         "benchmark": round(float(bench_aligned.loc[d]) * 100, 2) if d in bench_aligned.index else None}
        for d in strat_returns.index
    ]

    results = {
        "run_date":       today,
        "universe":       universe_tickers,
        "params": {
            "lookback_months":  LOOKBACK,
            "skip_months":      SKIP_MONTH,
            "long_n":           LONG_N,
            "short_n":          SHORT_N,
            "years":            YEARS,
            "rf_annual":        RF_ANNUAL,
        },
        "strategy":       strat_metrics,
        "benchmark":      bench_metrics,
        "dates":          dates,
        "strategy_curve": [round(x, 2) for x in strat_curve],
        "benchmark_curve":[round(x, 2) for x in bench_curve],
        "monthly_returns":monthly_ret_table[-36:],   # last 3 years
        "holdings":       holdings,
    }

    # Save to DB
    if conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO momentum_runs
                (run_date, params_json, results_json, inserted_at)
            VALUES (?,?,?,?)
        """, (today, json.dumps(results["params"]), json.dumps(results), datetime.now().isoformat()))
        conn.commit()
        run_id = cur.lastrowid
        results["run_id"] = run_id
        print(f"\n  ✓ Saved to DB (id={run_id})")

    return results


def print_results(r):
    s = r["strategy"]
    b = r["benchmark"]
    print(f"\n{'='*55}")
    print(f"  Momentum Strategy vs SPY Benchmark")
    print(f"  Universe: {', '.join(r['universe'])}")
    print(f"  Signal: {r['params']['lookback_months']}-{r['params']['skip_months']} month momentum")
    print(f"  Long top {r['params']['long_n']}, Short bottom {r['params']['short_n']}")
    print(f"{'='*55}")
    print(f"\n  {'Metric':<22} {'Strategy':>12} {'SPY':>12}")
    print(f"  {'-'*22} {'-'*12} {'-'*12}")
    metrics = [
        ("Total Return (%)",  "total_return",  "%"),
        ("CAGR (%)",          "cagr",          "%"),
        ("Annual Vol (%)",    "annual_vol",     "%"),
        ("Sharpe Ratio",      "sharpe",        ""),
        ("Sortino Ratio",     "sortino",       ""),
        ("Max Drawdown (%)",  "max_drawdown",  "%"),
        ("Calmar Ratio",      "calmar",        ""),
        ("Hit Rate (%)",      "hit_rate",      "%"),
        ("Avg Win (%)",       "avg_win",       "%"),
        ("Avg Loss (%)",      "avg_loss",      "%"),
        ("Turnover (%/mo)",   "turnover",      "%"),
    ]
    for label, key, suffix in metrics:
        sv = s.get(key, 0)
        bv = b.get(key, 0)
        print(f"  {label:<22} {sv:>11.2f}{suffix:1} {bv:>11.2f}{suffix:1}")
    print()


if __name__ == "__main__":
    conn = sqlite3.connect(DB_FILE)
    setup_tables(conn)
    results = run_backtest(conn)
    print_results(results)
    conn.close()
    print(f"  Visit http://localhost:5000/momentum\n")
