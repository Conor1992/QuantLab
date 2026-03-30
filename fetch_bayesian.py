"""
fetch_bayesian.py
-----------------
CostelloeLabs — Bayesian ML: Dynamic Sharpe Ratios & Pairs Trading

Models built from scratch:
  1. Bayesian Sharpe ratio estimation via MCMC (Metropolis-Hastings)
  2. Posterior distribution over Sharpe — credible intervals vs point estimate
  3. Regime detection (bull/bear) from posterior mean shifts
  4. Kalman filter for dynamic hedge ratio in pairs trading
  5. Bayesian pairs strategy with uncertainty-scaled position sizing

No PyMC3 — everything hand-rolled in numpy.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import math


STRATEGY_TICKERS = ["SPY", "QQQ", "GLD", "TLT"]
PAIRS = [
    {"id": "spy_qqq", "a": "SPY", "b": "QQQ", "label": "SPY vs QQQ"},
    {"id": "gld_tlt", "a": "GLD", "b": "TLT", "label": "Gold vs Bonds"},
]
YEARS = 5
RF_ANNUAL = 0.045


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

def fetch_prices(years=YEARS):
    all_t = list(set(STRATEGY_TICKERS + ["SPY", "QQQ", "GLD", "TLT"]))
    start = (datetime.today() - timedelta(days=365*years+60)).strftime("%Y-%m-%d")
    prices = {}
    for t in all_t:
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty: continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            prices[t] = df["Close"]
            print(f"    ✓ {t}: {len(df)} days")
        except Exception as e:
            print(f"    ✗ {t}: {e}")
    return pd.DataFrame(prices).dropna(how="all")


# ─────────────────────────────────────────────
# BAYESIAN SHARPE — METROPOLIS-HASTINGS MCMC
# ─────────────────────────────────────────────

def log_likelihood_sharpe(mu, sigma, returns):
    """Log-likelihood: returns ~ N(mu, sigma^2)"""
    if sigma <= 0:
        return -np.inf
    n = len(returns)
    ll = -n * np.log(sigma) - 0.5 * np.sum(((returns - mu) / sigma) ** 2)
    return float(ll)


def log_prior(mu, sigma):
    """
    Weakly informative priors:
      mu    ~ Normal(0, 0.001)   [daily returns near zero]
      sigma ~ HalfNormal(0.02)   [daily vol around 1-2%]
    """
    log_p_mu = -0.5 * (mu / 0.001) ** 2
    if sigma <= 0:
        return -np.inf
    log_p_sigma = -0.5 * (sigma / 0.02) ** 2 - np.log(sigma)
    return float(log_p_mu + log_p_sigma)


def metropolis_hastings(returns, n_iter=4000, burn=1000, seed=42):
    """
    Metropolis-Hastings MCMC for Bayesian Sharpe ratio.

    Samples from posterior p(mu, sigma | data).
    Returns posterior samples of mu, sigma, and Sharpe = mu/sigma * sqrt(252).
    """
    np.random.seed(seed)
    r = returns.values

    # Start from MLE estimates
    mu_curr    = float(np.mean(r))
    sigma_curr = float(np.std(r, ddof=1))

    mu_samples    = np.zeros(n_iter)
    sigma_samples = np.zeros(n_iter)
    accepted = 0

    # Proposal std — tune to ~25% acceptance
    prop_mu    = 0.0002
    prop_sigma = 0.001

    log_post_curr = log_likelihood_sharpe(mu_curr, sigma_curr, r) + log_prior(mu_curr, sigma_curr)

    for i in range(n_iter):
        # Propose
        mu_prop    = mu_curr    + np.random.normal(0, prop_mu)
        sigma_prop = sigma_curr + np.random.normal(0, prop_sigma)

        log_post_prop = log_likelihood_sharpe(mu_prop, sigma_prop, r) + log_prior(mu_prop, sigma_prop)

        # Accept/reject
        log_alpha = log_post_prop - log_post_curr
        if np.log(np.random.uniform()) < log_alpha:
            mu_curr       = mu_prop
            sigma_curr    = sigma_prop
            log_post_curr = log_post_prop
            accepted += 1

        mu_samples[i]    = mu_curr
        sigma_samples[i] = sigma_curr

    # Discard burn-in
    mu_post    = mu_samples[burn:]
    sigma_post = sigma_samples[burn:]
    sharpe_post= mu_post / sigma_post * np.sqrt(252)

    acceptance_rate = accepted / n_iter

    return {
        "mu_post":     mu_post,
        "sigma_post":  sigma_post,
        "sharpe_post": sharpe_post,
        "acceptance":  round(acceptance_rate, 3),
    }


def summarise_posterior(samples, label="Sharpe"):
    """Compute posterior summary statistics."""
    s = samples
    return {
        "mean":   round(float(np.mean(s)), 4),
        "median": round(float(np.median(s)), 4),
        "std":    round(float(np.std(s, ddof=1)), 4),
        "ci_2_5": round(float(np.percentile(s, 2.5)), 4),
        "ci_97_5":round(float(np.percentile(s, 97.5)), 4),
        "ci_10":  round(float(np.percentile(s, 10)), 4),
        "ci_90":  round(float(np.percentile(s, 90)), 4),
        "prob_positive": round(float(np.mean(s > 0)), 4),
        "label":  label,
    }


def make_histogram(samples, n_bins=60):
    """Hand-rolled histogram for posterior plot."""
    mn, mx = float(np.min(samples)), float(np.max(samples))
    bw = (mx - mn) / n_bins
    counts = [0] * n_bins
    for v in samples:
        idx = min(int((v - mn) / bw), n_bins - 1)
        counts[idx] += 1
    centres = [round(mn + (i + 0.5) * bw, 4) for i in range(n_bins)]
    return centres, counts


# ─────────────────────────────────────────────
# ROLLING BAYESIAN SHARPE (WINDOWED)
# ─────────────────────────────────────────────

def rolling_bayesian_sharpe(returns, window=252, step=21, n_iter=1500, burn=300):
    """
    Compute rolling posterior mean Sharpe + 80% credible interval.
    Uses MCMC on each rolling window.
    Step = 21 (monthly) for speed.
    """
    r   = returns.values
    n   = len(r)
    results = {"dates": [], "mean": [], "ci_lo": [], "ci_hi": [], "classical": []}

    for i in range(window, n, step):
        window_r = pd.Series(r[i-window:i])
        try:
            post = metropolis_hastings(window_r, n_iter=n_iter, burn=burn)
            sp   = post["sharpe_post"]
            results["dates"].append(returns.index[i].strftime("%Y-%m-%d"))
            results["mean"].append(round(float(np.mean(sp)), 3))
            results["ci_lo"].append(round(float(np.percentile(sp, 10)), 3))
            results["ci_hi"].append(round(float(np.percentile(sp, 90)), 3))
            # Classical Sharpe for comparison
            mu_c = float(np.mean(window_r))
            s_c  = float(np.std(window_r, ddof=1))
            results["classical"].append(round(mu_c / s_c * np.sqrt(252), 3) if s_c > 0 else 0.0)
        except Exception:
            pass

    return results


# ─────────────────────────────────────────────
# REGIME DETECTION FROM POSTERIOR
# ─────────────────────────────────────────────

def detect_regimes(rolling_sharpe):
    """
    Simple regime: Bull = posterior mean Sharpe > 0.5, Bear < -0.2, else Neutral.
    Returns regime labels and stats.
    """
    regimes = []
    for m in rolling_sharpe["mean"]:
        if m > 0.5:
            regimes.append("bull")
        elif m < -0.2:
            regimes.append("bear")
        else:
            regimes.append("neutral")

    bull_pct    = round(regimes.count("bull")    / len(regimes) * 100, 1) if regimes else 0
    bear_pct    = round(regimes.count("bear")    / len(regimes) * 100, 1) if regimes else 0
    neutral_pct = round(regimes.count("neutral") / len(regimes) * 100, 1) if regimes else 0

    return {
        "regimes":    regimes,
        "bull_pct":   bull_pct,
        "bear_pct":   bear_pct,
        "neutral_pct":neutral_pct,
    }


# ─────────────────────────────────────────────
# KALMAN FILTER HEDGE RATIO (reused logic)
# ─────────────────────────────────────────────

def kalman_hedge(prices_a, prices_b, delta=1e-5):
    log_a = np.log(prices_a.values)
    log_b = np.log(prices_b.values)
    n     = len(log_a)
    Vw    = delta / (1 - delta) * np.eye(2)
    Ve    = 1.0
    theta = np.zeros(2)
    P     = np.eye(2)
    betas = np.zeros(n)
    for t in range(n):
        x   = np.array([1.0, log_b[t]])
        P   = P + Vw
        S   = float(x @ P @ x) + Ve
        K   = P @ x / S
        theta = theta + K * (log_a[t] - float(x @ theta))
        P   = P - np.outer(K, x) @ P
        betas[t] = theta[1]
    step = max(1, n // 300)
    return {
        "betas":        betas.tolist(),
        "betas_ds":     betas[::step].tolist(),
        "dates_ds":     prices_a.index[::step].strftime("%Y-%m-%d").tolist(),
        "current_beta": round(float(betas[-1]), 4),
    }


# ─────────────────────────────────────────────
# BAYESIAN PAIRS STRATEGY
# ─────────────────────────────────────────────

def bayesian_pairs_strategy(prices_a, prices_b, betas, window=60, entry_z=2.0, exit_z=0.5, n_iter=800, burn=200):
    """
    Z-score mean reversion with Bayesian uncertainty-scaled position sizing.

    Standard strategy: position = sign(z) when |z| > entry threshold.
    Bayesian enhancement: scale position by P(spread will revert) from posterior.
    
    P(revert) = P(mu_spread < 0 | current z > 0) estimated from MCMC on spread returns.
    """
    log_a  = np.log(prices_a.values)
    log_b  = np.log(prices_b.values)
    betas_arr = np.array(betas)
    n      = len(log_a)

    # Reconstruct alpha from mean of log_a - beta * log_b
    spread = log_a - betas_arr * log_b
    spread_ret = np.diff(spread)

    z      = np.full(n, np.nan)
    pos_fixed = np.zeros(n)
    pos_bayes = np.zeros(n)
    pos_f  = 0
    pos_b  = 0

    prob_revert_series = np.full(n, np.nan)

    for i in range(window, n):
        w     = spread[i-window:i]
        mu_w, sd_w = np.mean(w), np.std(w, ddof=1)
        if sd_w == 0:
            continue
        z[i]  = (spread[i] - mu_w) / sd_w

        # Fixed strategy
        if pos_f == 0:
            if z[i] < -entry_z: pos_f =  1
            elif z[i] > entry_z: pos_f = -1
        elif pos_f == 1  and z[i] > -exit_z: pos_f = 0
        elif pos_f == -1 and z[i] < exit_z:  pos_f = 0
        pos_fixed[i] = pos_f

        # Bayesian strategy — estimate P(spread reverts) from posterior on spread returns
        # Run lightweight MCMC every 10 steps for speed
        if i % 10 == 0 and len(spread_ret[i-window:i]) > 20:
            sr = pd.Series(spread_ret[i-window:i])
            try:
                post = metropolis_hastings(sr, n_iter=n_iter, burn=burn, seed=i)
                mu_s = post["mu_post"]
                if z[i] > entry_z:
                    prob_rev = float(np.mean(mu_s < 0))  # P(spread will fall)
                elif z[i] < -entry_z:
                    prob_rev = float(np.mean(mu_s > 0))  # P(spread will rise)
                else:
                    prob_rev = 0.5
                prob_revert_series[i] = round(prob_rev, 3)
            except Exception:
                prob_rev = 0.5
        else:
            prob_rev = prob_revert_series[max(0, i-10):i]
            prob_rev = float(np.nanmean(prob_rev)) if len(prob_rev) > 0 else 0.5

        # Bayesian position: scale by 2*(P - 0.5) so P=1 → full, P=0.5 → flat, P=0 → reverse
        scale = max(0, 2 * (prob_rev - 0.5))
        if z[i] < -entry_z:
            pos_b =  scale
        elif z[i] > entry_z:
            pos_b = -scale
        elif abs(z[i]) < exit_z:
            pos_b = 0
        pos_bayes[i] = pos_b

    # P&L
    eq_fixed = np.cumprod(1 + pos_fixed[:-1] * spread_ret)
    eq_bayes = np.cumprod(1 + pos_bayes[:-1] * spread_ret)

    def sharpe(pnl):
        r = np.diff(pnl) if len(pnl) > 1 else pnl
        return float(np.mean(r) / np.std(r) * np.sqrt(252)) if np.std(r) > 0 else 0

    step = max(1, n // 300)
    return {
        "dates":       prices_a.index[::step].strftime("%Y-%m-%d").tolist(),
        "z_score":     [float(x) if not np.isnan(x) else None for x in z[::step]],
        "pos_fixed":   pos_fixed[::step].tolist(),
        "pos_bayes":   pos_bayes[::step].tolist(),
        "equity_fixed":eq_fixed[::step].tolist() if len(eq_fixed) > 0 else [],
        "equity_bayes":eq_bayes[::step].tolist() if len(eq_bayes) > 0 else [],
        "equity_dates":prices_a.index[:-1][::step].strftime("%Y-%m-%d").tolist(),
        "prob_revert": [float(x) if not np.isnan(x) else None for x in prob_revert_series[::step]],
        "ret_fixed":   round(float(eq_fixed[-1] - 1) * 100, 2) if len(eq_fixed) > 0 else 0,
        "ret_bayes":   round(float(eq_bayes[-1] - 1) * 100, 2) if len(eq_bayes) > 0 else 0,
        "sharpe_fixed":round(sharpe(eq_fixed), 3),
        "sharpe_bayes":round(sharpe(eq_bayes), 3),
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_bayesian(ticker="SPY", pair_id="spy_qqq"):
    print(f"\n=== Bayesian ML: Sharpe Ratio & Pairs Trading ===")
    pair = next((p for p in PAIRS if p["id"] == pair_id), PAIRS[0])

    # Fetch data
    needed = list(set([ticker, pair["a"], pair["b"]]))
    prices = fetch_prices()

    # Align
    pv = prices[ticker].dropna()
    pa = prices[pair["a"]].dropna()
    pb = prices[pair["b"]].dropna()
    common = pv.index.intersection(pa.index).intersection(pb.index)
    pv, pa, pb = pv.loc[common], pa.loc[common], pb.loc[common]

    daily_ret = np.log(pv / pv.shift(1)).dropna()

    # 1. Full-sample Bayesian Sharpe
    print("\n  [1/4] Running MCMC for Bayesian Sharpe...")
    post_full = metropolis_hastings(daily_ret, n_iter=5000, burn=1000)
    sharpe_summary = summarise_posterior(post_full["sharpe_post"], ticker)
    mu_summary     = summarise_posterior(post_full["mu_post"] * 252, "Annual Return")
    sigma_summary  = summarise_posterior(post_full["sigma_post"] * np.sqrt(252), "Annual Vol")

    # Histogram for posterior plot
    s_bins, s_counts = make_histogram(post_full["sharpe_post"])

    # Classical comparison
    mu_c = float(np.mean(daily_ret)) * 252
    sig_c= float(np.std(daily_ret, ddof=1)) * np.sqrt(252)
    sharpe_classical = round(mu_c / sig_c, 3) if sig_c > 0 else 0

    # 2. Rolling Bayesian Sharpe
    print("  [2/4] Rolling Bayesian Sharpe (this takes a minute)...")
    rolling = rolling_bayesian_sharpe(daily_ret, window=252, step=21, n_iter=1500, burn=300)
    regimes = detect_regimes(rolling)

    # 3. Kalman hedge ratio
    print("  [3/4] Kalman filter hedge ratio...")
    kalman = kalman_hedge(pa, pb)

    # 4. Bayesian pairs strategy
    print("  [4/4] Bayesian pairs strategy...")
    pairs_result = bayesian_pairs_strategy(pa, pb, kalman["betas"])

    print(f"\n  Sharpe (classical): {sharpe_classical}")
    print(f"  Sharpe (Bayesian posterior mean): {sharpe_summary['mean']}")
    print(f"  Sharpe 80% CI: [{sharpe_summary['ci_10']}, {sharpe_summary['ci_90']}]")
    print(f"  P(Sharpe > 0): {sharpe_summary['prob_positive']*100:.1f}%")
    print(f"  Pairs — Fixed Sharpe: {pairs_result['sharpe_fixed']}, Bayesian Sharpe: {pairs_result['sharpe_bayes']}")

    return {
        "ticker":            ticker,
        "pair":              pair,
        "run_date":          datetime.today().strftime("%Y-%m-%d"),
        "sharpe_summary":    sharpe_summary,
        "mu_summary":        mu_summary,
        "sigma_summary":     sigma_summary,
        "sharpe_classical":  sharpe_classical,
        "acceptance_rate":   post_full["acceptance"],
        "posterior_hist":    {"bins": s_bins, "counts": s_counts},
        "rolling_sharpe":    rolling,
        "regimes":           regimes,
        "kalman":            kalman,
        "pairs":             pairs_result,
    }


def sanitise(obj):
    import math
    if isinstance(obj, dict):  return {k: sanitise(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [sanitise(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj): return None
        return obj
    return obj


if __name__ == "__main__":
    result = run_bayesian("SPY", "spy_qqq")
    print("\n  ✓ Done. Visit http://localhost:5000/bayesian-ml\n")
