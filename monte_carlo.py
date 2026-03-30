"""
monte_carlo.py
--------------
CostelloeLabs — Monte Carlo Simulator

Built entirely from scratch. No scipy montecarlo, no quantlib.
Standard library random numbers only (numpy for speed).

Models:
  GBM         : dS = μS dt + σS dW   (Geometric Brownian Motion)
  Merton Jump : GBM + Poisson jumps  (crash risk, fat tails)

Outputs:
  1. Path simulation    : N paths over T years
  2. Terminal distribution : histogram of final prices
  3. Option pricing     : European call/put vs Black-Scholes closed form
  4. VaR / CVaR         : portfolio loss at confidence levels

All maths done in numpy with no shortcut libraries.
"""

import numpy as np
import json
import math
import yfinance as yf
from datetime import datetime, timedelta


# ─────────────────────────────────────────────
# PARAMETER ESTIMATION FROM REAL DATA
# ─────────────────────────────────────────────

def estimate_params(ticker, years=2):
    """
    Estimates annualised drift (mu) and volatility (sigma)
    from historical daily returns using yfinance.

    Returns:
        S0    : current price
        mu    : annualised drift (historical mean return)
        sigma : annualised volatility (historical std of log returns)
        ticker_info : dict with company name etc.
    """
    start = (datetime.today() - timedelta(days=365*years+30)).strftime("%Y-%m-%d")
    df    = yf.download(ticker, start=start, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data for {ticker}")

    if hasattr(df.columns, "droplevel"):
        df.columns = df.columns.droplevel(1) if isinstance(df.columns, object.__class__) else df.columns
    if isinstance(df.columns, object.__class__) and hasattr(df.columns[0], '__len__'):
        try: df.columns = df.columns.droplevel(1)
        except: pass

    prices      = df["Close"].dropna()
    S0          = float(prices.iloc[-1])
    log_returns = np.log(prices / prices.shift(1)).dropna().values

    # Annualised params
    mu_daily    = float(np.mean(log_returns))
    sigma_daily = float(np.std(log_returns, ddof=1))
    mu          = mu_daily * 252
    sigma       = sigma_daily * np.sqrt(252)

    # Company info
    try:
        info    = yf.Ticker(ticker).info
        name    = info.get("longName", ticker)
        sector  = info.get("sector", "")
    except Exception:
        name, sector = ticker, ""

    return {
        "ticker":       ticker.upper(),
        "name":         name,
        "sector":       sector,
        "S0":           round(S0, 4),
        "mu":           round(mu, 6),
        "sigma":        round(sigma, 6),
        "mu_pct":       round(mu * 100, 2),
        "sigma_pct":    round(sigma * 100, 2),
        "n_obs":        len(log_returns),
        "data_years":   years,
    }


# ─────────────────────────────────────────────
# GBM SIMULATION — FROM SCRATCH
# ─────────────────────────────────────────────

def simulate_gbm(S0, mu, sigma, T, n_paths, n_steps, seed=42):
    """
    Geometric Brownian Motion simulation.

    Exact discrete solution:
      S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    where Z ~ N(0,1)

    Returns:
      paths : (n_paths, n_steps+1) array of price paths
    """
    np.random.seed(seed)
    dt      = T / n_steps
    drift   = (mu - 0.5 * sigma**2) * dt
    diffuse = sigma * math.sqrt(dt)

    # Standard normals: shape (n_paths, n_steps)
    Z       = np.random.standard_normal((n_paths, n_steps))

    # Log returns at each step
    log_ret = drift + diffuse * Z

    # Cumulative sum of log returns → prices
    log_paths        = np.cumsum(log_ret, axis=1)
    paths            = np.zeros((n_paths, n_steps + 1))
    paths[:, 0]      = S0
    paths[:, 1:]     = S0 * np.exp(log_paths)

    return paths


# ─────────────────────────────────────────────
# MERTON JUMP DIFFUSION — FROM SCRATCH
# ─────────────────────────────────────────────

def simulate_merton(S0, mu, sigma, T, n_paths, n_steps,
                    lambda_j=0.75, mu_j=-0.10, sigma_j=0.15, seed=42):
    """
    Merton (1976) Jump Diffusion model.

    dS = (mu - lambda*kappa) S dt + sigma S dW + S dJ

    where:
      lambda_j : Poisson jump intensity (avg jumps per year, e.g. 0.75)
      mu_j     : mean log jump size (e.g. -0.10 = -10% average jump)
      sigma_j  : std of log jump size (e.g. 0.15)
      kappa    = E[e^J - 1] = exp(mu_j + 0.5*sigma_j^2) - 1 (compensator)

    Each step:
      1. GBM component  : same as above but drift adjusted by -lambda*kappa
      2. Jump component : Poisson number of jumps, each of random size
    """
    np.random.seed(seed)
    dt     = T / n_steps
    kappa  = math.exp(mu_j + 0.5 * sigma_j**2) - 1   # expected jump size - 1
    drift  = (mu - lambda_j * kappa - 0.5 * sigma**2) * dt
    diffuse= sigma * math.sqrt(dt)

    # GBM component
    Z      = np.random.standard_normal((n_paths, n_steps))
    gbm    = drift + diffuse * Z

    # Jump component: Poisson arrivals
    n_jumps = np.random.poisson(lambda_j * dt, (n_paths, n_steps))
    # Jump sizes: for each path/step, sum of n_jumps normal draws
    # Vectorised: compute jump magnitudes
    jump_sizes = np.zeros((n_paths, n_steps))
    for i in range(n_paths):
        for step in range(n_steps):
            nj = n_jumps[i, step]
            if nj > 0:
                j_draws = np.random.normal(mu_j, sigma_j, nj)
                jump_sizes[i, step] = np.sum(j_draws)

    log_ret  = gbm + jump_sizes
    log_paths= np.cumsum(log_ret, axis=1)
    paths    = np.zeros((n_paths, n_steps + 1))
    paths[:, 0]  = S0
    paths[:, 1:] = S0 * np.exp(log_paths)

    return paths


def simulate_merton_fast(S0, mu, sigma, T, n_paths, n_steps,
                          lambda_j=0.75, mu_j=-0.10, sigma_j=0.15, seed=42):
    """
    Vectorised Merton simulation — much faster for large n_paths.
    Approximation: pre-compute expected jumps, use Poisson approx.
    """
    np.random.seed(seed)
    dt     = T / n_steps
    kappa  = math.exp(mu_j + 0.5 * sigma_j**2) - 1
    drift  = (mu - lambda_j * kappa - 0.5 * sigma**2) * dt
    diffuse= sigma * math.sqrt(dt)

    Z       = np.random.standard_normal((n_paths, n_steps))
    gbm     = drift + diffuse * Z

    # Vectorised jumps: expected number per step is lambda*dt
    # Draw Poisson counts then scale by normal jump sizes
    jump_counts = np.random.poisson(lambda_j * dt, (n_paths, n_steps))
    jump_normal = np.random.normal(mu_j, sigma_j, (n_paths, n_steps))
    # Simple approx: multiply count by single drawn jump
    jump_sizes  = jump_counts * jump_normal

    log_ret  = gbm + jump_sizes
    log_paths= np.cumsum(log_ret, axis=1)
    paths    = np.zeros((n_paths, n_steps + 1))
    paths[:, 0]  = S0
    paths[:, 1:] = S0 * np.exp(log_paths)
    return paths


# ─────────────────────────────────────────────
# OPTION PRICING — FROM SCRATCH
# ─────────────────────────────────────────────

def black_scholes(S, K, T, r, sigma, option_type="call"):
    """
    Black-Scholes closed-form option price.
    Uses hand-rolled normal CDF approximation (Abramowitz & Stegun).
    """
    if T <= 0 or sigma <= 0:
        if option_type == "call": return max(0, S - K * math.exp(-r*T))
        else:                     return max(0, K * math.exp(-r*T) - S)

    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    def norm_cdf(x):
        """Hand-rolled standard normal CDF."""
        t = 1.0 / (1.0 + 0.2316419 * abs(x))
        poly = t*(0.319381530 + t*(-0.356563782 + t*(1.781477937
               + t*(-1.821255978 + t*1.330274429))))
        cdf = 1.0 - (1.0/math.sqrt(2*math.pi)) * math.exp(-0.5*x**2) * poly
        return cdf if x >= 0 else 1.0 - cdf

    N1, N2 = norm_cdf(d1), norm_cdf(d2)

    if option_type == "call":
        return S * N1 - K * math.exp(-r*T) * N2
    else:
        return K * math.exp(-r*T) * (1 - N2) - S * (1 - N1)


def price_option_mc(paths, K, T, r, option_type="call"):
    """
    Monte Carlo option pricing from simulated paths.
    Takes terminal prices, computes discounted expected payoff.
    """
    terminal = paths[:, -1]
    if option_type == "call":
        payoffs = np.maximum(terminal - K, 0)
    else:
        payoffs = np.maximum(K - terminal, 0)
    price    = math.exp(-r * T) * float(np.mean(payoffs))
    std_err  = float(np.std(payoffs, ddof=1) / math.sqrt(len(payoffs)))
    return price, std_err


# ─────────────────────────────────────────────
# VAR / CVAR — FROM SCRATCH
# ─────────────────────────────────────────────

def compute_var_cvar(paths, initial_value, confidence_levels=(0.95, 0.99)):
    """
    Computes Value at Risk and Conditional Value at Risk (Expected Shortfall)
    from simulated terminal prices.

    VaR(α)  = loss not exceeded with probability α
    CVaR(α) = expected loss given loss > VaR(α)

    Returns dict of {level: {var, cvar, var_pct, cvar_pct}}
    """
    terminal      = paths[:, -1]
    returns       = terminal / initial_value - 1   # simple returns
    losses        = -returns                        # losses (positive = loss)
    losses_sorted = np.sort(losses)

    results = {}
    for conf in confidence_levels:
        idx  = int(math.floor((1 - conf) * len(losses_sorted)))
        var  = float(losses_sorted[-(idx+1)])       # VaR
        # CVaR = mean of worst (1-conf)% losses
        tail = losses_sorted[-(idx+1):]
        cvar = float(np.mean(tail))
        results[str(conf)] = {
            "var":      round(var * 100, 2),
            "cvar":     round(cvar * 100, 2),
            "var_abs":  round(var * initial_value, 2),
            "cvar_abs": round(cvar * initial_value, 2),
        }
    return results


# ─────────────────────────────────────────────
# DISTRIBUTION STATS — FROM SCRATCH
# ─────────────────────────────────────────────

def distribution_stats(terminal_prices, S0, initial_portfolio=10000):
    """
    Full descriptive statistics on the terminal price distribution.
    """
    p = terminal_prices
    returns = p / S0 - 1

    pct = lambda q: float(np.percentile(p, q))

    return {
        "mean":       round(float(np.mean(p)), 2),
        "median":     round(float(np.median(p)), 2),
        "std":        round(float(np.std(p, ddof=1)), 2),
        "skewness":   round(float(_skewness(p)), 4),
        "kurtosis":   round(float(_kurtosis(p)), 4),
        "p5":         round(pct(5), 2),
        "p25":        round(pct(25), 2),
        "p75":        round(pct(75), 2),
        "p95":        round(pct(95), 2),
        "prob_loss":  round(float(np.mean(p < S0)) * 100, 1),
        "prob_2x":    round(float(np.mean(p > 2*S0)) * 100, 1),
        "mean_return":round(float(np.mean(returns)) * 100, 2),
        "portfolio_mean":   round(float(np.mean(returns)) * initial_portfolio + initial_portfolio, 0),
        "portfolio_p5":     round(float(np.percentile(returns, 5)) * initial_portfolio + initial_portfolio, 0),
        "portfolio_p95":    round(float(np.percentile(returns, 95)) * initial_portfolio + initial_portfolio, 0),
    }

def _skewness(x):
    n  = len(x); m = np.mean(x); s = np.std(x, ddof=1)
    if s == 0: return 0
    return (n/((n-1)*(n-2))) * np.sum(((x-m)/s)**3)

def _kurtosis(x):
    n  = len(x); m = np.mean(x); s = np.std(x, ddof=1)
    if s == 0: return 0
    return (n*(n+1)/((n-1)*(n-2)*(n-3))) * np.sum(((x-m)/s)**4) - 3*(n-1)**2/((n-2)*(n-3))


# ─────────────────────────────────────────────
# HISTOGRAM BINS — FROM SCRATCH
# ─────────────────────────────────────────────

def make_histogram(values, n_bins=50):
    """Hand-rolled histogram. Returns bin edges and counts."""
    mn, mx = float(np.min(values)), float(np.max(values))
    bin_width = (mx - mn) / n_bins
    bins  = [mn + i * bin_width for i in range(n_bins + 1)]
    counts = [0] * n_bins
    for v in values:
        idx = min(int((v - mn) / bin_width), n_bins - 1)
        counts[idx] += 1
    bin_centres = [round((bins[i] + bins[i+1]) / 2, 4) for i in range(n_bins)]
    return bin_centres, counts, round(bin_width, 4)


# ─────────────────────────────────────────────
# MAIN SIMULATION RUNNER
# ─────────────────────────────────────────────

def run_simulation(
    ticker=None,
    S0=None, mu=None, sigma=None,
    T=1.0,
    n_paths=5000,
    n_steps=252,
    K=None,           # option strike (if None, use ATM)
    r=0.05,           # risk-free rate
    option_type="call",
    initial_portfolio=10000,
    lambda_j=0.75,    # Merton: jump intensity
    mu_j=-0.10,       # Merton: mean jump size
    sigma_j=0.15,     # Merton: jump size vol
):
    """
    Full simulation pipeline. Returns all results as a JSON-serialisable dict.
    """
    # ── Estimate params from real data if ticker provided ──
    params_info = None
    if ticker:
        params_info = estimate_params(ticker, years=2)
        if S0    is None: S0    = params_info["S0"]
        if mu    is None: mu    = params_info["mu"]
        if sigma is None: sigma = params_info["sigma"]

    if S0 is None or mu is None or sigma is None:
        raise ValueError("Provide ticker OR (S0, mu, sigma)")

    S0    = float(S0)
    mu    = float(mu)
    sigma = float(sigma)
    T     = float(T)
    K     = float(K) if K else S0   # ATM by default

    print(f"\n  Simulating {n_paths:,} paths over {T:.1f} years...")
    print(f"  S0={S0:.2f}  mu={mu*100:.1f}%  sigma={sigma*100:.1f}%  K={K:.2f}")

    # ── GBM simulation ──
    print("  Running GBM...")
    gbm_paths = simulate_gbm(S0, mu, sigma, T, n_paths, n_steps, seed=42)

    # ── Merton simulation ──
    print("  Running Merton Jump Diffusion...")
    merton_paths = simulate_merton_fast(S0, mu, sigma, T, n_paths, n_steps,
                                         lambda_j, mu_j, sigma_j, seed=42)

    # ── Sample paths for visualisation (first 200) ──
    sample_n    = min(200, n_paths)
    time_axis   = [round(i * T / n_steps, 4) for i in range(n_steps + 1)]

    # Subsample steps for chart (max 100 points)
    step_stride = max(1, n_steps // 100)
    time_sample = time_axis[::step_stride]
    gbm_sample  = gbm_paths[:sample_n, ::step_stride].tolist()
    mrt_sample  = merton_paths[:sample_n, ::step_stride].tolist()

    # ── Distribution stats ──
    gbm_terminal    = gbm_paths[:, -1]
    merton_terminal = merton_paths[:, -1]

    gbm_stats    = distribution_stats(gbm_terminal, S0, initial_portfolio)
    merton_stats = distribution_stats(merton_terminal, S0, initial_portfolio)

    # ── Histograms ──
    gbm_bins, gbm_counts, _    = make_histogram(gbm_terminal.tolist(), 60)
    merton_bins, merton_counts, _ = make_histogram(merton_terminal.tolist(), 60)

    # ── Option pricing ──
    gbm_call_mc,    gbm_call_se    = price_option_mc(gbm_paths,    K, T, r, "call")
    gbm_put_mc,     gbm_put_se     = price_option_mc(gbm_paths,    K, T, r, "put")
    merton_call_mc, merton_call_se = price_option_mc(merton_paths, K, T, r, "call")
    merton_put_mc,  merton_put_se  = price_option_mc(merton_paths, K, T, r, "put")
    bs_call = black_scholes(S0, K, T, r, sigma, "call")
    bs_put  = black_scholes(S0, K, T, r, sigma, "put")

    # ── VaR / CVaR ──
    gbm_var    = compute_var_cvar(gbm_paths,    initial_portfolio)
    merton_var = compute_var_cvar(merton_paths, initial_portfolio)

    result = {
        "ticker":           ticker.upper() if ticker else "CUSTOM",
        "params_info":      params_info,
        "params": {
            "S0": S0, "mu": round(mu*100,2), "sigma": round(sigma*100,2),
            "T": T, "K": K, "r": r*100, "n_paths": n_paths,
            "lambda_j": lambda_j, "mu_j": round(mu_j*100,1),
            "sigma_j": round(sigma_j*100,1),
        },
        "time_axis":        time_sample,
        "gbm_paths":        gbm_sample,
        "merton_paths":     mrt_sample,
        "gbm_stats":        gbm_stats,
        "merton_stats":     merton_stats,
        "gbm_histogram":    {"bins": gbm_bins,    "counts": gbm_counts},
        "merton_histogram": {"bins": merton_bins, "counts": merton_counts},
        "options": {
            "K": K, "T": T, "r": r*100,
            "bs_call":         round(bs_call, 4),
            "bs_put":          round(bs_put, 4),
            "gbm_call_mc":     round(gbm_call_mc, 4),
            "gbm_put_mc":      round(gbm_put_mc, 4),
            "gbm_call_se":     round(gbm_call_se, 4),
            "merton_call_mc":  round(merton_call_mc, 4),
            "merton_put_mc":   round(merton_put_mc, 4),
            "merton_call_se":  round(merton_call_se, 4),
        },
        "var": {
            "gbm":    gbm_var,
            "merton": merton_var,
        },
        "initial_portfolio": initial_portfolio,
        "run_timestamp": datetime.now().isoformat(),
    }

    print(f"\n  ── Results ──────────────────────────────")
    print(f"  GBM    terminal mean: ${gbm_stats['mean']:.2f}  p5: ${gbm_stats['p5']:.2f}  p95: ${gbm_stats['p95']:.2f}")
    print(f"  Merton terminal mean: ${merton_stats['mean']:.2f}  p5: ${merton_stats['p5']:.2f}  p95: ${merton_stats['p95']:.2f}")
    print(f"  BS call: ${bs_call:.4f}  GBM MC call: ${gbm_call_mc:.4f}  Merton MC call: ${merton_call_mc:.4f}")
    print(f"  GBM VaR 95%: {gbm_var['0.95']['var']:.1f}%  Merton VaR 95%: {merton_var['0.95']['var']:.1f}%")

    return result


if __name__ == "__main__":
    result = run_simulation(ticker="SPY", T=1.0, n_paths=5000)
    print("\n  ✓ Done. Visit http://localhost:5000/monte-carlo")
