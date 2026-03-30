"""
fetch_timeseries.py
-------------------
CostelloeLabs — Time Series Models for Volatility Forecasting & Statistical Arbitrage

Models (all from scratch, no statsmodels shortcuts for the maths):
  1. GARCH(1,1)   — conditional volatility forecasting
  2. HAR-RV       — Heterogeneous Autoregressive Realised Volatility
  3. ARIMA(1,1,1) — returns/price modelling
  4. Engle-Granger cointegration test
  5. Kalman filter dynamic hedge ratio
  6. Z-score mean reversion with entry/exit signals

Fixed pairs: GLD/SLV, XLE/XOM, SPY/QQQ
"""

import json
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


PAIRS = [
    {"id": "gld_slv", "a": "GLD", "b": "SLV", "label": "Gold vs Silver",
     "rationale": "Both precious metals driven by inflation expectations and USD. Structurally cointegrated."},
    {"id": "xle_xom", "a": "XLE", "b": "XOM", "label": "Energy ETF vs ExxonMobil",
     "rationale": "XOM is XLE's largest holding (~25%). Their prices are tightly linked."},
    {"id": "spy_qqq", "a": "SPY", "b": "QQQ", "label": "S&P 500 vs Nasdaq",
     "rationale": "Both broad US equity indices. Tech-heavy overlap but different sector weights."},
]

VOL_TICKER  = "SPY"
YEARS_DATA  = 5
ENTRY_Z     = 2.0    # z-score threshold to enter trade
EXIT_Z      = 0.5    # z-score threshold to exit trade


# ─────────────────────────────────────────────
# DATA FETCH
# ─────────────────────────────────────────────

def fetch_prices(tickers, years=YEARS_DATA):
    start = (datetime.today() - timedelta(days=365*years + 60)).strftime("%Y-%m-%d")
    all_tickers = list(set(tickers + [VOL_TICKER]))
    print(f"  Fetching {len(all_tickers)} tickers...")
    prices = {}
    for t in all_tickers:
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
# REALISED VOLATILITY
# ─────────────────────────────────────────────

def realised_vol(log_returns, window=21):
    """Rolling annualised realised volatility."""
    rv = pd.Series(index=log_returns.index, dtype=float)
    for i in range(window, len(log_returns)):
        w = log_returns.iloc[i-window:i].values
        rv.iloc[i] = float(np.std(w, ddof=1) * np.sqrt(252))
    return rv.dropna()


# ─────────────────────────────────────────────
# GARCH(1,1) — FROM SCRATCH
# ─────────────────────────────────────────────

def garch_fit(returns, omega_init=1e-6, alpha_init=0.1, beta_init=0.85, max_iter=200):
    """
    GARCH(1,1): sigma2_t = omega + alpha*e2_{t-1} + beta*sigma2_{t-1}
    Fit via gradient-free hill climbing (coordinate ascent on log-likelihood).
    Returns (omega, alpha, beta, sigma2_series)
    """
    r = returns.values
    n = len(r)

    def log_likelihood(omega, alpha, beta):
        if omega <= 0 or alpha <= 0 or beta <= 0 or alpha + beta >= 1:
            return -1e10
        sigma2 = np.zeros(n)
        sigma2[0] = float(np.var(r))
        for t in range(1, n):
            sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
            if sigma2[t] <= 0:
                return -1e10
        ll = -0.5 * np.sum(np.log(sigma2) + r**2 / sigma2)
        return float(ll)

    omega, alpha, beta = omega_init, alpha_init, beta_init
    best_ll = log_likelihood(omega, alpha, beta)
    step = 0.01

    for _ in range(max_iter):
        improved = False
        for param in ['omega', 'alpha', 'beta']:
            for sign in [1, -1]:
                if param == 'omega':
                    trial = (omega + sign * step * omega, alpha, beta)
                elif param == 'alpha':
                    trial = (omega, alpha + sign * step, beta)
                else:
                    trial = (omega, alpha, beta + sign * step)
                ll = log_likelihood(*trial)
                if ll > best_ll:
                    omega, alpha, beta = trial
                    best_ll = ll
                    improved = True
        if not improved:
            step *= 0.5
        if step < 1e-8:
            break

    # Compute fitted sigma2 series
    sigma2 = np.zeros(n)
    sigma2[0] = float(np.var(r))
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
        if sigma2[t] <= 0:
            sigma2[t] = sigma2[t-1]

    return omega, alpha, beta, sigma2


def garch_forecast(omega, alpha, beta, last_sigma2, last_return, h=21):
    """
    Multi-step GARCH forecast.
    E[sigma2_{t+h}] = omega/(1-alpha-beta) + (alpha+beta)^h * (sigma2_t - omega/(1-alpha-beta))
    Returns h-step forecast of annualised vol.
    """
    persistence = alpha + beta
    long_run    = omega / (1 - persistence) if persistence < 1 else omega / 0.01
    forecasts   = []
    sigma2      = last_sigma2
    e2          = last_return ** 2
    for i in range(h):
        sigma2 = omega + alpha * e2 + beta * sigma2
        e2     = sigma2   # E[e2] = sigma2 under GARCH
        forecasts.append(float(np.sqrt(sigma2 * 252) * 100))
    return forecasts


# ─────────────────────────────────────────────
# HAR-RV — FROM SCRATCH
# ─────────────────────────────────────────────

def har_rv_fit(rv_series):
    """
    HAR-RV: RV_t = c + beta_d * RV_{t-1} + beta_w * RV_{t-5}^(w) + beta_m * RV_{t-22}^(m) + e
    where RV^(w) = (1/5)*sum(RV_{t-1}..RV_{t-5})
          RV^(m) = (1/22)*sum(RV_{t-1}..RV_{t-22})

    OLS via numpy. Returns (c, beta_d, beta_w, beta_m, fitted, residuals)
    """
    rv = rv_series.values
    n  = len(rv)

    # Need at least 23 lags
    start = 22
    y     = rv[start:]
    X     = np.column_stack([
        np.ones(n - start),           # intercept
        rv[start-1:n-1],              # daily lag
        np.array([np.mean(rv[i-5:i]) for i in range(start, n)]),   # weekly (5d)
        np.array([np.mean(rv[i-22:i]) for i in range(start, n)]),  # monthly (22d)
    ])

    # OLS: beta = (X'X)^-1 X'y
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted   = X @ coeffs
    residuals= y - fitted

    return {
        "c":       round(float(coeffs[0]), 8),
        "beta_d":  round(float(coeffs[1]), 6),
        "beta_w":  round(float(coeffs[2]), 6),
        "beta_m":  round(float(coeffs[3]), 6),
        "fitted":  fitted.tolist(),
        "actual":  y.tolist(),
        "residuals": residuals.tolist(),
        "dates":   rv_series.index[start:].strftime("%Y-%m-%d").tolist(),
        "r_squared": round(float(1 - np.var(residuals) / np.var(y)), 4),
    }


def har_rv_forecast(params, rv_last_d, rv_last_w, rv_last_m, h=21):
    """Multi-step HAR-RV forecast (iterative)."""
    c, bd, bw, bm = params["c"], params["beta_d"], params["beta_w"], params["beta_m"]
    history = [rv_last_d]
    forecasts = []
    for _ in range(h):
        rv_d = history[-1]
        rv_w = np.mean(history[-5:])  if len(history) >= 5  else rv_d
        rv_m = np.mean(history[-22:]) if len(history) >= 22 else rv_d
        next_rv = c + bd * rv_d + bw * rv_w + bm * rv_m
        next_rv = max(next_rv, 0)
        forecasts.append(float(next_rv * 100))
        history.append(next_rv)
    return forecasts


# ─────────────────────────────────────────────
# ARIMA(1,1,1) — FROM SCRATCH
# ─────────────────────────────────────────────

def arima_fit(prices, p=1, d=1, q=1):
    """
    Simple ARIMA(1,1,1) fitted on log prices.
    AR(1): y_t = c + phi*y_{t-1} + theta*e_{t-1} + e_t
    where y_t = diff(log(prices))

    Fitted via moment matching (Yule-Walker for AR, then residuals for MA).
    Returns summary stats + fitted series.
    """
    log_p = np.log(prices.values)
    dy    = np.diff(log_p)   # first difference (d=1)
    n     = len(dy)

    # AR(1) via OLS on differenced series
    y  = dy[1:]
    X  = np.column_stack([np.ones(n-1), dy[:-1]])
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    c, phi = float(coeffs[0]), float(coeffs[1])

    # Residuals for MA term
    fitted_ar = c + phi * dy[:-1]
    residuals = y - fitted_ar

    # MA(1): theta from lag-1 autocorrelation of residuals
    acf1 = float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1])
    # Moment: rho(1) = theta/(1+theta^2) → solve quadratic
    # Approximate: theta ≈ -acf1 (for |acf1| < 0.5)
    theta = -acf1 if abs(acf1) < 0.5 else -0.4 * np.sign(acf1)

    # Final fitted values with MA correction
    ma_residuals = np.zeros(len(residuals))
    for t in range(1, len(residuals)):
        ma_residuals[t] = residuals[t] - theta * residuals[t-1]

    fitted_full = fitted_ar + theta * np.concatenate([[0], residuals[:-1]])
    final_resid = y - fitted_full

    # ADF-style stationarity test on differenced series (simplified)
    y_lag  = dy[:-1]; y_diff = np.diff(dy)
    ols_x  = np.column_stack([np.ones(len(y_diff)), y_lag[:len(y_diff)]])
    adf_b, _, _, _ = np.linalg.lstsq(ols_x, y_diff, rcond=None)
    adf_stat = float(adf_b[1])

    return {
        "c":         round(c, 8),
        "phi":       round(phi, 6),
        "theta":     round(theta, 6),
        "aic":       round(float(n * np.log(np.var(final_resid)) + 2 * 3), 2),
        "r_squared": round(float(1 - np.var(final_resid) / np.var(y)), 4),
        "adf_stat":  round(adf_stat, 4),
        "fitted":    fitted_full.tolist(),
        "actual":    y.tolist(),
        "dates":     prices.index[2:].strftime("%Y-%m-%d").tolist(),
        "n_obs":     n,
    }


# ─────────────────────────────────────────────
# ENGLE-GRANGER COINTEGRATION — FROM SCRATCH
# ─────────────────────────────────────────────

def engle_granger_test(prices_a, prices_b):
    """
    Engle-Granger two-step cointegration test.

    Step 1: OLS regression log(A) = alpha + beta * log(B) + e
    Step 2: ADF test on residuals e (if stationary → cointegrated)

    ADF critical values (no trend, T~1000): -3.96 (1%), -3.41 (5%), -3.12 (10%)
    """
    log_a = np.log(prices_a.values)
    log_b = np.log(prices_b.values)
    n     = len(log_a)

    # Step 1: OLS
    X      = np.column_stack([np.ones(n), log_b])
    coeffs, _, _, _ = np.linalg.lstsq(X, log_a, rcond=None)
    alpha, beta     = float(coeffs[0]), float(coeffs[1])
    residuals       = log_a - (alpha + beta * log_b)

    # Step 2: ADF on residuals
    # regression: delta_e_t = rho * e_{t-1} + epsilon
    delta_e = np.diff(residuals)
    e_lag   = residuals[:-1]
    X_adf   = np.column_stack([np.ones(len(delta_e)), e_lag])
    adf_b, _, _, _ = np.linalg.lstsq(X_adf, delta_e, rcond=None)
    rho     = float(adf_b[1])

    # ADF t-statistic
    fitted  = X_adf @ adf_b
    resid   = delta_e - fitted
    sigma2  = float(np.var(resid, ddof=2))
    se_rho  = float(np.sqrt(sigma2 / np.sum((e_lag - np.mean(e_lag))**2))) if sigma2 > 0 else 1
    adf_t   = rho / se_rho if se_rho > 0 else 0

    # Half-life of mean reversion: HL = -ln(2) / ln(1 + rho)
    half_life = round(float(-np.log(2) / np.log(1 + rho)), 1) if -1 < rho < 0 else None

    # Cointegration judgement
    if adf_t < -3.96:
        coint_result = "Cointegrated at 1% significance"
        coint_level  = 1
    elif adf_t < -3.41:
        coint_result = "Cointegrated at 5% significance"
        coint_level  = 5
    elif adf_t < -3.12:
        coint_result = "Cointegrated at 10% significance"
        coint_level  = 10
    else:
        coint_result = "Not cointegrated (spread non-stationary)"
        coint_level  = None

    return {
        "alpha":        round(alpha, 6),
        "beta":         round(beta, 6),
        "adf_t":        round(adf_t, 4),
        "rho":          round(rho, 6),
        "half_life":    half_life,
        "coint_result": coint_result,
        "coint_level":  coint_level,
        "residuals":    residuals.tolist(),
        "dates":        prices_a.index.strftime("%Y-%m-%d").tolist(),
    }


# ─────────────────────────────────────────────
# KALMAN FILTER DYNAMIC HEDGE RATIO — FROM SCRATCH
# ─────────────────────────────────────────────

def kalman_hedge_ratio(prices_a, prices_b, delta=1e-5):
    """
    Kalman filter for time-varying hedge ratio beta_t.

    State: [alpha_t, beta_t] — intercept and slope of regression
    Observation: log(A_t) = alpha_t + beta_t * log(B_t) + v_t

    delta controls how quickly beta is allowed to change.
    Smaller delta → smoother, slower-moving hedge ratio.
    """
    log_a = np.log(prices_a.values)
    log_b = np.log(prices_b.values)
    n     = len(log_a)

    # State space
    Vw    = delta / (1 - delta) * np.eye(2)   # state noise covariance
    Ve    = 1.0                                 # observation noise variance

    # Initialise
    theta = np.zeros(2)          # [alpha, beta]
    P     = np.eye(2)            # state covariance

    betas  = np.zeros(n)
    alphas = np.zeros(n)

    for t in range(n):
        x_t    = np.array([1.0, log_b[t]])    # observation vector

        # Predict
        P = P + Vw

        # Update (Kalman gain)
        S  = float(x_t @ P @ x_t) + Ve
        K  = P @ x_t / S
        innovation = log_a[t] - float(x_t @ theta)

        theta = theta + K * innovation
        P     = P - np.outer(K, x_t) @ P

        betas[t]  = theta[1]
        alphas[t] = theta[0]

    return {
        "betas":  betas.tolist(),
        "alphas": alphas.tolist(),
        "dates":  prices_a.index.strftime("%Y-%m-%d").tolist(),
        "current_beta":  round(float(betas[-1]), 4),
        "current_alpha": round(float(alphas[-1]), 4),
    }


# ─────────────────────────────────────────────
# Z-SCORE MEAN REVERSION STRATEGY — FROM SCRATCH
# ─────────────────────────────────────────────

def zscore_strategy(prices_a, prices_b, kalman_betas, kalman_alphas,
                    window=60, entry_z=ENTRY_Z, exit_z=EXIT_Z):
    """
    Z-score mean reversion strategy using Kalman hedge ratio.

    Spread_t = log(A_t) - alpha_t - beta_t * log(B_t)
    Z_t = (Spread_t - mean(Spread_{t-window:t})) / std(Spread_{t-window:t})

    Signals:
      Z > +entry_z → short spread (short A, long B)
      Z < -entry_z → long spread  (long A, short B)
      |Z| < exit_z → exit position
    """
    log_a = np.log(prices_a.values)
    log_b = np.log(prices_b.values)
    n     = len(log_a)

    betas  = np.array(kalman_betas)
    alphas = np.array(kalman_alphas)

    # Kalman spread
    spread = log_a - alphas - betas * log_b

    # Rolling z-score
    z = np.full(n, np.nan)
    for i in range(window, n):
        w = spread[i-window:i]
        mu, sd = np.mean(w), np.std(w, ddof=1)
        z[i] = (spread[i] - mu) / sd if sd > 0 else 0

    # Strategy positions: +1 = long spread, -1 = short spread, 0 = flat
    position = np.zeros(n)
    pos       = 0
    for i in range(window, n):
        if np.isnan(z[i]):
            continue
        if pos == 0:
            if z[i] < -entry_z: pos =  1   # spread too low → buy
            elif z[i] > entry_z: pos = -1  # spread too high → sell
        elif pos == 1 and z[i] > -exit_z:
            pos = 0
        elif pos == -1 and z[i] < exit_z:
            pos = 0
        position[i] = pos

    # Daily P&L: position * change in spread
    spread_returns = np.diff(spread)
    pnl_daily = position[:-1] * spread_returns

    # Equity curve
    equity = np.cumprod(1 + pnl_daily)
    total_return = float(equity[-1] - 1) * 100
    n_trades = int(np.sum(np.abs(np.diff(position)) > 0))

    # Entry/exit dates
    signals = []
    for i in range(1, n):
        if position[i] != position[i-1]:
            sig_type = "entry_long" if position[i] == 1 else \
                       "entry_short" if position[i] == -1 else "exit"
            signals.append({
                "date": prices_a.index[i].strftime("%Y-%m-%d"),
                "type": sig_type,
                "z":    round(float(z[i]), 3) if not np.isnan(z[i]) else 0,
            })

    # Downsample for chart
    step  = max(1, n // 300)
    dates = prices_a.index[::step].strftime("%Y-%m-%d").tolist()

    return {
        "spread":       spread[::step].tolist(),
        "z_score":      [float(x) if not np.isnan(x) else None for x in z[::step]],
        "position":     position[::step].tolist(),
        "equity":       equity[::step].tolist() if len(equity) > 0 else [],
        "equity_dates": prices_a.index[:-1][::step].strftime("%Y-%m-%d").tolist(),
        "signals":      signals[-50:],   # last 50 signals
        "dates":        dates,
        "total_return": round(total_return, 2),
        "n_trades":     n_trades,
        "entry_z":      entry_z,
        "exit_z":       exit_z,
        "sharpe":       round(float(np.mean(pnl_daily) / np.std(pnl_daily) * np.sqrt(252)), 3) if np.std(pnl_daily) > 0 else 0,
    }


# ─────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────

def run_all(pair_id="gld_slv"):
    pair = next((p for p in PAIRS if p["id"] == pair_id), PAIRS[0])
    print(f"\n=== Time Series Models: {pair['label']} ===")

    # Fetch all needed tickers
    tickers_needed = [pair["a"], pair["b"], VOL_TICKER]
    prices = fetch_prices(tickers_needed)

    # Align
    pa = prices[pair["a"]].dropna()
    pb = prices[pair["b"]].dropna()
    pv = prices[VOL_TICKER].dropna()
    common = pa.index.intersection(pb.index).intersection(pv.index)
    pa, pb, pv = pa.loc[common], pb.loc[common], pv.loc[common]

    log_ret_v = np.log(pv / pv.shift(1)).dropna()

    # ── 1. GARCH ──
    print("\n  [1/5] Fitting GARCH(1,1)...")
    omega, alpha_g, beta_g, sigma2 = garch_fit(log_ret_v)
    garch_vol = np.sqrt(sigma2 * 252) * 100   # annualised %
    garch_fc  = garch_forecast(omega, alpha_g, beta_g, sigma2[-1], log_ret_v.values[-1])
    rv_series = realised_vol(log_ret_v)
    rv_aligned = rv_series.reindex(log_ret_v.index).ffill() * 100

    step = max(1, len(log_ret_v) // 300)
    garch_result = {
        "omega": round(omega, 8), "alpha": round(alpha_g, 4), "beta": round(beta_g, 4),
        "persistence": round(alpha_g + beta_g, 4),
        "long_run_vol": round(float(np.sqrt(omega / (1 - alpha_g - beta_g) * 252)) * 100, 2),
        "current_vol":  round(float(garch_vol[-1]), 2),
        "forecast_21d": round(float(garch_fc[-1]), 2),
        "forecast_series": garch_fc,
        "fitted_vol":  garch_vol[::step].tolist(),
        "realised_vol": rv_aligned.values[::step].tolist(),
        "dates":        log_ret_v.index[::step].strftime("%Y-%m-%d").tolist(),
    }

    # ── 2. HAR-RV ──
    print("  [2/5] Fitting HAR-RV...")
    har_result = har_rv_fit(rv_series)
    har_fc     = har_rv_forecast(har_result,
                                  rv_series.iloc[-1], rv_series.iloc[-5:].mean(),
                                  rv_series.iloc[-22:].mean())
    har_result["forecast_21d"] = round(float(har_fc[-1]), 2)
    har_result["forecast_series"] = har_fc
    har_result["current_rv"] = round(float(rv_series.iloc[-1] * 100), 2)

    # ── 3. ARIMA ──
    print("  [3/5] Fitting ARIMA(1,1,1)...")
    arima_result = arima_fit(pv)

    # ── 4. Engle-Granger ──
    print("  [4/5] Engle-Granger cointegration test...")
    coint_result = engle_granger_test(pa, pb)

    # ── 5. Kalman + Z-score ──
    print("  [5/5] Kalman filter + z-score strategy...")
    kalman_result  = kalman_hedge_ratio(pa, pb)
    zscore_result  = zscore_strategy(pa, pb, kalman_result["betas"], kalman_result["alphas"])

    # Kalman beta downsample
    step_k = max(1, len(pa) // 300)
    kalman_result["betas_ds"]  = kalman_result["betas"][::step_k]
    kalman_result["alphas_ds"] = kalman_result["alphas"][::step_k]
    kalman_result["dates_ds"]  = pa.index[::step_k].strftime("%Y-%m-%d").tolist()

    print(f"\n  ── Results ──────────────────────────────────")
    print(f"  GARCH: alpha+beta={alpha_g+beta_g:.4f}, current vol={garch_result['current_vol']:.1f}%")
    print(f"  HAR-RV: R²={har_result['r_squared']:.4f}, 21d forecast={har_result['forecast_21d']:.1f}%")
    print(f"  ARIMA: phi={arima_result['phi']:.4f}, theta={arima_result['theta']:.4f}")
    print(f"  Cointegration: {coint_result['coint_result']} (ADF t={coint_result['adf_t']:.3f})")
    print(f"  Z-score strategy: return={zscore_result['total_return']:.1f}%, Sharpe={zscore_result['sharpe']:.3f}")

    return {
        "pair":   pair,
        "ticker": VOL_TICKER,
        "garch":  garch_result,
        "har_rv": har_result,
        "arima":  arima_result,
        "coint":  coint_result,
        "kalman": kalman_result,
        "zscore": zscore_result,
        "run_date": datetime.today().strftime("%Y-%m-%d"),
    }


if __name__ == "__main__":
    result = run_all("gld_slv")
    print("\n  ✓ Done. Visit http://localhost:5000/time-series\n")


def sanitise(obj):
    """Recursively replace NaN/Inf with None so json.dumps works."""
    import math
    if isinstance(obj, dict):
        return {k: sanitise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitise(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj
