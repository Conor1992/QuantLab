"""
fetch_boosting.py
-----------------
CostelloeLabs — Boosting Strategies for Algorithmic Trading

Three boosting algorithms compared on a long/short equity strategy:
  1. XGBoost    — gradient boosted trees with regularisation
  2. LightGBM   — histogram-based boosting, faster on larger datasets
  3. AdaBoost   — adaptive boosting, reweights misclassified samples

Features (7):
  From the RF model:  ret_1m, ret_3m, ret_12m, vol_21d, logvol
  Macro additions:    vix_level, yield_slope (10y - 2y)

Universe: SPY + 9 SPDR sector ETFs (same as momentum backtest)
  Using US sectors gives more meaningful macro feature interaction
  than Japanese ADRs which are harder to get macro context for.

Methodology:
  - Walk-forward validation (refit every 3 months)
  - Cross-sectional normalisation at each month-end
  - Long top 20% predicted return / Short bottom 20%
  - Monthly rebalance

Analysis:
  - Model comparison: Sharpe, CAGR, Max DD across all three
  - SHAP values for XGBoost feature importance
  - Hyperparameter sensitivity (learning rate × n_estimators grid)
  - All equity curves vs SPY benchmark
  - Signal strength (predicted return spread) over time
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import math

from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# ─────────────────────────────────────────────
# UNIVERSE — US Sector ETFs
# ─────────────────────────────────────────────

TICKERS = ["SPY","XLK","XLF","XLE","XLV","XLI","XLY","XLP","XLU","XLB"]
BENCHMARK = "SPY"
NAMES = {
    "SPY":"S&P 500","XLK":"Technology","XLF":"Financials","XLE":"Energy",
    "XLV":"Healthcare","XLI":"Industrials","XLY":"Cons Discretionary",
    "XLP":"Cons Staples","XLU":"Utilities","XLB":"Materials",
}

# Macro tickers
VIX_TICKER   = "^VIX"
TNX_TICKER   = "^TNX"   # 10-year yield
IRX_TICKER   = "^IRX"   # 13-week (proxy for 2-year)

FEATURES = ["ret_1m","ret_3m","ret_12m","vol_21d","logvol","vix_level","yield_slope"]
FEATURE_LABELS = {
    "ret_1m":      "1-Month Return",
    "ret_3m":      "3-Month Return",
    "ret_12m":     "12-Month Return",
    "vol_21d":     "21-Day Volatility",
    "logvol":      "Log Dollar Volume",
    "vix_level":   "VIX Level",
    "yield_slope": "Yield Curve Slope (10y-2y)",
}

YEARS     = 5
TRAIN_WIN = 24    # months
MIN_LEAF  = 5
LONG_PCT  = 0.20
SHORT_PCT = 0.20


# ─────────────────────────────────────────────
# DATA FETCH
# ─────────────────────────────────────────────

def fetch_all(years=YEARS):
    start = (datetime.today()-timedelta(days=365*years+90)).strftime("%Y-%m-%d")
    prices, volumes, macro = {}, {}, {}

    # Equity prices
    print(f"  Fetching equity data...")
    for t in TICKERS:
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty: continue
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
            prices[t]  = df["Close"].dropna()
            volumes[t] = df["Volume"].dropna() if "Volume" in df.columns else pd.Series(dtype=float)
            print(f"    ✓ {t}")
        except Exception as e:
            print(f"    ✗ {t}: {e}")

    # Macro data
    print(f"  Fetching macro data...")
    for label, ticker in [("vix", VIX_TICKER), ("tnx", TNX_TICKER), ("irx", IRX_TICKER)]:
        try:
            df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
            macro[label] = df["Close"].dropna()
            print(f"    ✓ {ticker} ({label})")
        except Exception as e:
            print(f"    ✗ {ticker}: {e}")

    if len(prices) < 4:
        raise ValueError(f"Only {len(prices)} equity tickers available.")

    return pd.DataFrame(prices), pd.DataFrame(volumes), macro


# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────

def compute_features(prices, volumes, macro):
    log_ret = np.log(prices / prices.shift(1))

    # Macro series — resample to daily, forward-fill
    vix = macro.get("vix", pd.Series(dtype=float))
    tnx = macro.get("tnx", pd.Series(dtype=float))
    irx = macro.get("irx", pd.Series(dtype=float))

    # Yield slope: 10y - 2y (approx 13-week * 4 as 2y proxy)
    if len(tnx) > 0 and len(irx) > 0:
        common = tnx.index.intersection(irx.index)
        yield_slope = (tnx.loc[common] - irx.loc[common]).rename("yield_slope")
    else:
        yield_slope = pd.Series(dtype=float)

    frames = {}
    for t in prices.columns:
        p = prices[t].dropna()
        r = log_ret[t].dropna() if t in log_ret.columns else pd.Series(dtype=float)
        if len(p) < 252: continue

        f = pd.DataFrame(index=p.index)

        # Return momentum
        f["ret_1m"]  = p / p.shift(21)  - 1
        f["ret_3m"]  = p / p.shift(63)  - 1
        f["ret_12m"] = p / p.shift(252) - 1

        # Volatility
        f["vol_21d"] = r.rolling(21, min_periods=10).std() * np.sqrt(252)

        # Log dollar volume
        if t in volumes.columns and not volumes[t].empty:
            v = volumes[t].reindex(p.index).ffill().fillna(1)
            dollar_vol = (v * p).rolling(21, min_periods=10).mean()
            f["logvol"] = np.log(dollar_vol.replace(0, np.nan))
        else:
            f["logvol"] = np.log(p.rolling(21).mean())

        # VIX level (macro — same for all stocks in cross-section)
        if len(vix) > 0:
            f["vix_level"] = vix.reindex(p.index, method="ffill")
        else:
            f["vix_level"] = np.nan

        # Yield slope
        if len(yield_slope) > 0:
            f["yield_slope"] = yield_slope.reindex(p.index, method="ffill")
        else:
            f["yield_slope"] = np.nan

        frames[t] = f

    return frames


def build_records(frames, prices):
    monthly_p   = prices.resample("ME").last()
    monthly_ret = monthly_p.pct_change()
    dates       = monthly_p.index
    records     = []

    for i in range(1, len(dates)-1):
        date, next_date = dates[i], dates[i+1]
        for t, fd in frames.items():
            if t not in monthly_p.columns: continue
            idx = fd.index.searchsorted(date, side="right") - 1
            if idx < 0: continue
            row = fd.iloc[idx]
            if next_date not in monthly_ret.index: continue
            if t not in monthly_ret.columns: continue
            y = float(monthly_ret.loc[next_date, t])
            if not np.isfinite(y): continue
            x = [float(row[f]) if f in row.index and np.isfinite(row[f]) else np.nan
                 for f in FEATURES]
            # Allow up to 2 NaN (macro may be missing early)
            if sum(1 for v in x if not np.isfinite(v)) > 2: continue
            x = [v if np.isfinite(v) else 0.0 for v in x]
            records.append({"date": date, "ticker": t, "x": x, "y": y})

    return records


# ─────────────────────────────────────────────
# MODEL DEFINITIONS
# ─────────────────────────────────────────────

def make_models():
    return {
        "xgboost": xgb.XGBRegressor(
            n_estimators     = 100,
            max_depth        = 4,
            learning_rate    = 0.05,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            reg_alpha        = 0.1,
            reg_lambda       = 1.0,
            random_state     = 42,
            verbosity        = 0,
            n_jobs           = -1,
        ),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators  = 100,
            max_depth     = 4,
            learning_rate = 0.05,
            subsample     = 0.8,
            colsample_bytree = 0.8,
            reg_alpha     = 0.1,
            reg_lambda    = 1.0,
            random_state  = 42,
            verbose       = -1,
            n_jobs        = -1,
        ),
        "adaboost": AdaBoostRegressor(
            estimator        = DecisionTreeRegressor(max_depth=3),
            n_estimators     = 100,
            learning_rate    = 0.05,
            random_state     = 42,
        ),
    }

MODEL_LABELS = {
    "xgboost":  "XGBoost",
    "lightgbm": "LightGBM",
    "adaboost": "AdaBoost",
}
MODEL_COLOURS = {
    "xgboost":  "#1a4a3a",
    "lightgbm": "#b8960c",
    "adaboost": "#c0392b",
}


# ─────────────────────────────────────────────
# WALK-FORWARD BACKTEST
# ─────────────────────────────────────────────

def run_backtest_model(records, model_key):
    """Walk-forward backtest for one model."""
    dates = sorted(set(r["date"] for r in records))
    strat_rets, strat_dates, holdings_hist = [], [], []
    signal_strength = []  # predicted return spread (long avg - short avg)
    fitted_model = None
    scaler = None

    for i in range(TRAIN_WIN, len(dates)):
        train_start = dates[max(0, i-TRAIN_WIN)]
        train_end   = dates[i-1]
        pred_date   = dates[i]

        # Refit every 3 months
        if i % 3 == 0 or fitted_model is None:
            train = [r for r in records if train_start <= r["date"] <= train_end]
            if len(train) < 15: continue
            X_tr = np.array([r["x"] for r in train])
            y_tr = np.array([r["y"] for r in train])
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            fitted_model = make_models()[model_key]
            fitted_model.fit(X_tr_s, y_tr)

        preds = [r for r in records if r["date"] == pred_date]
        if len(preds) < 4 or fitted_model is None: continue

        X_te      = np.array([r["x"] for r in preds])
        X_te_s    = scaler.transform(X_te)
        tickers_p = [r["ticker"] for r in preds]
        actual    = [r["y"] for r in preds]
        predicted = fitted_model.predict(X_te_s).tolist()

        n_side = max(1, int(len(predicted) * LONG_PCT))
        ranked = sorted(zip(predicted, tickers_p, actual), reverse=True)
        longs  = [(t,a) for _,t,a in ranked[:n_side]]
        shorts = [(t,a) for _,t,a in ranked[-n_side:]]

        port_ret = (sum(a for _,a in longs)/len(longs) -
                    sum(a for _,a in shorts)/len(shorts)) / 2

        # Signal strength = predicted spread between top and bottom
        pred_sorted = sorted(predicted, reverse=True)
        spread = float(np.mean(pred_sorted[:n_side]) - np.mean(pred_sorted[-n_side:]))

        strat_rets.append(float(port_ret))
        strat_dates.append(pred_date)
        signal_strength.append(round(spread, 4))
        holdings_hist.append({
            "date":   pred_date.strftime("%Y-%m-%d"),
            "longs":  [{"ticker":t,"name":NAMES.get(t,t),"return":round(a*100,2)} for t,a in longs],
            "shorts": [{"ticker":t,"name":NAMES.get(t,t),"return":round(a*100,2)} for t,a in shorts],
        })

    return strat_rets, strat_dates, holdings_hist, signal_strength, fitted_model, scaler


# ─────────────────────────────────────────────
# SHAP VALUES FOR XGBOOST
# ─────────────────────────────────────────────

def compute_shap(model, X_scaled, feature_names):
    """Compute SHAP values using TreeExplainer."""
    if not SHAP_AVAILABLE:
        return None
    try:
        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_scaled)
        mean_abs   = np.abs(shap_vals).mean(axis=0).tolist()
        shap_ranked = sorted(zip(mean_abs, feature_names), reverse=True)
        return [{"feature": f, "label": FEATURE_LABELS[f], "shap": round(v, 6)}
                for v, f in shap_ranked]
    except Exception as e:
        print(f"  SHAP failed: {e}")
        return None


# ─────────────────────────────────────────────
# HYPERPARAMETER SENSITIVITY GRID
# ─────────────────────────────────────────────

def hp_sensitivity(records, model_key="xgboost"):
    """
    Small grid search: learning_rate × n_estimators.
    Returns a 2D matrix of Sharpe ratios for the heatmap.
    Uses a single train/test split (last 12 months = test) for speed.
    """
    dates = sorted(set(r["date"] for r in records))
    if len(dates) < TRAIN_WIN + 6:
        return None

    split_idx   = len(dates) - 12
    train_dates = dates[:split_idx]
    test_dates  = dates[split_idx:]

    train = [r for r in records if r["date"] in set(train_dates[-TRAIN_WIN:])]
    test  = [r for r in records if r["date"] in set(test_dates)]
    if len(train) < 20 or len(test) < 10:
        return None

    X_tr = np.array([r["x"] for r in train])
    y_tr = np.array([r["y"] for r in train])
    sc   = StandardScaler(); X_tr_s = sc.fit_transform(X_tr)

    lr_vals = [0.01, 0.05, 0.1, 0.2]
    n_vals  = [50, 100, 200, 300]
    grid    = []

    for lr in lr_vals:
        row = []
        for n in n_vals:
            if model_key == "xgboost":
                m = xgb.XGBRegressor(n_estimators=n, learning_rate=lr, max_depth=4,
                                     subsample=0.8, random_state=42, verbosity=0, n_jobs=-1)
            elif model_key == "lightgbm":
                m = lgb.LGBMRegressor(n_estimators=n, learning_rate=lr, max_depth=4,
                                      subsample=0.8, random_state=42, verbose=-1, n_jobs=-1)
            else:
                m = AdaBoostRegressor(n_estimators=n, learning_rate=lr, random_state=42)
            m.fit(X_tr_s, y_tr)

            # Evaluate on test set
            port_rets = []
            for d in test_dates:
                pred_recs = [r for r in test if r["date"] == d]
                if len(pred_recs) < 4: continue
                X_te  = np.array([r["x"] for r in pred_recs])
                X_tes = sc.transform(X_te)
                preds = m.predict(X_tes).tolist()
                acts  = [r["y"] for r in pred_recs]
                ns    = max(1, int(len(preds)*LONG_PCT))
                rnk   = sorted(zip(preds, acts), reverse=True)
                lng   = [a for _,a in rnk[:ns]]
                sht   = [a for _,a in rnk[-ns:]]
                port_rets.append((sum(lng)/len(lng) - sum(sht)/len(sht))/2)
            if len(port_rets) < 3:
                row.append(None)
            else:
                arr = np.array(port_rets)
                sh  = float(np.mean(arr)/np.std(arr)*np.sqrt(12)) if np.std(arr)>0 else 0
                row.append(round(sh, 3))
        grid.append(row)

    return {"lr_vals": lr_vals, "n_vals": n_vals, "grid": grid, "model": model_key}


# ─────────────────────────────────────────────
# PERFORMANCE
# ─────────────────────────────────────────────

def perf(r_list):
    r = np.array(r_list)
    if len(r) == 0: return {}
    ann = float(np.mean(r)*12)
    vol = float(np.std(r,ddof=1)*np.sqrt(12))
    cum = np.cumprod(1+r)
    dd  = cum/np.maximum.accumulate(cum)-1
    neg = r[r<0]; dv = float(np.std(neg,ddof=1)*np.sqrt(12)) if len(neg)>1 else 0.0
    return {
        "total_return": round(float(cum[-1]-1)*100, 2),
        "cagr":         round(float((cum[-1]**(12/max(len(r),1))-1)*100), 2),
        "ann_vol":      round(vol*100, 2),
        "sharpe":       round(ann/vol, 3) if vol>0 else 0,
        "sortino":      round(ann/dv,  3) if dv>0  else 0,
        "max_drawdown": round(float(np.min(dd)*100), 2),
        "hit_rate":     round(float(np.mean(r>0)*100), 1),
        "n_months":     len(r),
    }


def sanitise(obj):
    if isinstance(obj, dict):    return {k: sanitise(v) for k,v in obj.items()}
    if isinstance(obj, list):    return [sanitise(v) for v in obj]
    if isinstance(obj, float):   return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj); return None if (math.isnan(f) or math.isinf(f)) else f
    return obj


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_boosting():
    print("\n=== Boosting Strategies ===")

    # 1. Data
    print("\n  [1/4] Fetching data...")
    prices, volumes, macro = fetch_all(YEARS)
    available = [t for t in prices.columns if t in TICKERS]
    print(f"  Available: {available}")

    # 2. Features
    print("\n  [2/4] Engineering features...")
    frames  = compute_features(prices[available], volumes, macro)
    valid   = list(frames.keys())
    records = build_records(frames, prices[valid])
    n_months = len(set(r["date"] for r in records))
    print(f"  {len(records)} records, {n_months} months")
    if len(records) < 30:
        raise ValueError(f"Only {len(records)} records.")

    # 3. Walk-forward for all three models
    print("\n  [3/4] Walk-forward backtest (3 models)...")
    all_results = {}
    last_xgb_model, last_scaler, last_X = None, None, None

    # Benchmark
    bench_p = prices[BENCHMARK].dropna()
    bench_m_raw = bench_p.resample("ME").last().pct_change().dropna()

    for key in ["xgboost", "lightgbm", "adaboost"]:
        print(f"    Training {MODEL_LABELS[key]}...")
        sr, sd, hh, ss, fitted, scaler = run_backtest_model(records, key)
        sm = perf(sr)
        bm = [float(bench_m_raw.get(d, 0.0)) for d in pd.DatetimeIndex(sd)]
        bm_m = perf(bm)
        sc_curve = (np.cumprod(1+np.array(sr))*100).tolist()
        bm_curve  = (np.cumprod(1+np.array(bm))*100).tolist()
        ds        = [d.strftime("%Y-%m-%d") for d in sd]
        monthly   = [{"date":d.strftime("%Y-%m-%d"),
                      "strategy":round(float(r)*100,2),
                      "benchmark":round(float(b)*100,2)}
                     for d,r,b in zip(sd,sr,bm)][-36:]
        all_results[key] = {
            "metrics":    sm,
            "bench_m":    bm_m,
            "dates":      ds,
            "curve":      [round(x,2) for x in sc_curve],
            "bench_curve":[round(x,2) for x in bm_curve],
            "monthly":    monthly,
            "signal":     ss,
            "holdings":   hh[-6:],
        }
        if key == "xgboost":
            last_xgb_model = fitted
            last_scaler    = scaler
            # Get a sample of training data for SHAP
            train_recs = [r for r in records][-200:]
            last_X = np.array([r["x"] for r in train_recs])

        sm_str = f"CAGR={sm.get('cagr',0):.1f}%  Sharpe={sm.get('sharpe',0):.3f}  MaxDD={sm.get('max_drawdown',0):.1f}%"
        print(f"    {MODEL_LABELS[key]}: {sm_str}")

    # 4. SHAP + HP sensitivity
    print("\n  [4/4] SHAP values + hyperparameter grid...")
    shap_result = None
    if last_xgb_model is not None and last_X is not None and last_scaler is not None:
        X_s = last_scaler.transform(last_X)
        shap_result = compute_shap(last_xgb_model, X_s, FEATURES)
        if shap_result:
            print(f"  SHAP top feature: {shap_result[0]['label']}")

    hp_grid = hp_sensitivity(records, "xgboost")

    return sanitise({
        "run_date":    datetime.today().strftime("%Y-%m-%d"),
        "available":   available,
        "n_records":   len(records),
        "n_months":    n_months,
        "features":    FEATURES,
        "feature_labels": FEATURE_LABELS,
        "models":      all_results,
        "model_labels":MODEL_LABELS,
        "model_colours":MODEL_COLOURS,
        "shap":        shap_result,
        "hp_grid":     hp_grid,
        "benchmark":   BENCHMARK,
    })


if __name__ == "__main__":
    result = run_boosting()
    print("\n  ✓ Done. Visit http://localhost:5000/boosting\n")
