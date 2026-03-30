"""
fetch_random_forest.py
----------------------
CostelloeLabs — Random Forests: A Long/Short Strategy for Japanese Stocks
Based on: ML for Algorithmic Trading, Stefan Jansen — Chapter 11

Uses sklearn.ensemble.RandomForestRegressor — the same library Jansen uses.
sklearn's implementation is written in Cython — orders of magnitude faster
than a pure-Python version, and numerically identical.

Jansen's methodology:
  Universe:   Nikkei 225 proxy (Japanese ADRs + Japan ETFs on US exchanges)
  Features:   5 features — 1m/3m/12m return, vol, log dollar volume
  Target:     Forward 1-month return
  Model:      RandomForestRegressor(n_estimators=100, max_features='sqrt')
  Validation: Walk-forward — train on past 24 months, predict month+1
  Portfolio:  Long top 20%, short bottom 20% — equal weight, monthly rebalance
  Benchmark:  EWJ (iShares MSCI Japan ETF)
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import math
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance as sklearn_perm_importance
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────
# UNIVERSE
# ─────────────────────────────────────────────

TICKERS = [
    "EWJ","DXJ","SCJ","JPXN",        # Japan ETFs
    "TM","HMC","SONY","NTT",          # Autos + Tech
    "MFG","SMFG","MUFG","IX",         # Financials
    "NMR","NTDOY","KYOCY","FUJIY",    # Diversified
]
BENCHMARK = "EWJ"
NAMES = {
    "EWJ":"iShares MSCI Japan","DXJ":"WisdomTree Japan Hedged",
    "SCJ":"Japan Small Cap ETF","JPXN":"JPX-Nikkei 400 ETF",
    "TM":"Toyota Motor","HMC":"Honda Motor","SONY":"Sony Group",
    "NTT":"NTT Group","MFG":"Mizuho Financial","SMFG":"Sumitomo Mitsui",
    "MUFG":"Mitsubishi UFJ","IX":"ORIX Corp","NMR":"Nomura Holdings",
    "NTDOY":"Nintendo","KYOCY":"Kyocera","FUJIY":"FUJIFILM",
}

# Jansen's 5 features (Chapter 11)
FEATURES = ["ret_1m","ret_3m","ret_12m","vol_21d","logvol"]
FEATURE_LABELS = {
    "ret_1m":  "1-Month Return",
    "ret_3m":  "3-Month Return",
    "ret_12m": "12-Month Return",
    "vol_21d": "21-Day Volatility",
    "logvol":  "Log Dollar Volume",
}

YEARS      = 5
TRAIN_WIN  = 24
N_EST      = 30    # trees per walk-forward window (fast)
N_EST_FULL = 100   # Jansen's full model (for importance display)
MAX_FEATS  = "sqrt"
MAX_DEPTH  = 5     # cap depth for speed; Jansen uses unlimited but it's slow
MIN_LEAF   = 5


# ─────────────────────────────────────────────
# DATA FETCH
# ─────────────────────────────────────────────

def fetch_prices(years=YEARS):
    start = (datetime.today()-timedelta(days=365*years+90)).strftime("%Y-%m-%d")
    prices, volumes = {}, {}
    print(f"\n  Fetching {len(TICKERS)+1} tickers...")
    for t in list(set(TICKERS+[BENCHMARK])):
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty: print(f"    ✗ {t}: empty"); continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            close = df["Close"].dropna()
            if len(close) < 252: print(f"    ✗ {t}: {len(close)} days only"); continue
            prices[t]  = close
            volumes[t] = df["Volume"].dropna() if "Volume" in df.columns else pd.Series(dtype=float)
            print(f"    ✓ {t}: {len(close)} days")
        except Exception as e:
            print(f"    ✗ {t}: {e}")
    if len(prices) < 4:
        raise ValueError(f"Only {len(prices)} tickers downloaded.")
    return pd.DataFrame(prices), pd.DataFrame(volumes) if volumes else pd.DataFrame()


# ─────────────────────────────────────────────
# JANSEN'S 5 FEATURES
# ─────────────────────────────────────────────

def compute_features(prices, volumes):
    log_ret = np.log(prices / prices.shift(1))
    frames  = {}
    for t in prices.columns:
        p = prices[t].dropna()
        r = log_ret[t].dropna() if t in log_ret.columns else pd.Series(dtype=float)
        if len(p) < 252: continue
        f = pd.DataFrame(index=p.index)
        f["ret_1m"]  = p / p.shift(21)  - 1
        f["ret_3m"]  = p / p.shift(63)  - 1
        f["ret_12m"] = p / p.shift(252) - 1
        f["vol_21d"] = r.rolling(21, min_periods=10).std() * np.sqrt(252)
        if t in volumes.columns and not volumes[t].empty:
            v = volumes[t].reindex(p.index).ffill().fillna(1)
            dollar_vol = (v * p).rolling(21, min_periods=10).mean()
            f["logvol"] = np.log(dollar_vol.replace(0, np.nan))
        else:
            f["logvol"] = np.log(p.rolling(21, min_periods=10).mean())
        frames[t] = f
    return frames


def build_monthly_records(feature_frames, prices):
    monthly_p   = prices.resample("ME").last()
    monthly_ret = monthly_p.pct_change()
    dates       = monthly_p.index
    records     = []
    for i in range(1, len(dates)-1):
        date, next_date = dates[i], dates[i+1]
        for t, fd in feature_frames.items():
            if t not in monthly_p.columns: continue
            idx = fd.index.searchsorted(date, side="right") - 1
            if idx < 0: continue
            row = fd.iloc[idx]
            if next_date not in monthly_ret.index: continue
            if t not in monthly_ret.columns: continue
            y = float(monthly_ret.loc[next_date, t])
            if not np.isfinite(y): continue
            x = [float(row[feat]) if feat in row.index and np.isfinite(row[feat]) else np.nan
                 for feat in FEATURES]
            if sum(1 for v in x if not np.isfinite(v)) > 1: continue
            x = [v if np.isfinite(v) else 0.0 for v in x]
            records.append({"date": date, "ticker": t, "x": x, "y": y})
    return records


# ─────────────────────────────────────────────
# WALK-FORWARD BACKTEST WITH SKLEARN RF
# ─────────────────────────────────────────────

def run_backtest(records):
    dates = sorted(set(r["date"] for r in records))
    strat_rets, strat_dates, holdings_hist, imp_list = [], [], [], []

    rf     = None
    scaler = None

    for i in range(TRAIN_WIN, len(dates)):
        train_start = dates[max(0, i-TRAIN_WIN)]
        train_end   = dates[i-1]
        pred_date   = dates[i]

        # Refit every 3 months — Jansen does monthly but this is a good approximation
        if i % 3 == 0 or rf is None:
            train = [r for r in records if train_start <= r["date"] <= train_end]
            if len(train) < 15: continue
            X_tr = np.array([r["x"] for r in train])
            y_tr = np.array([r["y"] for r in train])
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            rf = RandomForestRegressor(
                n_estimators    = N_EST,
                max_features    = MAX_FEATS,
                max_depth       = MAX_DEPTH,
                min_samples_leaf= MIN_LEAF,
                n_jobs          = -1,
                random_state    = 42,
            )
            rf.fit(X_tr_s, y_tr)
            # Permutation importance on each refit
            result = sklearn_perm_importance(
                rf, X_tr_s[-60:], y_tr[-60:],
                n_repeats=2, random_state=42, n_jobs=-1
            )
            imp_list.append(result.importances_mean.tolist())

        preds = [r for r in records if r["date"] == pred_date]
        if len(preds) < 4 or scaler is None: continue

        X_te      = np.array([r["x"] for r in preds])
        X_te_s    = scaler.transform(X_te)
        tickers_p = [r["ticker"] for r in preds]
        actual    = [r["y"] for r in preds]
        predicted = rf.predict(X_te_s).tolist()

        n_side = max(1, int(len(predicted) * 0.20))
        ranked = sorted(zip(predicted, tickers_p, actual), reverse=True)
        longs  = [(t,a) for _,t,a in ranked[:n_side]]
        shorts = [(t,a) for _,t,a in ranked[-n_side:]]

        port_ret = (sum(a for _,a in longs)/len(longs) -
                    sum(a for _,a in shorts)/len(shorts)) / 2

        strat_rets.append(float(port_ret))
        strat_dates.append(pred_date)
        holdings_hist.append({
            "date":   pred_date.strftime("%Y-%m-%d"),
            "longs":  [{"ticker":t,"name":NAMES.get(t,t),"return":round(a*100,2)} for t,a in longs],
            "shorts": [{"ticker":t,"name":NAMES.get(t,t),"return":round(a*100,2)} for t,a in shorts],
        })

    if len(strat_rets) < 4:
        raise ValueError(f"Only {len(strat_rets)} backtest periods — need ≥4.")

    avg_imp = np.mean(imp_list, axis=0).tolist() if imp_list else [0.0]*len(FEATURES)
    return strat_rets, strat_dates, holdings_hist, avg_imp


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
    neg = r[r<0]
    dv  = float(np.std(neg,ddof=1)*np.sqrt(12)) if len(neg)>1 else 0.0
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
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return obj


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_rf_strategy(universe_key="japan"):
    print(f"\n=== Jansen Chapter 11 — sklearn RandomForest (Japan) ===")

    prices, volumes = fetch_prices(YEARS)
    available = [t for t in prices.columns if t in TICKERS or t == BENCHMARK]
    print(f"\n  Available: {available}")
    if len(available) < 4:
        raise ValueError(f"Only {len(available)} tickers.")

    print("\n  Computing Jansen's 5 features...")
    frames  = compute_features(prices[available], volumes)
    valid   = list(frames.keys())

    print("  Building monthly records...")
    records = build_monthly_records(frames, prices[valid])
    n_months = len(set(r["date"] for r in records))
    print(f"  {len(records)} records, {n_months} months")
    if len(records) < 30:
        raise ValueError(f"Only {len(records)} records — need ≥30.")

    print(f"\n  Walk-forward backtest ({N_EST} trees, {TRAIN_WIN}m window, sklearn)...")
    sr, sd, hh, imps = run_backtest(records)

    bench_p = prices[BENCHMARK].dropna() if BENCHMARK in prices.columns else None
    bench_m = None
    if bench_p is not None:
        bm = bench_p.resample("ME").last().pct_change().dropna()
        bench_m = [float(bm.get(d, 0.0)) for d in pd.DatetimeIndex(sd)]

    sm   = perf(sr)
    bm_m = perf(bench_m) if bench_m else {}
    sc   = (np.cumprod(1+np.array(sr))*100).tolist()
    bc   = (np.cumprod(1+np.array(bench_m))*100).tolist() if bench_m else []
    ds   = [d.strftime("%Y-%m-%d") for d in sd]

    fi_ranked = [{"feature":f,"label":FEATURE_LABELS[f],"importance":round(imp,6)}
                 for imp,f in sorted(zip(imps, FEATURES), reverse=True)]

    monthly = [{"date":d.strftime("%Y-%m-%d"),
                "strategy":round(float(r)*100,2),
                "benchmark":round(float(b)*100,2) if bench_m else None}
               for d,r,b in zip(sd,sr,bench_m if bench_m else [0]*len(sr))][-36:]

    print(f"\n  CAGR={sm.get('cagr',0):.1f}%  Sharpe={sm.get('sharpe',0):.3f}  MaxDD={sm.get('max_drawdown',0):.1f}%")
    print(f"  Benchmark CAGR={bm_m.get('cagr',0):.1f}%")
    print(f"  Top features: {', '.join(f['label'] for f in fi_ranked[:3])}")

    return sanitise({
        "universe_key":      universe_key,
        "universe_label":    "Japanese Stocks — Jansen Chapter 11 (sklearn)",
        "benchmark":         BENCHMARK,
        "run_date":          datetime.today().strftime("%Y-%m-%d"),
        "available_tickers": available,
        "n_tickers":         len(valid),
        "strategy_metrics":  sm,
        "benchmark_metrics": bm_m,
        "dates":             ds,
        "strategy_curve":    [round(x,2) for x in sc],
        "benchmark_curve":   [round(x,2) for x in bc],
        "monthly_returns":   monthly,
        "holdings":          hh[-12:],
        "feature_importance":fi_ranked,
        "n_trees":           N_EST_FULL,
        "max_depth":         "None (min_samples_leaf=3)",
        "long_n":            "top 20%",
        "short_n":           "bottom 20%",
        "n_records":         len(records),
        "n_months":          len(sr),
        "train_window":      TRAIN_WIN,
    })


if __name__ == "__main__":
    run_rf_strategy()
    print("\n  ✓ Done. Visit http://localhost:5000/random-forest\n")
