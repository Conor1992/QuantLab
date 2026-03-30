"""
fetch_unsupervised.py
---------------------
CostelloeLabs — Data-Driven Risk Factors & Asset Allocation

Unsupervised learning applied to portfolio construction.

Theory draws from:
  - Markowitz (1952)           — mean-variance optimisation
  - Maillard, Roncalli (2010)  — risk parity
  - Lopez de Prado (2016)      — Hierarchical Risk Parity (HRP)
  - Mantegna (1999)            — hierarchical clustering of stocks
  - Ester et al. (1996)        — DBSCAN original paper

Methods:
  1. PCA                — extract latent risk factors from return covariance
  2. K-Means            — group assets by return behaviour (sklearn)
  3. DBSCAN             — density-based, finds outliers automatically (sklearn)
  4. Hierarchical       — dendrogram of asset relationships (scipy)

Portfolios:
  A. Equal Weight (EW)          — naive baseline
  B. Mean-Variance (MVO)        — Markowitz, maximise Sharpe
  C. Minimum Variance (MinVar)  — minimise portfolio variance
  D. Hierarchical Risk Parity   — Lopez de Prado, cluster-aware allocation

Universe: 14 cross-asset ETFs — equities, bonds, commodities, real assets
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import math

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster, to_tree
from scipy.spatial.distance import squareform
import scipy.optimize as sco


# ─────────────────────────────────────────────
# UNIVERSE — 14 cross-asset ETFs
# ─────────────────────────────────────────────

ASSETS = {
    "SPY":  "US Equity",      "QQQ":  "US Tech",
    "EFA":  "Intl Dev Equity","EEM":  "EM Equity",
    "TLT":  "Long Bonds",     "IEF":  "Mid Bonds",
    "LQD":  "Corp Bonds",     "HYG":  "High Yield",
    "GLD":  "Gold",           "SLV":  "Silver",
    "DJP":  "Commodities",    "VNQ":  "Real Estate",
    "XLE":  "Energy",         "XLU":  "Utilities",
}
TICKERS   = list(ASSETS.keys())
BENCHMARK = "SPY"
YEARS     = 7
RF_ANNUAL = 0.045   # risk-free rate


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

def fetch_prices(years=YEARS):
    start = (datetime.today()-timedelta(days=365*years+90)).strftime("%Y-%m-%d")
    prices = {}
    print(f"  Fetching {len(TICKERS)} assets...")
    for t in TICKERS:
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty: continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            close = df["Close"].dropna()
            if len(close) < 252: continue
            prices[t] = close
            print(f"    ✓ {t}")
        except Exception as e:
            print(f"    ✗ {t}: {e}")
    return pd.DataFrame(prices).dropna(how="all")


def monthly_returns(prices):
    return prices.resample("ME").last().pct_change().dropna()


# ─────────────────────────────────────────────
# 1. PCA — RISK FACTOR EXTRACTION
# ─────────────────────────────────────────────

def run_pca(returns, n_components=None):
    """
    PCA on the returns covariance matrix.
    Each principal component = a latent risk factor.
    Variance explained = how much each factor drives the cross-section.
    """
    sc = StandardScaler()
    X  = sc.fit_transform(returns.values)

    pca = PCA(n_components=n_components or min(len(returns.columns), 10))
    pca.fit(X)

    # Factor scores (T × K)
    scores = pca.transform(X)

    # Loadings (N × K) — how each asset relates to each factor
    loadings = pca.components_.T   # shape: (n_assets, n_components)

    # Cumulative variance explained
    var_exp     = pca.explained_variance_ratio_.tolist()
    cum_var_exp = np.cumsum(var_exp).tolist()

    # Number of factors needed to explain 80% of variance
    n_factors_80 = int(np.searchsorted(cum_var_exp, 0.80)) + 1

    return {
        "var_explained":     [round(v, 4) for v in var_exp],
        "cum_var_explained": [round(v, 4) for v in cum_var_exp],
        "n_factors_80pct":   n_factors_80,
        "loadings":          [[round(float(v), 4) for v in row]
                              for row in loadings],
        "scores":            scores.tolist(),
        "n_components":      len(var_exp),
        "assets":            returns.columns.tolist(),
        "factor_labels":     [f"PC{i+1}" for i in range(len(var_exp))],
    }


# ─────────────────────────────────────────────
# 2. HIERARCHICAL CLUSTERING
# ─────────────────────────────────────────────

def run_hierarchical(returns):
    """
    Hierarchical clustering on the correlation distance matrix.
    Distance = sqrt(0.5 * (1 - rho)) — Mantegna (1999) financial distance.
    This is a proper metric (satisfies triangle inequality).
    """
    corr = returns.corr().values
    # Mantegna distance: d = sqrt(0.5*(1 - rho))
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, 1))
    np.fill_diagonal(dist, 0)

    # Ward linkage — minimises within-cluster variance
    condensed = squareform(dist, checks=False)
    Z         = linkage(condensed, method="ward")

    # Cut tree into 3-5 clusters
    labels_3 = fcluster(Z, t=3, criterion="maxclust").tolist()
    labels_4 = fcluster(Z, t=4, criterion="maxclust").tolist()
    labels_5 = fcluster(Z, t=5, criterion="maxclust").tolist()

    # Leaf order from dendrogram (for display)
    from scipy.cluster.hierarchy import leaves_list
    order = leaves_list(Z).tolist()

    return {
        "linkage":      Z.tolist(),
        "assets":       returns.columns.tolist(),
        "order":        order,
        "labels_3":     labels_3,
        "labels_4":     labels_4,
        "labels_5":     labels_5,
        "corr_matrix":  [[round(float(v), 3) for v in row] for row in corr],
        "dist_matrix":  [[round(float(v), 3) for v in row] for row in dist],
    }


# ─────────────────────────────────────────────
# 3. K-MEANS CLUSTERING
# ─────────────────────────────────────────────

def run_kmeans(returns, pca_loadings, k_range=(2, 6)):
    """
    K-means clustering on PCA loadings — clusters ASSETS not time periods.
    Each asset is a point in factor space; similar assets cluster together.
    """
    X = np.array(pca_loadings)   # N × K  (assets × factors)
    if X.shape[0] < 3:
        return {"best_k":2,"labels":[0]*X.shape[0],"inertias":[],"k_range":[],"assets":returns.columns.tolist(),"clusters":{},"centroids":[]}

    k_max = min(k_range[1], X.shape[0]-1)
    inertias = []
    for k in range(k_range[0], k_max+1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(round(float(km.inertia_), 4))

    # Elbow method
    if len(inertias) >= 3:
        diffs2 = np.diff(np.diff(inertias))
        best_k = int(np.argmax(diffs2) + k_range[0] + 1)
    else:
        best_k = k_range[0]
    best_k = max(2, min(best_k, k_max))

    km_best  = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels   = km_best.fit_predict(X).tolist()
    assets   = returns.columns.tolist()

    clusters = {}
    for i, lab in enumerate(labels):
        clusters.setdefault(str(lab), []).append(assets[i])

    return {
        "k_range":   list(range(k_range[0], k_max+1)),
        "inertias":  inertias,
        "best_k":    best_k,
        "labels":    labels,
        "centroids": km_best.cluster_centers_.tolist(),
        "clusters":  clusters,
        "assets":    assets,
    }


# ─────────────────────────────────────────────
# 4. DBSCAN
# ─────────────────────────────────────────────

def run_dbscan(returns, pca_loadings, eps=0.8, min_samples=2):
    """
    DBSCAN on PCA loadings (N assets as points in factor space).
    Label -1 = noise/outlier — assets that don't fit any cluster.
    """
    X   = np.array(pca_loadings)   # N × K
    sc     = StandardScaler()
    X_s    = sc.fit_transform(X)

    db     = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_s).tolist()

    assets   = returns.columns.tolist()
    n_clusters = len(set(l for l in labels if l != -1))
    n_noise    = labels.count(-1)

    clusters = {}
    for i, lab in enumerate(labels):
        key = "outlier" if lab == -1 else str(lab)
        clusters.setdefault(key, []).append(assets[i])

    return {
        "labels":     labels,
        "n_clusters": n_clusters,
        "n_noise":    n_noise,
        "clusters":   clusters,
        "assets":     assets,
        "eps":        eps,
        "min_samples":min_samples,
    }


# ─────────────────────────────────────────────
# PORTFOLIO CONSTRUCTION
# ─────────────────────────────────────────────

def equal_weight(returns):
    N = len(returns.columns)
    return np.ones(N) / N


def min_variance(cov):
    """Minimum variance portfolio — scipy optimiser."""
    N = cov.shape[0]
    def port_var(w): return float(w @ cov @ w)
    constraints = [{"type":"eq","fun": lambda w: np.sum(w)-1}]
    bounds = [(0.01, 0.4)] * N
    result = sco.minimize(
        port_var, np.ones(N)/N,
        method="SLSQP", bounds=bounds, constraints=constraints,
        options={"ftol":1e-9,"maxiter":1000}
    )
    return result.x if result.success else np.ones(N)/N


def mean_variance(returns_df, cov, rf=RF_ANNUAL/12):
    """
    Markowitz MVO — maximise Sharpe ratio.
    Solved via scipy SLSQP with long-only constraint.
    """
    mu = returns_df.mean().values
    N  = len(mu)
    def neg_sharpe(w):
        r = float(w @ mu)
        v = float(np.sqrt(w @ cov @ w))
        return -(r - rf) / v if v > 1e-10 else 1e10
    constraints = [{"type":"eq","fun": lambda w: np.sum(w)-1}]
    bounds = [(0.01, 0.40)] * N
    result = sco.minimize(
        neg_sharpe, np.ones(N)/N,
        method="SLSQP", bounds=bounds, constraints=constraints,
        options={"ftol":1e-9,"maxiter":1000}
    )
    return result.x if result.success else np.ones(N)/N


def hrp_weights(returns_df, linkage_matrix):
    """
    Hierarchical Risk Parity — Lopez de Prado (2016).

    Algorithm:
      1. Cluster assets via hierarchical clustering
      2. Use recursive bisection: split portfolio into two sub-portfolios
         based on cluster structure
      3. Allocate capital inversely proportional to cluster variance
         (risk parity within and between clusters)

    Key insight: HRP doesn't require inverting the covariance matrix
    (which is unstable with many assets). It only uses the diagonal
    (asset variances) and cluster structure.
    """
    from scipy.cluster.hierarchy import leaves_list

    cov    = returns_df.cov().values
    assets = returns_df.columns.tolist()
    N      = len(assets)
    order  = leaves_list(linkage_matrix)   # leaf order from dendrogram

    weights = pd.Series(1.0, index=range(N))

    def cluster_var(items):
        """Variance of an equal-weight sub-portfolio of these items."""
        sub = cov[np.ix_(items, items)]
        w   = np.ones(len(items)) / len(items)
        return float(w @ sub @ w)

    def bisect(items):
        """Recursively bisect the ordered list of items."""
        if len(items) <= 1:
            return
        mid   = len(items) // 2
        left  = items[:mid]
        right = items[mid:]
        v_l   = cluster_var(left)
        v_r   = cluster_var(right)
        # Allocate inversely proportional to variance
        alpha = 1 - v_l / (v_l + v_r)   # left gets alpha fraction
        weights[left]  *= alpha
        weights[right] *= (1 - alpha)
        bisect(left)
        bisect(right)

    bisect(list(order))
    w = weights.values / weights.sum()
    return w


def efficient_frontier(returns_df, cov, n_points=60):
    """Compute efficient frontier: target return → min variance."""
    mu = returns_df.mean().values
    N  = len(mu)
    mu_min, mu_max = float(mu.min()), float(mu.max())
    targets = np.linspace(mu_min * 0.5, mu_max * 0.95, n_points)

    frontier_vols, frontier_rets, frontier_w = [], [], []
    for target in targets:
        constraints = [
            {"type":"eq","fun": lambda w: np.sum(w)-1},
            {"type":"eq","fun": lambda w, t=target: float(w @ mu)-t},
        ]
        bounds = [(0.0, 0.5)] * N
        result = sco.minimize(
            lambda w: float(w @ cov @ w),
            np.ones(N)/N, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"ftol":1e-9,"maxiter":500}
        )
        if result.success:
            w    = result.x
            vol  = float(np.sqrt(w @ cov @ w))
            ret  = float(w @ mu)
            frontier_vols.append(round(vol * np.sqrt(12) * 100, 3))
            frontier_rets.append(round(ret * 12 * 100, 3))
            frontier_w.append(w.tolist())

    return {
        "vols": frontier_vols,
        "rets": frontier_rets,
    }


# ─────────────────────────────────────────────
# BACKTEST
# ─────────────────────────────────────────────

def backtest_portfolios(returns, lookback=36):
    """
    Rolling walk-forward backtest.
    At each month, train on past `lookback` months, apply weights.
    Returns monthly P&L series for each portfolio method.
    """
    T, N  = returns.shape
    dates = returns.index
    methods = ["ew","mvo","minvar","hrp"]
    port_rets = {m: [] for m in methods}
    port_dates= []

    for i in range(lookback, T):
        window  = returns.iloc[i-lookback:i]
        cov     = window.cov().values
        next_r  = returns.iloc[i].values

        # Hierarchical clustering for HRP
        corr_w = window.corr().values
        dist_w = np.sqrt(np.clip(0.5*(1-corr_w), 0, 1))
        np.fill_diagonal(dist_w, 0)
        cond_w = squareform(dist_w, checks=False)
        try:
            Z_w = linkage(cond_w, method="ward")
        except Exception:
            Z_w = None

        w_ew     = equal_weight(window)
        w_minvar = min_variance(cov)
        w_mvo    = mean_variance(window, cov)
        w_hrp    = hrp_weights(window, Z_w) if Z_w is not None else w_ew

        port_rets["ew"].append(float(w_ew @ next_r))
        port_rets["mvo"].append(float(w_mvo @ next_r))
        port_rets["minvar"].append(float(w_minvar @ next_r))
        port_rets["hrp"].append(float(w_hrp @ next_r))
        port_dates.append(dates[i])

    return port_rets, port_dates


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
        "sortino":      round(ann/dv, 3) if dv>0 else 0,
        "max_drawdown": round(float(np.min(dd)*100), 2),
        "n_months":     len(r),
    }


def rolling_sharpe(r_list, window=12):
    r  = np.array(r_list)
    rs = []
    for i in range(window, len(r)+1):
        w   = r[i-window:i]
        ann = float(np.mean(w)*12)
        vol = float(np.std(w,ddof=1)*np.sqrt(12))
        rs.append(round(ann/vol, 3) if vol>0 else 0)
    return rs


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

def run_unsupervised():
    print("\n=== Data-Driven Risk Factors & Asset Allocation ===")

    # 1. Data
    print("\n  [1/6] Fetching data...")
    prices = fetch_prices(YEARS)
    available = [t for t in TICKERS if t in prices.columns]
    if len(available) < 6:
        raise ValueError(f"Only {len(available)} assets.")
    prices  = prices[available]
    returns = monthly_returns(prices)
    T, N    = returns.shape
    asset_names = {t: ASSETS.get(t,t) for t in available}
    print(f"  {N} assets, {T} months")

    # 2. PCA
    print("\n  [2/6] PCA...")
    pca_result = run_pca(returns)

    # 3. Hierarchical clustering
    print("  [3/6] Hierarchical clustering...")
    hier_result = run_hierarchical(returns)

    # 4. K-Means
    print("  [4/6] K-Means...")
    km_result = run_kmeans(returns, pca_result["loadings"])

    # 5. DBSCAN
    print("  [5/6] DBSCAN...")
    db_result = run_dbscan(returns, pca_result["loadings"])

    # 6. Portfolio construction + backtest
    print("\n  [6/6] Portfolio construction + backtest...")
    cov = returns.cov().values

    # Final weights using all data
    corr    = returns.corr().values
    dist    = np.sqrt(np.clip(0.5*(1-corr), 0, 1))
    np.fill_diagonal(dist, 0)
    Z_full  = linkage(squareform(dist, checks=False), method="ward")

    w_ew     = equal_weight(returns)
    w_minvar = min_variance(cov)
    w_mvo    = mean_variance(returns, cov)
    w_hrp    = hrp_weights(returns, Z_full)

    weights = {
        "ew":     [round(float(w),4) for w in w_ew],
        "minvar": [round(float(w),4) for w in w_minvar],
        "mvo":    [round(float(w),4) for w in w_mvo],
        "hrp":    [round(float(w),4) for w in w_hrp],
        "assets": available,
        "names":  [asset_names.get(t,t) for t in available],
    }

    # Efficient frontier
    ef = efficient_frontier(returns, cov)

    # Backtest
    port_rets, port_dates = backtest_portfolios(returns, lookback=36)
    metrics = {m: perf(port_rets[m]) for m in port_rets}
    dates_str = [d.strftime("%Y-%m-%d") for d in port_dates]

    # Equity curves (indexed to 100)
    curves = {}
    for m in port_rets:
        r = np.array(port_rets[m])
        curves[m] = (np.cumprod(1+r)*100).tolist()

    # Rolling Sharpe (12-month)
    rs_window = 12
    roll_sharpe = {}
    for m in port_rets:
        rs = rolling_sharpe(port_rets[m], rs_window)
        roll_sharpe[m] = rs
    rs_dates = dates_str[rs_window:]

    # PCA asset scatter (PC1 vs PC2, colour by K-Means cluster)
    pc_scores_asset = np.array(pca_result["loadings"])
    pc1 = [round(float(v),4) for v in pc_scores_asset[:,0]]
    pc2 = [round(float(v),4) for v in pc_scores_asset[:,1]] if pc_scores_asset.shape[1]>1 else [0]*N

    print(f"\n  HRP:    Sharpe={metrics['hrp'].get('sharpe',0):.3f}  CAGR={metrics['hrp'].get('cagr',0):.1f}%  MaxDD={metrics['hrp'].get('max_drawdown',0):.1f}%")
    print(f"  MVO:    Sharpe={metrics['mvo'].get('sharpe',0):.3f}  CAGR={metrics['mvo'].get('cagr',0):.1f}%  MaxDD={metrics['mvo'].get('max_drawdown',0):.1f}%")
    print(f"  MinVar: Sharpe={metrics['minvar'].get('sharpe',0):.3f}  CAGR={metrics['minvar'].get('cagr',0):.1f}%  MaxDD={metrics['minvar'].get('max_drawdown',0):.1f}%")
    print(f"  EW:     Sharpe={metrics['ew'].get('sharpe',0):.3f}  CAGR={metrics['ew'].get('cagr',0):.1f}%  MaxDD={metrics['ew'].get('max_drawdown',0):.1f}%")

    return sanitise({
        "run_date":     datetime.today().strftime("%Y-%m-%d"),
        "assets":       available,
        "asset_names":  asset_names,
        "n_assets":     N,
        "n_months":     T,

        "pca":  pca_result,
        "hier": hier_result,
        "kmeans": km_result,
        "dbscan": db_result,

        "weights":       weights,
        "efficient_frontier": ef,
        "metrics":       metrics,
        "dates":         dates_str,
        "curves":        curves,
        "roll_sharpe":   roll_sharpe,
        "rs_dates":      rs_dates,

        "pc_scatter": {
            "pc1":    pc1,
            "pc2":    pc2,
            "assets": available,
            "names":  [asset_names.get(t,t) for t in available],
            "kmeans_labels": km_result["labels"],
        },
    })


if __name__ == "__main__":
    result = run_unsupervised()
    print("\n  ✓ Done. Visit http://localhost:5000/unsupervised\n")
