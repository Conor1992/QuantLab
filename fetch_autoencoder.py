"""
fetch_autoencoder.py
--------------------
CostelloeLabs — Autoencoders for Conditional Risk Factors & Asset Pricing

Uses PyTorch — works on Python 3.9+ Windows/Mac/Linux.
Install: pip install torch

Theory draws from:
  - Kelly, Pruitt & Su (2019) — "Characteristics Are Covariances"
  - Gu, Kelly & Xiu (2021)   — "Autoencoder Asset Pricing Models"
  - Baldi & Hornik (1989)    — linear AE = PCA (formal proof)
  - Fama & French (1993)     — benchmark factor model we extend

Three architectures:
  1. Linear Autoencoder  — PCA baseline (linear encoder + decoder)
  2. Nonlinear Autoencoder — ELU activations, L2 reg, deeper bottleneck
  3. Conditional Autoencoder — factor loadings vary with characteristics
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
np.random.seed(42)


# ─────────────────────────────────────────────
# UNIVERSE
# ─────────────────────────────────────────────

ASSETS = {
    "SPY":"S&P 500","XLK":"Technology","XLF":"Financials","XLE":"Energy",
    "XLV":"Healthcare","XLI":"Industrials","XLY":"Cons Disc","XLP":"Cons Staples",
    "XLU":"Utilities","XLB":"Materials","TLT":"Long Bonds","GLD":"Gold",
    "EEM":"Emerging Mkts","EFA":"Intl Dev",
}
TICKERS   = list(ASSETS.keys())
N_FACTORS = 3
YEARS     = 7
EPOCHS    = 200
BATCH     = 16
LR        = 1e-3
PATIENCE  = 25    # early stopping


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

def fetch_data(years=YEARS):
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


def prepare_returns(prices):
    return prices.resample("ME").last().pct_change().dropna()


def compute_characteristics(prices, returns):
    """3 characteristics per asset: momentum, volatility, reversal."""
    monthly_p = prices.resample("ME").last()
    char_list = []
    for t in returns.columns:
        p = prices[t].dropna()
        r = np.log(p/p.shift(1)).dropna()
        mom = (monthly_p[t]/monthly_p[t].shift(12)-1).reindex(returns.index).fillna(0)
        vol = (r.rolling(21,min_periods=10).std()*np.sqrt(252)).resample("ME").last().reindex(returns.index).fillna(0)
        rev = monthly_p[t].pct_change().reindex(returns.index).fillna(0)
        char_list.append(pd.DataFrame({"mom":mom,"vol":vol,"rev":rev}))
    # Stack: T × (N*3)
    char_mat = np.concatenate([c.values for c in char_list], axis=1).astype(float)
    return char_mat


# ─────────────────────────────────────────────
# PYTORCH MODELS
# ─────────────────────────────────────────────

class LinearAE(nn.Module):
    """Linear autoencoder = PCA. No activations."""
    def __init__(self, n_assets, n_factors):
        super().__init__()
        self.encoder = nn.Linear(n_assets, n_factors, bias=False)
        self.decoder = nn.Linear(n_factors, n_assets, bias=False)
    def forward(self, x):
        return self.decoder(self.encoder(x))
    def encode(self, x):
        return self.encoder(x)


class NonlinearAE(nn.Module):
    """Nonlinear autoencoder with ELU activations."""
    def __init__(self, n_assets, n_factors):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_assets, 32), nn.ELU(),
            nn.Linear(32, 16),       nn.ELU(),
            nn.Linear(16, n_factors),
        )
        self.decoder = nn.Sequential(
            nn.Linear(n_factors, 16), nn.ELU(),
            nn.Linear(16, 32),        nn.ELU(),
            nn.Linear(32, n_assets),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))
    def encode(self, x):
        return self.encoder(x)


class ConditionalAE(nn.Module):
    """
    Conditional autoencoder: factor loadings vary with asset characteristics.
    Encoder input: [returns (N), characteristics (N*3)]
    """
    def __init__(self, n_assets, n_chars_total, n_factors):
        super().__init__()
        # Characteristics branch
        self.char_net = nn.Sequential(
            nn.Linear(n_chars_total, 32), nn.ELU(),
            nn.Linear(32, 16),            nn.ELU(),
        )
        # Encoder: returns + char embedding → factors
        self.enc = nn.Sequential(
            nn.Linear(n_assets + 16, 32), nn.ELU(),
            nn.Linear(32, n_factors),
        )
        # Decoder: factors + char embedding → returns
        self.dec = nn.Sequential(
            nn.Linear(n_factors + 16, 32), nn.ELU(),
            nn.Linear(32, n_assets),
        )
    def forward(self, x_ret, x_char):
        cemb = self.char_net(x_char)
        fac  = self.enc(torch.cat([x_ret, cemb], dim=1))
        recon= self.dec(torch.cat([fac, cemb], dim=1))
        return recon
    def encode(self, x_ret, x_char):
        cemb = self.char_net(x_char)
        return self.enc(torch.cat([x_ret, cemb], dim=1))


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def train_model(model, train_inputs, val_inputs,
                epochs=EPOCHS, lr=LR, patience=PATIENCE, l2=1e-4):
    """
    Generic training loop with early stopping.
    train_inputs / val_inputs: list of tensors (single-element for simple AE,
    two-element [returns, chars] for conditional AE).
    Target is always the first element (returns).
    """
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    criterion = nn.MSELoss()

    # Build datasets
    train_ds = TensorDataset(*train_inputs)
    val_ds   = TensorDataset(*val_inputs)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=len(val_ds))

    is_cond = len(train_inputs) > 1
    train_hist, val_hist = [], []
    best_val, wait, best_state = float("inf"), 0, None

    for epoch in range(epochs):
        model.train()
        ep_loss = 0
        for batch in train_dl:
            optimizer.zero_grad()
            if is_cond:
                out  = model(batch[0], batch[1])
            else:
                out  = model(batch[0])
            loss = criterion(out, batch[0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item() * len(batch[0])
        ep_loss /= len(train_ds)

        model.eval()
        with torch.no_grad():
            vb = next(iter(val_dl))
            if is_cond:
                v_out  = model(vb[0], vb[1])
            else:
                v_out  = model(vb[0])
            v_loss = criterion(v_out, vb[0]).item()

        train_hist.append(round(ep_loss, 6))
        val_hist.append(round(v_loss, 6))

        # Early stopping
        if v_loss < best_val - 1e-6:
            best_val = v_loss
            wait = 0
            best_state = {k: v.clone() for k,v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)

    return train_hist, val_hist


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def reconstruction_r2(model, inputs):
    model.eval()
    with torch.no_grad():
        x = inputs[0]
        if len(inputs) > 1:
            pred = model(inputs[0], inputs[1])
        else:
            pred = model(inputs[0])
    y_true = x.numpy(); y_pred = pred.numpy()
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return float(1 - ss_res/ss_tot) if ss_tot > 0 else 0


def extract_factors(model, inputs):
    model.eval()
    with torch.no_grad():
        if len(inputs) > 1:
            fac = model.encode(inputs[0], inputs[1])
        else:
            fac = model.encode(inputs[0])
    return fac.numpy()


def price_assets(factors, returns_arr):
    """OLS: regress each asset on K factors. Returns alphas, betas, R²."""
    T, N = returns_arr.shape
    K    = factors.shape[1]
    X    = np.column_stack([np.ones(T), factors])
    alphas = np.zeros(N); betas = np.zeros((N, K)); r2 = np.zeros(N)
    for i in range(N):
        y = returns_arr[:, i]
        try:
            b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        except Exception: continue
        alphas[i] = b[0]; betas[i] = b[1:]
        yhat = X @ b
        ss_res = np.sum((y-yhat)**2); ss_tot = np.sum((y-np.mean(y))**2)
        r2[i] = float(1 - ss_res/ss_tot) if ss_tot > 0 else 0
    return alphas, betas, r2


def sanitise(obj):
    if isinstance(obj, dict):   return {k: sanitise(v) for k,v in obj.items()}
    if isinstance(obj, list):   return [sanitise(v) for v in obj]
    if isinstance(obj, float):  return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj); return None if (math.isnan(f) or math.isinf(f)) else f
    return obj


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_autoencoders():
    print("\n=== Autoencoders for Risk Factor Discovery (PyTorch) ===")

    # 1. Data
    print("\n  [1/5] Fetching data...")
    prices   = fetch_data(YEARS)
    available = [t for t in prices.columns if t in TICKERS]
    if len(available) < 6:
        raise ValueError(f"Only {len(available)} assets available.")
    prices = prices[available]
    returns = prepare_returns(prices)
    T, N    = returns.shape
    print(f"  {N} assets, {T} monthly observations")

    # Normalise
    sc      = StandardScaler()
    ret_arr = sc.fit_transform(returns.values.astype(float))

    split   = int(T * 0.8)
    X_tr    = torch.tensor(ret_arr[:split], dtype=torch.float32)
    X_te    = torch.tensor(ret_arr[split:], dtype=torch.float32)
    X_all   = torch.tensor(ret_arr, dtype=torch.float32)

    # 2. Characteristics
    print("\n  [2/5] Computing characteristics...")
    char_mat = compute_characteristics(prices, returns)
    cs       = StandardScaler()
    char_norm= cs.fit_transform(char_mat)
    C_tr     = torch.tensor(char_norm[:split], dtype=torch.float32)
    C_te     = torch.tensor(char_norm[split:], dtype=torch.float32)
    C_all    = torch.tensor(char_norm, dtype=torch.float32)
    n_chars_total = char_mat.shape[1]

    # 3. Train
    print("\n  [3/5] Training three autoencoders (PyTorch)...")

    print("    Linear AE...")
    lin = LinearAE(N, N_FACTORS)
    lin_tr, lin_val = train_model(lin, [X_tr], [X_te])

    print("    Nonlinear AE...")
    nl  = NonlinearAE(N, N_FACTORS)
    nl_tr, nl_val   = train_model(nl,  [X_tr], [X_te])

    print("    Conditional AE...")
    cond = ConditionalAE(N, n_chars_total, N_FACTORS)
    cond_tr, cond_val = train_model(cond, [X_tr, C_tr], [X_te, C_te])

    # 4. Evaluate
    print("\n  [4/5] Evaluating...")
    lin_r2   = reconstruction_r2(lin,  [X_te])
    nl_r2    = reconstruction_r2(nl,   [X_te])
    cond_r2  = reconstruction_r2(cond, [X_te, C_te])

    lin_fac   = extract_factors(lin,  [X_all])
    nl_fac    = extract_factors(nl,   [X_all])
    cond_fac  = extract_factors(cond, [X_all, C_all])

    raw_ret = returns.values.astype(float)
    _, lin_betas,  lin_ar2  = price_assets(lin_fac,  raw_ret)
    _, nl_betas,   nl_ar2   = price_assets(nl_fac,   raw_ret)
    _, cond_betas, cond_ar2 = price_assets(cond_fac, raw_ret)

    print(f"  Linear AE    recon R²={lin_r2:.4f}  asset R²={np.mean(lin_ar2):.4f}")
    print(f"  Nonlinear AE recon R²={nl_r2:.4f}  asset R²={np.mean(nl_ar2):.4f}")
    print(f"  Conditional  recon R²={cond_r2:.4f}  asset R²={np.mean(cond_ar2):.4f}")

    # 5. Package
    print("\n  [5/5] Packaging results...")
    dates_str = returns.index.strftime("%Y-%m-%d").tolist()
    step = max(1, T//300)

    factor_stats = {}
    for name, facs in [("linear",lin_fac),("nonlinear",nl_fac),("conditional",cond_fac)]:
        factor_stats[name] = {
            "autocorr": [round(float(np.corrcoef(facs[:-1,k],facs[1:,k])[0,1]),4)
                         for k in range(N_FACTORS)],
        }

    # Pad histories to same length for chart
    max_len = max(len(lin_tr), len(nl_tr), len(cond_tr))
    def pad(arr): return arr + [None]*(max_len-len(arr))

    return sanitise({
        "run_date":   datetime.today().strftime("%Y-%m-%d"),
        "n_assets":   N, "n_factors": N_FACTORS,
        "n_months":   T, "train_split": split,
        "assets":     available,
        "asset_names":{t: ASSETS.get(t,t) for t in available},

        "metrics": {
            "linear":      {"recon_r2": round(lin_r2,4),  "avg_asset_r2": round(float(np.mean(lin_ar2)),4)},
            "nonlinear":   {"recon_r2": round(nl_r2,4),   "avg_asset_r2": round(float(np.mean(nl_ar2)),4)},
            "conditional": {"recon_r2": round(cond_r2,4), "avg_asset_r2": round(float(np.mean(cond_ar2)),4)},
        },

        "training_history": {
            "lin_train":  pad(lin_tr),   "lin_val":   pad(lin_val),
            "nl_train":   pad(nl_tr),    "nl_val":    pad(nl_val),
            "cond_train": pad(cond_tr),  "cond_val":  pad(cond_val),
        },

        "factors": {
            "dates":       dates_str[::step],
            "linear":      lin_fac[::step].tolist(),
            "nonlinear":   nl_fac[::step].tolist(),
            "conditional": cond_fac[::step].tolist(),
        },

        "factor_stats": factor_stats,

        "asset_r2": {
            "assets":     [ASSETS.get(t,t) for t in available],
            "linear":     [round(float(v),4) for v in lin_ar2],
            "nonlinear":  [round(float(v),4) for v in nl_ar2],
            "conditional":[round(float(v),4) for v in cond_ar2],
        },

        "betas": {
            "assets":  [ASSETS.get(t,t) for t in available],
            "factors": [f"Factor {k+1}" for k in range(N_FACTORS)],
            "betas":   [[round(float(lin_betas[i,k]),4) for k in range(N_FACTORS)]
                        for i in range(N)],
        },
    })


if __name__ == "__main__":
    result = run_autoencoders()
    print("\n  ✓ Done. Visit http://localhost:5000/autoencoders\n")
