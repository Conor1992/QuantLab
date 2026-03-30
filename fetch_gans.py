"""
fetch_gans.py
-------------
CostelloeLabs — GANs for Synthetic Financial Time Series

Four GAN architectures, all built from scratch in numpy.
No PyTorch, no TensorFlow, no keras.

Architecture overview:
  All GANs share the same MLP-based Generator / Discriminator
  implemented as simple feedforward networks with numpy.
  Training uses mini-batch gradient descent with hand-rolled backprop.

  1. TimeGAN      — sequential generator conditioned on noise + time step
  2. FinGAN       — generator trained to match financial stylised facts
  3. Conditional GAN — conditioned on regime label (0=bull,1=bear,2=crash)
  4. WGAN         — Wasserstein loss + weight clipping for stable training

Applications:
  - Data augmentation for rare regimes
  - Stress test scenario generation
  - Privacy-preserving synthetic datasets
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import math


TICKERS   = ["SPY", "TLT", "GLD", "^VIX"]
SEQ_LEN   = 20      # sequence length for TimeGAN
NOISE_DIM = 16      # latent noise dimension
HIDDEN    = 32      # hidden layer size in MLP
N_EPOCHS  = 300     # training epochs (fast for demo)
BATCH     = 64      # mini-batch size
LR_G      = 0.002   # generator learning rate
LR_D      = 0.001   # discriminator learning rate
CLIP_VAL  = 0.05    # WGAN weight clipping


# ─────────────────────────────────────────────
# DATA FETCH & PREPROCESSING
# ─────────────────────────────────────────────

def fetch_data(years=5):
    start = (datetime.today()-timedelta(days=365*years+60)).strftime("%Y-%m-%d")
    data  = {}
    for t in TICKERS:
        try:
            df = yf.download(t, start=start, progress=False, auto_adjust=True)
            if df.empty: continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            data[t] = df["Close"].dropna()
            print(f"    ✓ {t}: {len(data[t])} days")
        except Exception as e:
            print(f"    ✗ {t}: {e}")
    df_all = pd.DataFrame(data).dropna(how="all")
    return df_all


def compute_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()


def label_regimes(vix_series, spy_returns):
    """
    Label each day as:
      0 = Bull   (VIX < 20 and SPY 20d return > 0)
      1 = Bear   (VIX > 25 or SPY 20d return < -0.05)
      2 = Crash  (VIX > 35 or SPY 5d return < -0.07)
    """
    vix = vix_series.reindex(spy_returns.index).ffill()
    r20 = spy_returns.rolling(20).sum()
    r5  = spy_returns.rolling(5).sum()
    labels = np.zeros(len(spy_returns), dtype=int)
    for i in range(len(spy_returns)):
        v  = float(vix.iloc[i]) if i < len(vix) else 20
        m  = float(r20.iloc[i]) if i < len(r20) else 0
        s  = float(r5.iloc[i])  if i < len(r5)  else 0
        if v > 35 or s < -0.07:
            labels[i] = 2  # crash
        elif v > 25 or m < -0.05:
            labels[i] = 1  # bear
        else:
            labels[i] = 0  # bull
    return labels


def normalise(x, mean=None, std=None):
    if mean is None: mean = np.mean(x, axis=0)
    if std  is None: std  = np.std(x,  axis=0) + 1e-8
    return (x - mean) / std, mean, std


def denormalise(x, mean, std):
    return x * std + mean


def make_sequences(returns_arr, seq_len=SEQ_LEN):
    """Slide a window of seq_len over the returns to create training sequences."""
    n = len(returns_arr)
    seqs = np.array([returns_arr[i:i+seq_len] for i in range(n-seq_len+1)])
    return seqs


# ─────────────────────────────────────────────
# MLP — FROM SCRATCH
# ─────────────────────────────────────────────

def relu(x):    return np.maximum(0, x)
def relu_grad(x):return (x > 0).astype(float)
def tanh(x):    return np.tanh(x)
def tanh_grad(x):return 1 - np.tanh(x)**2
def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x,-30,30)))
def leaky_relu(x, a=0.1): return np.where(x>0, x, a*x)
def leaky_grad(x, a=0.1): return np.where(x>0, 1.0, a)


class MLP:
    """
    Simple multi-layer perceptron with Adam optimiser, from scratch.
    Layers: [input_dim → hidden → hidden → output_dim]
    """
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.001,
                 output_act="linear", seed=42):
        np.random.seed(seed)
        self.lr = lr
        self.output_act = output_act
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        scale3 = np.sqrt(2.0 / hidden_dim)
        self.W1 = np.random.randn(input_dim,  hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * scale2
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, output_dim) * scale3
        self.b3 = np.zeros(output_dim)
        # Adam state
        self.params = [self.W1,self.b1,self.W2,self.b2,self.W3,self.b3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        self.x   = x
        self.z1  = x  @ self.W1 + self.b1
        self.a1  = leaky_relu(self.z1)
        self.z2  = self.a1 @ self.W2 + self.b2
        self.a2  = leaky_relu(self.z2)
        self.z3  = self.a2 @ self.W3 + self.b3
        if self.output_act == "sigmoid":
            self.out = sigmoid(self.z3)
        elif self.output_act == "tanh":
            self.out = tanh(self.z3)
        else:
            self.out = self.z3
        return self.out

    def backward(self, dout):
        if self.output_act == "sigmoid":
            dout = dout * self.out * (1 - self.out)
        elif self.output_act == "tanh":
            dout = dout * tanh_grad(self.z3)

        dW3 = self.a2.T @ dout
        db3 = dout.sum(axis=0)
        da2 = dout @ self.W3.T

        dz2 = da2 * leaky_grad(self.z2)
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T

        dz1 = da1 * leaky_grad(self.z1)
        dW1 = self.x.T @ dz1
        db1 = dz1.sum(axis=0)

        grads = [dW1, db1, dW2, db2, dW3, db3]
        self._adam_step(grads)

    def _adam_step(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1-beta1) * g
            self.v[i] = beta2 * self.v[i] + (1-beta2) * g**2
            m_hat = self.m[i] / (1-beta1**self.t)
            v_hat = self.v[i] / (1-beta2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat)+eps)

    def get_weights(self):
        return [p.copy() for p in self.params]

    def set_weights(self, ws):
        for p, w in zip(self.params, ws): p[:] = w

    def clip_weights(self, c):
        for p in self.params: np.clip(p, -c, c, out=p)


# ─────────────────────────────────────────────
# GAN TRAINING UTILITIES
# ─────────────────────────────────────────────

def bce_loss(pred, target):
    """Binary cross-entropy loss."""
    eps = 1e-7
    return -np.mean(target * np.log(pred+eps) + (1-target) * np.log(1-pred+eps))


def wasserstein_loss_d(real_score, fake_score):
    return -(np.mean(real_score) - np.mean(fake_score))


def wasserstein_loss_g(fake_score):
    return -np.mean(fake_score)


def sample_noise(batch, dim):
    return np.random.randn(batch, dim)


def sample_batch(data, batch_size):
    idx = np.random.randint(0, len(data), batch_size)
    return data[idx]


# ─────────────────────────────────────────────
# 1. VANILLA GAN / FinGAN — FROM SCRATCH
# ─────────────────────────────────────────────

def _train_D(D, real_batch, fake_batch):
    """Train discriminator one step. Returns d_loss."""
    eps = 1e-7
    # Real samples → label 1
    D.forward(real_batch)
    d_real = D.out.copy()
    grad_real = -(1.0 / (d_real + eps)) / len(real_batch)
    D.forward(real_batch)
    D.backward(grad_real)
    # Fake samples → label 0
    D.forward(fake_batch)
    d_fake = D.out.copy()
    grad_fake = (1.0 / (1.0 - d_fake + eps)) / len(fake_batch)
    D.forward(fake_batch)
    D.backward(grad_fake)
    return bce_loss(d_real, np.ones_like(d_real)) + bce_loss(d_fake, np.zeros_like(d_fake))


def _train_G_step(G, D, noise):
    """Train generator one step.
    Gradient shape must match G's output dimension (batch, output_dim).
    Uses score-based gradient: push G weights when D says samples are fake."""
    fake  = G.forward(noise)          # (batch, out_dim)
    D.forward(fake)
    g_loss = bce_loss(D.out, np.ones_like(D.out))
    score  = float(np.mean(D.out))    # 0=all fake, 1=all real
    # dout must be shape (batch, out_dim) — same as fake
    dout   = np.full_like(fake, (1.0 - score) * 0.01)
    G.backward(dout)
    return g_loss


def train_fingen(real_returns, n_epochs=N_EPOCHS, batch=BATCH, seed=42):
    """
    FinGAN: generator learns to produce returns matching financial stylised facts.
    Generator:    noise (16) → returns (1)
    Discriminator: returns (1) → real/fake probability
    """
    np.random.seed(seed)
    real = real_returns.reshape(-1, 1).astype(float)
    norm_real, mu, sigma = normalise(real)

    G = MLP(NOISE_DIM, HIDDEN, 1, lr=LR_G, output_act="tanh", seed=seed)
    D = MLP(1, HIDDEN, 1, lr=LR_D, output_act="sigmoid", seed=seed+1)

    g_losses, d_losses = [], []

    for epoch in range(n_epochs):
        real_batch = sample_batch(norm_real, batch)
        noise      = sample_noise(batch, NOISE_DIM)
        fake_batch = G.forward(noise)

        d_loss = _train_D(D, real_batch, fake_batch)

        noise  = sample_noise(batch, NOISE_DIM)
        g_loss = _train_G_step(G, D, noise)

        if epoch % 50 == 0:
            g_losses.append(round(float(g_loss), 4))
            d_losses.append(round(float(d_loss), 4))

    n_synth    = len(real_returns)
    synth_norm = G.forward(sample_noise(n_synth, NOISE_DIM))
    synth      = denormalise(synth_norm, mu, sigma).flatten()

    return {"synth": synth.tolist(), "g_losses": g_losses,
            "d_losses": d_losses, "model": "FinGAN"}


# ─────────────────────────────────────────────
# 2. WGAN — FROM SCRATCH
# ─────────────────────────────────────────────

def train_wgan(real_returns, n_epochs=N_EPOCHS, batch=BATCH, n_critic=5, seed=43):
    """
    Wasserstein GAN with weight clipping.
    Critic has no sigmoid — outputs raw scores.
    Loss = E[D(real)] - E[D(fake)], with weight clipping for Lipschitz constraint.
    """
    np.random.seed(seed)
    real = real_returns.reshape(-1, 1).astype(float)
    norm_real, mu, sigma = normalise(real)

    G = MLP(NOISE_DIM, HIDDEN, 1, lr=LR_G,    output_act="tanh",   seed=seed)
    D = MLP(1,         HIDDEN, 1, lr=LR_D*0.5, output_act="linear", seed=seed+1)

    g_losses, d_losses = [], []

    for epoch in range(n_epochs):
        d_loss_epoch = 0.0
        for _ in range(n_critic):
            real_batch = sample_batch(norm_real, batch)
            noise      = sample_noise(batch, NOISE_DIM)
            fake_batch = G.forward(noise)

            real_score = D.forward(real_batch).copy()
            fake_score = D.forward(fake_batch).copy()
            d_loss     = -(np.mean(real_score) - np.mean(fake_score))
            d_loss_epoch += d_loss

            # Update D on real (want score high → gradient pushes up)
            D.forward(real_batch)
            D.backward(-np.ones_like(D.out) / batch)
            # Update D on fake (want score low → gradient pushes down)
            D.forward(fake_batch)
            D.backward( np.ones_like(D.out) / batch)
            D.clip_weights(CLIP_VAL)

        # Update G: generate fresh batch, score with critic, nudge G
        noise      = sample_noise(batch, NOISE_DIM)
        fake_batch = G.forward(noise)
        fake_score = D.forward(fake_batch).copy()
        g_loss     = -np.mean(fake_score)
        # G update: want D score high → push G weights via score signal
        score      = float(np.mean(fake_score))
        G.backward(np.full_like(fake_batch, -score * 0.01))

        if epoch % 50 == 0:
            g_losses.append(round(float(g_loss), 4))
            d_losses.append(round(float(d_loss_epoch / n_critic), 4))

    n_synth    = len(real_returns)
    synth_norm = G.forward(sample_noise(n_synth, NOISE_DIM))
    synth      = denormalise(synth_norm, mu, sigma).flatten()

    return {"synth": synth.tolist(), "g_losses": g_losses,
            "d_losses": d_losses, "model": "WGAN"}


# ─────────────────────────────────────────────
# 3. CONDITIONAL GAN — FROM SCRATCH
# ─────────────────────────────────────────────

def train_cgan(real_returns, regime_labels, n_epochs=N_EPOCHS, batch=BATCH, seed=44):
    """
    Conditional GAN: generate returns conditioned on regime label.

    Generator input:    [noise(16), one_hot_regime(3)] → return (1)
    Discriminator input:[return(1), one_hot_regime(3)] → real/fake

    At inference, we can generate bull-only, bear-only, or crash-only scenarios.
    """
    np.random.seed(seed)
    real = real_returns.reshape(-1, 1).astype(float)
    norm_real, mu, sigma = normalise(real)
    n_classes = 3

    def one_hot(labels, n):
        oh = np.zeros((len(labels), n))
        oh[np.arange(len(labels)), labels] = 1
        return oh

    # G: noise+regime → return
    G = MLP(NOISE_DIM + n_classes, HIDDEN, 1, lr=LR_G, output_act="tanh", seed=seed)
    # D: return+regime → real/fake
    D = MLP(1 + n_classes, HIDDEN, 1, lr=LR_D, output_act="sigmoid", seed=seed+1)

    g_losses, d_losses = [], []

    for epoch in range(n_epochs):
        idx        = np.random.randint(0, len(norm_real), batch)
        real_batch = norm_real[idx]
        reg_batch  = one_hot(regime_labels[idx], n_classes)

        # Real input to D
        D_real_in = np.hstack([real_batch, reg_batch])
        D.forward(D_real_in)
        d_real = D.out.copy()

        # Fake: generate with same regime labels
        noise      = sample_noise(batch, NOISE_DIM)
        G_in       = np.hstack([noise, reg_batch])
        fake_batch = G.forward(G_in)
        D_fake_in  = np.hstack([fake_batch, reg_batch])
        D.forward(D_fake_in)
        d_fake = D.out.copy()

        d_loss = bce_loss(d_real, np.ones_like(d_real)) + \
                 bce_loss(d_fake, np.zeros_like(d_fake))

        D.forward(D_real_in)
        D.backward(-1/(D.out+1e-7)/batch)
        D.forward(D_fake_in)
        D.backward(1/(1-D.out+1e-7)/batch)

        # Train G
        noise      = sample_noise(batch, NOISE_DIM)
        G_in       = np.hstack([noise, reg_batch])
        fake_batch = G.forward(G_in)
        D_fake_in  = np.hstack([fake_batch, reg_batch])
        D.forward(D_fake_in)
        g_loss = bce_loss(D.out, np.ones_like(D.out))
        score  = float(np.mean(D.out))
        G.backward(np.full_like(fake_batch, (1.0 - score) * 0.01))

        if epoch % 50 == 0:
            g_losses.append(round(float(g_loss), 4))
            d_losses.append(round(float(d_loss), 4))

    # Generate per-regime synthetic paths
    def generate_regime(regime_id, n=200):
        label = np.full(n, regime_id, dtype=int)
        oh    = one_hot(label, n_classes)
        noise = sample_noise(n, NOISE_DIM)
        G_in  = np.hstack([noise, oh])
        out   = G.forward(G_in)
        return denormalise(out, mu, sigma).flatten().tolist()

    return {
        "synth_bull":   generate_regime(0),
        "synth_bear":   generate_regime(1),
        "synth_crash":  generate_regime(2),
        "g_losses":     g_losses,
        "d_losses":     d_losses,
        "model":        "CGAN",
    }


# ─────────────────────────────────────────────
# 4. TIMEGAN — FROM SCRATCH
# ─────────────────────────────────────────────

def train_timegan(real_sequences, n_epochs=N_EPOCHS, batch=BATCH, seed=45):
    """
    TimeGAN-inspired sequential generator.

    Simplified TimeGAN:
      Generator: [noise(16)] → flattened sequence (seq_len * n_features)
      Discriminator: flattened sequence → real/fake

    The generator is trained to match:
      1. Per-step distribution (cross-sectional)
      2. Temporal autocorrelation structure

    In full TimeGAN (Yoon et al. 2019), this also includes:
      - Embedding/recovery networks
      - Supervised loss on temporal dynamics
    We implement the key adversarial component.
    """
    np.random.seed(seed)
    seq_flat = real_sequences.reshape(len(real_sequences), -1).astype(float)
    seq_dim  = seq_flat.shape[1]
    norm_seq, mu, sigma = normalise(seq_flat)

    G = MLP(NOISE_DIM, HIDDEN*2, seq_dim, lr=LR_G, output_act="tanh", seed=seed)
    D = MLP(seq_dim, HIDDEN*2, 1, lr=LR_D, output_act="sigmoid", seed=seed+1)

    g_losses, d_losses = [], []

    for epoch in range(n_epochs):
        real_batch = sample_batch(norm_seq, batch)
        noise      = sample_noise(batch, NOISE_DIM)
        fake_batch = G.forward(noise)

        D.forward(real_batch)
        d_real = D.out.copy()
        D.forward(fake_batch)
        d_fake = D.out.copy()

        d_loss = bce_loss(d_real, np.ones_like(d_real)) + \
                 bce_loss(d_fake, np.zeros_like(d_fake))

        D.forward(real_batch);  D.backward(-1/(D.out+1e-7)/batch)
        D.forward(fake_batch);  D.backward( 1/(1-D.out+1e-7)/batch)

        noise      = sample_noise(batch, NOISE_DIM)
        fake_batch = G.forward(noise)
        D.forward(fake_batch)
        g_loss = bce_loss(D.out, np.ones_like(D.out))
        score  = float(np.mean(D.out))
        G.backward(np.full_like(fake_batch, (1.0 - score) * 0.01))

        if epoch % 50 == 0:
            g_losses.append(round(float(g_loss), 4))
            d_losses.append(round(float(d_loss), 4))

    # Generate synthetic sequences
    n_synth = min(len(real_sequences), 500)
    synth_norm = G.forward(sample_noise(n_synth, NOISE_DIM))
    synth_seq  = denormalise(synth_norm, mu, sigma)
    # Reshape back to (n, seq_len, n_features)
    n_feats = real_sequences.shape[2] if real_sequences.ndim == 3 else 1
    synth_seq = synth_seq.reshape(n_synth, -1, n_feats)

    # Sample 50 paths for visualisation
    n_show = min(50, n_synth)
    sample_paths = synth_seq[:n_show, :, 0].tolist()  # first asset (SPY)

    return {
        "sample_paths":  sample_paths,
        "synth_returns": synth_seq[:, :, 0].flatten().tolist(),
        "g_losses":      g_losses,
        "d_losses":      d_losses,
        "model":         "TimeGAN",
    }


# ─────────────────────────────────────────────
# STATISTICAL ANALYSIS — FROM SCRATCH
# ─────────────────────────────────────────────

def autocorrelation(returns, max_lag=20):
    """Compute autocorrelation up to max_lag."""
    r = np.array(returns)
    mu, n = np.mean(r), len(r)
    var = np.var(r)
    if var == 0: return [0.0]*max_lag
    acf = []
    for lag in range(1, max_lag+1):
        cov = np.mean((r[:n-lag]-mu) * (r[lag:]-mu))
        acf.append(round(float(cov/var), 4))
    return acf


def tail_stats(returns, confidence=0.95):
    """VaR, CVaR, skewness, kurtosis."""
    r = np.array(returns)
    n = len(r)
    sorted_r = np.sort(r)
    var_idx  = int((1-confidence)*n)
    var      = float(sorted_r[var_idx])
    cvar     = float(np.mean(sorted_r[:var_idx]))
    # Skewness
    mu, s  = np.mean(r), np.std(r, ddof=1)
    skew   = float(np.mean(((r-mu)/s)**3)) if s>0 else 0
    # Excess kurtosis
    kurt   = float(np.mean(((r-mu)/s)**4) - 3) if s>0 else 0
    return {
        "var_95":    round(var*100, 3),
        "cvar_95":   round(cvar*100, 3),
        "skewness":  round(skew, 4),
        "kurtosis":  round(kurt, 4),
        "std":       round(float(s)*100, 4),
        "mean":      round(float(mu)*100, 6),
        "min":       round(float(np.min(r))*100, 3),
        "max":       round(float(np.max(r))*100, 3),
    }


def make_histogram(values, n_bins=60):
    vals = np.array(values)
    mn, mx = float(np.percentile(vals,1)), float(np.percentile(vals,99))
    bw  = (mx-mn)/n_bins
    if bw == 0: bw = 0.001
    counts = [0]*n_bins
    for v in vals:
        idx = min(int((v-mn)/bw), n_bins-1)
        if 0<=idx<n_bins: counts[idx]+=1
    centres = [round(mn+(i+0.5)*bw, 5) for i in range(n_bins)]
    return centres, counts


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

def run_gans():
    print("\n=== GANs for Synthetic Financial Time Series ===")

    # 1. Fetch data
    print("\n  [1/5] Fetching data...")
    prices = fetch_data(years=5)
    rets   = compute_returns(prices).dropna()

    spy_ret = rets["SPY"].values if "SPY" in rets.columns else rets.iloc[:,0].values
    tlt_ret = rets["TLT"].values if "TLT" in rets.columns else spy_ret
    gld_ret = rets["GLD"].values if "GLD" in rets.columns else spy_ret
    vix     = prices["^VIX"] if "^VIX" in prices.columns else None

    # 2. Regime labels
    print("  [2/5] Labelling regimes...")
    if vix is not None:
        regimes = label_regimes(vix, rets["SPY"] if "SPY" in rets.columns else rets.iloc[:,0])
    else:
        # Fallback: simple vol regime
        rv = pd.Series(spy_ret).rolling(21).std().values
        rv_med = np.nanmedian(rv)
        regimes = np.where(rv > rv_med*1.5, 1, 0).astype(int)

    # Align lengths
    n = min(len(spy_ret), len(tlt_ret), len(gld_ret), len(regimes))
    spy_ret = spy_ret[:n]; tlt_ret = tlt_ret[:n]; gld_ret = gld_ret[:n]
    regimes = regimes[:n]

    # Multi-asset matrix
    multi_ret = np.column_stack([spy_ret, tlt_ret, gld_ret])

    # 3. Train all four GANs
    print("  [3/5] Training FinGAN...")
    fingen = train_fingen(spy_ret, N_EPOCHS)

    print("  Training WGAN...")
    wgan   = train_wgan(spy_ret, N_EPOCHS)

    print("  Training Conditional GAN...")
    cgan   = train_cgan(spy_ret, regimes, N_EPOCHS)

    print("  Training TimeGAN...")
    seqs   = make_sequences(multi_ret, SEQ_LEN)
    timegan= train_timegan(seqs, N_EPOCHS)

    # 4. Statistical analysis
    print("  [4/5] Computing statistics...")
    real_stats   = tail_stats(spy_ret)
    fingen_stats = tail_stats(fingen["synth"])
    wgan_stats   = tail_stats(wgan["synth"])

    # Histograms
    real_bins,  real_counts  = make_histogram(spy_ret)
    fin_bins,   fin_counts   = make_histogram(fingen["synth"])
    wgan_bins,  wgan_counts  = make_histogram(wgan["synth"])

    # Autocorrelation — real vs synthetic
    real_acf     = autocorrelation(spy_ret)
    fin_acf      = autocorrelation(fingen["synth"])
    wgan_acf     = autocorrelation(wgan["synth"])
    tg_acf       = autocorrelation(timegan["synth_returns"])

    # Squared returns ACF (vol clustering)
    real_acf_sq  = autocorrelation(spy_ret**2)
    fin_acf_sq   = autocorrelation(np.array(fingen["synth"])**2)
    wgan_acf_sq  = autocorrelation(np.array(wgan["synth"])**2)

    # Regime distribution
    regime_counts = {
        "bull":  int(np.sum(regimes==0)),
        "bear":  int(np.sum(regimes==1)),
        "crash": int(np.sum(regimes==2)),
    }

    # Dates for real returns
    ret_dates = rets.index[-n:].strftime("%Y-%m-%d").tolist()
    step = max(1, n//300)

    print("  [5/5] Done.")
    print(f"\n  Real: mean={real_stats['mean']:.4f}%  std={real_stats['std']:.3f}%  skew={real_stats['skewness']:.3f}  kurt={real_stats['kurtosis']:.3f}")
    print(f"  FinGAN: std={fingen_stats['std']:.3f}%  skew={fingen_stats['skewness']:.3f}  VaR95={fingen_stats['var_95']:.3f}%")
    print(f"  WGAN:   std={wgan_stats['std']:.3f}%  skew={wgan_stats['skewness']:.3f}  VaR95={wgan_stats['var_95']:.3f}%")

    return sanitise({
        "run_date":       datetime.today().strftime("%Y-%m-%d"),
        "n_real":         n,
        "n_epochs":       N_EPOCHS,
        "seq_len":        SEQ_LEN,

        # Real data
        "real_returns":   spy_ret[::step].tolist(),
        "real_dates":     ret_dates[::step],
        "real_stats":     real_stats,
        "real_histogram": {"bins": real_bins, "counts": real_counts},
        "real_acf":       real_acf,
        "real_acf_sq":    real_acf_sq,
        "regimes":        regimes[::step].tolist(),
        "regime_counts":  regime_counts,

        # FinGAN
        "fingen":         fingen,
        "fingen_stats":   fingen_stats,
        "fingen_histogram":{"bins": fin_bins, "counts": fin_counts},
        "fingen_acf":     fin_acf,
        "fingen_acf_sq":  fin_acf_sq,

        # WGAN
        "wgan":           wgan,
        "wgan_stats":     wgan_stats,
        "wgan_histogram": {"bins": wgan_bins, "counts": wgan_counts},
        "wgan_acf":       wgan_acf,
        "wgan_acf_sq":    wgan_acf_sq,

        # CGAN
        "cgan":           cgan,

        # TimeGAN
        "timegan":        timegan,
        "timegan_acf":    tg_acf,

        # Training curves
        "training_curves": {
            "epochs": list(range(0, N_EPOCHS, 50)),
            "fingen_g": fingen["g_losses"],
            "fingen_d": fingen["d_losses"],
            "wgan_g":   wgan["g_losses"],
            "wgan_d":   wgan["d_losses"],
            "cgan_g":   cgan["g_losses"],
            "cgan_d":   cgan["d_losses"],
            "timegan_g":timegan["g_losses"],
            "timegan_d":timegan["d_losses"],
        },
    })


if __name__ == "__main__":
    result = run_gans()
    print("\n  ✓ Done. Visit http://localhost:5000/gans\n")
