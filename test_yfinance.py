"""
test_yfinance.py
----------------
Diagnostic script — run this BEFORE fetch_reactions.py
to confirm yfinance is working on your machine.

Run with:
    python test_yfinance.py
"""

import sys

# ── Step 1: is yfinance installed? ──────────────────────────────────────────
print("\n── Step 1: Checking yfinance is installed...")
try:
    import yfinance as yf
    print(f"   ✓ yfinance version: {yf.__version__}")
except ImportError:
    print("   ✗ yfinance not installed!")
    print("   Fix: pip install yfinance")
    sys.exit(1)

# ── Step 2: is pandas installed? ────────────────────────────────────────────
print("\n── Step 2: Checking pandas is installed...")
try:
    import pandas as pd
    print(f"   ✓ pandas version: {pd.__version__}")
except ImportError:
    print("   ✗ pandas not installed!")
    print("   Fix: pip install pandas")
    sys.exit(1)

# ── Step 3: can we reach Yahoo Finance? ─────────────────────────────────────
print("\n── Step 3: Downloading SPY daily data (2025-01-01 to 2025-01-10)...")
try:
    df = yf.download(
        "SPY",
        start="2025-01-01",
        end="2025-01-10",
        interval="1d",
        progress=False,
        auto_adjust=True,
    )

    if df.empty:
        print("   ✗ Got empty DataFrame — Yahoo Finance may be blocked or rate limiting you.")
        print("   Try again in a few minutes, or check your internet connection.")
        sys.exit(1)

    print(f"   ✓ Got {len(df)} rows")
    print(f"   Columns: {list(df.columns)}")

except Exception as e:
    print(f"   ✗ Download failed: {e}")
    sys.exit(1)

# ── Step 4: check column structure ──────────────────────────────────────────
print("\n── Step 4: Checking column structure...")
if isinstance(df.columns, pd.MultiIndex):
    print("   Multi-level columns detected (newer yfinance)")
    print(f"   Before flatten: {list(df.columns)}")
    df.columns = df.columns.droplevel(1)
    print(f"   After flatten:  {list(df.columns)}")
else:
    print(f"   Single-level columns (older yfinance): {list(df.columns)}")

if "Close" not in df.columns:
    print("   ✗ No 'Close' column found! Something is wrong.")
    sys.exit(1)

print("   ✓ Close column present")

# ── Step 5: print the actual data ───────────────────────────────────────────
print("\n── Step 5: Sample data rows:")
print(df[["Open","Close","High","Low"]].to_string())

# ── Step 6: test pct change calculation ─────────────────────────────────────
print("\n── Step 6: Testing % change calculation...")
row   = df.iloc[0]
open_ = float(row["Open"])
close = float(row["Close"])
pct   = round(((close - open_) / open_) * 100, 4)
print(f"   First row: open={open_:.2f}  close={close:.2f}  pct_change={pct:+.4f}%")
print("   ✓ Calculation works")

# ── Step 7: test a known event date ─────────────────────────────────────────
print("\n── Step 7: Testing fetch around a real event date (NFP 2025-01-10)...")
from datetime import datetime, timedelta

target = datetime(2025, 1, 10)
start  = (target - timedelta(days=3)).strftime("%Y-%m-%d")
end    = (target + timedelta(days=3)).strftime("%Y-%m-%d")

try:
    df2 = yf.download("SPY", start=start, end=end, interval="1d", progress=False, auto_adjust=True)

    if isinstance(df2.columns, pd.MultiIndex):
        df2.columns = df2.columns.droplevel(1)

    if df2.empty:
        print(f"   ✗ No data for window {start} to {end}")
    else:
        print(f"   ✓ Got {len(df2)} rows for window {start} to {end}")

        # Find closest trading day to target
        df2.index = pd.to_datetime(df2.index)
        if hasattr(df2.index, "tz") and df2.index.tz is not None:
            df2.index = df2.index.tz_localize(None)

        diffs    = abs(df2.index - pd.Timestamp(target))
        closest  = df2.iloc[diffs.argmin()]
        o, c     = float(closest["Open"]), float(closest["Close"])
        pct2     = round(((c - o) / o) * 100, 4)
        print(f"   Closest trading day to 2025-01-10:")
        print(f"   open={o:.2f}  close={c:.2f}  pct={pct2:+.4f}%")

except Exception as e:
    print(f"   ✗ Failed: {e}")

# ── Step 8: test all 5 tickers ───────────────────────────────────────────────
print("\n── Step 8: Testing all 5 tickers...")
tickers = ["SPY", "TLT", "^VIX", "EURUSD=X", "DX-Y.NYB"]
all_ok  = True

for t in tickers:
    try:
        df3 = yf.download(t, start="2025-01-08", end="2025-01-12", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df3.columns, pd.MultiIndex):
            df3.columns = df3.columns.droplevel(1)
        if df3.empty:
            print(f"   ✗ {t:<12} no data")
            all_ok = False
        else:
            row3 = df3.iloc[0]
            o3   = float(row3["Open"])
            c3   = float(row3["Close"])
            pct3 = round(((c3 - o3) / o3) * 100, 4)
            print(f"   ✓ {t:<12} {len(df3)} rows  |  open={o3:.4f}  close={c3:.4f}  pct={pct3:+.4f}%")
    except Exception as e:
        print(f"   ✗ {t:<12} error: {e}")
        all_ok = False

# ── Final result ─────────────────────────────────────────────────────────────
print("\n══════════════════════════════════════")
if all_ok:
    print("✓ ALL TESTS PASSED — run fetch_reactions.py")
else:
    print("✗ SOME TESTS FAILED — check the errors above")
    print("  Most likely fix: pip install yfinance --upgrade")
print("══════════════════════════════════════\n")
