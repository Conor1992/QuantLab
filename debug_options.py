"""
debug_options.py
----------------
Prints the raw option chain from yfinance with NO filtering
so we can see exactly what data is available.
"""
import yfinance as yf
import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

TICKER = "XLE"

print(f"\n=== Raw option chain diagnostic for {TICKER} ===\n")

t = yf.Ticker(TICKER)

# Spot price
hist = t.history(period="2d")
spot = float(hist['Close'].iloc[-1])
print(f"Spot price: ${spot:.2f}\n")

# Available expiries
expiries = t.options
print(f"Expiries: {expiries}\n")

if not expiries:
    print("NO EXPIRIES FOUND")
    exit()

# Grab first expiry raw
exp = expiries[0]
print(f"=== First expiry: {exp} ===\n")

chain = t.option_chain(exp)
calls = chain.calls
puts  = chain.puts

print(f"Calls shape: {calls.shape}")
print(f"Puts  shape: {puts.shape}")
print(f"\nCall columns: {list(calls.columns)}")
print(f"\nFirst 10 calls (raw):")
print(calls.head(10).to_string())

print(f"\n--- Key column stats (calls) ---")
for col in ['bid','ask','lastPrice','volume','openInterest','impliedVolatility']:
    if col in calls.columns:
        s = calls[col]
        print(f"  {col:<22} non-null:{s.notna().sum():>4}  >0:{(s.fillna(0)>0).sum():>4}  "
              f"min:{s.min():.4f}  max:{s.max():.4f}  mean:{s.mean():.4f}")

print(f"\n--- Calls where lastPrice > 0 ---")
lp = calls[calls['lastPrice'].fillna(0) > 0]
print(f"  Count: {len(lp)}")
if not lp.empty:
    print(lp[['strike','bid','ask','lastPrice','volume','openInterest','impliedVolatility']].head(10).to_string())
