import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# ── 1. Define our universe of FTSE 100 stocks ──────────────────────────────
# Yahoo Finance needs the London Stock Exchange suffix: ".L"
# We pick stocks across sectors so we can find genuine pairs later

tickers = [
    # Banks
    "HSBA.L", "LLOY.L", "BARC.L", "NWG.L",
    # Oil & Gas
    "BP.L", "SHEL.L",
    # Mining
    "RIO.L", "AAL.L", "GLEN.L",
    # Retail
    "TSCO.L", "SBRY.L", "MKS.L",
    # Telecoms
    "VOD.L", "BT-A.L",
    # Pharma
    "AZN.L", "GSK.L",
    # Insurance
    "LGEN.L", "PRU.L", "AV.L"
]

# ── 2. Download 2 years of daily closing prices ────────────────────────────
print("Downloading data from Yahoo Finance...")

raw = yf.download(
    tickers=tickers,
    period="2y",          # 2 years of history
    interval="1d",        # daily bars
    auto_adjust=True,     # adjusts for dividends & splits automatically
    progress=True
)

# yfinance returns a multi-level DataFrame — we only want "Close" prices
prices = raw["Close"]

print(f"\nDownloaded {prices.shape[0]} trading days × {prices.shape[1]} stocks")
print(f"Date range: {prices.index[0].date()} → {prices.index[-1].date()}")

# ── 3. Clean the data ──────────────────────────────────────────────────────
# Check how many missing values we have per stock
missing = prices.isnull().sum()
print("\nMissing values per stock:")
print(missing[missing > 0])  # only prints stocks that have gaps

# Forward-fill small gaps (e.g. a stock suspended for 1 day)
# then drop any stock that still has NaNs after that
prices = prices.ffill()
prices = prices.dropna(axis=1)

print(f"\nAfter cleaning: {prices.shape[1]} stocks remain")
print("Stocks kept:", list(prices.columns))

# ── 4. Save to CSV so we don't re-download every time ─────────────────────
prices.to_csv("prices.csv")
print("\n✅ Saved to prices.csv")

# ── 5. Quick sanity-check plot ─────────────────────────────────────────────
# Normalise to 100 at start so all stocks are on the same scale
normalised = prices / prices.iloc[0] * 100

plt.figure(figsize=(14, 6))
for col in normalised.columns:
    plt.plot(normalised.index, normalised[col], linewidth=0.8, alpha=0.6)

plt.title("FTSE 100 Selected Stocks — Normalised Price (Base = 100)")
plt.xlabel("Date")
plt.ylabel("Normalised Price")
plt.tight_layout()
plt.savefig("normalised_prices.png", dpi=150)
plt.show()
print("📊 Chart saved to normalised_prices.png")