import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load data from Stage 2 ──────────────────────────────────────────────
prices     = pd.read_csv("prices.csv",      index_col=0, parse_dates=True)
spread     = pd.read_csv("best_spread.csv", index_col=0, parse_dates=True).squeeze()
pair_info  = pd.read_csv("best_pair.csv",   index_col=0, header=None).squeeze()

tick_a = pair_info["tick_a"]
tick_b = pair_info["tick_b"]
beta   = float(pair_info["beta"])

print(f"Modelling pair: {tick_a} vs {tick_b}  |  β = {beta:.4f}")
print(f"Spread length : {len(spread)} observations\n")

# ── 2. Fit the OU process via AR(1) regression ────────────────────────────
def fit_ou_process(spread):
    """
    Fits an AR(1) to the spread to estimate OU parameters.
    S_t = alpha + beta_ar * S_{t-1} + epsilon
    """
    S_t   = spread.iloc[1:].values          # S_t   (current)
    S_lag = spread.iloc[:-1].values         # S_t-1 (lagged by 1)
    
    # OLS regression: S_t on S_t-1
    X = add_constant(S_lag)
    model = OLS(S_t, X).fit()
    
    alpha_ar  = model.params[0]   # intercept
    beta_ar   = model.params[1]   # AR coefficient (should be < 1 for stationarity)
    resid_std = np.std(model.resid)
    
    # Convert AR(1) parameters back to OU parameters
    # From discretisation: beta_ar = exp(-kappa * dt), dt = 1 day
    kappa = -np.log(beta_ar)                          # speed of mean reversion
    mu    = alpha_ar / (1 - beta_ar)                  # long-run mean
    sigma = resid_std * np.sqrt(2 * kappa / (1 - beta_ar**2))  # OU volatility
    
    # Half-life in trading days
    half_life = np.log(2) / kappa
    
    return {
        "kappa":     round(kappa,     6),
        "mu":        round(mu,        6),
        "sigma":     round(sigma,     6),
        "half_life": round(half_life, 2),
        "beta_ar":   round(beta_ar,   6),
        "alpha_ar":  round(alpha_ar,  6)
    }

ou_params = fit_ou_process(spread)

print("── OU Process Parameters ─────────────────────────────")
print(f"  κ  (mean reversion speed) : {ou_params['kappa']}")
print(f"  μ  (long-run mean)        : {ou_params['mu']}")
print(f"  σ  (OU volatility)        : {ou_params['sigma']}")
print(f"  Half-life                 : {ou_params['half_life']} trading days")
print(f"  AR(1) β coefficient       : {ou_params['beta_ar']}")
print("──────────────────────────────────────────────────────\n")

# Sanity checks
if ou_params["beta_ar"] >= 1:
    print("⚠️  WARNING: AR coefficient >= 1 — spread may not be stationary!")
elif ou_params["half_life"] > 60:
    print(f"⚠️  WARNING: Half-life of {ou_params['half_life']} days is long — slow mean reversion")
else:
    print(f"✅ Half-life looks tradeable: {ou_params['half_life']} days")

# ── 3. Build rolling z-score signals ──────────────────────────────────────
# Window size informed by the half-life — use ~2x half-life as lookback
hl        = max(int(ou_params["half_life"]), 5)   # minimum 5 days
window    = max(hl * 2, 30)                        # minimum 30 days
print(f"\nUsing rolling window of {window} days for z-score calculation")

roll_mean = spread.rolling(window).mean()
roll_std  = spread.rolling(window).std()
zscore    = (spread - roll_mean) / roll_std
zscore.name = "zscore"

# ── 4. Generate trading signals ───────────────────────────────────────────
ENTRY_THRESHOLD = 2.0    # enter trade when |z| > 2
EXIT_THRESHOLD  = 0.5    # exit trade when |z| < 0.5

signals = pd.DataFrame(index=spread.index)
signals["spread"]    = spread
signals["zscore"]    = zscore
signals["roll_mean"] = roll_mean
signals["roll_std"]  = roll_std

# Signal logic:
#  +1 = Long the spread  (z < -2: spread too low, expect it to rise)
#  -1 = Short the spread (z > +2: spread too high, expect it to fall)
#   0 = Flat / no position
signals["position"] = 0

position = 0
for i in range(len(signals)):
    z = signals["zscore"].iloc[i]
    
    if pd.isna(z):               # not enough data for rolling window yet
        continue
    
    if position == 0:            # currently flat — look to enter
        if z < -ENTRY_THRESHOLD:
            position = 1         # go long the spread
        elif z > ENTRY_THRESHOLD:
            position = -1        # go short the spread
    
    elif position == 1:          # currently long — look to exit
        if z > -EXIT_THRESHOLD:
            position = 0
    
    elif position == -1:         # currently short — look to exit
        if z < EXIT_THRESHOLD:
            position = 0
    
    signals["position"].iloc[i] = position

# Count trades
entries = signals["position"].diff().abs()
n_trades = int(entries[entries > 0].count() / 2)
print(f"\nTotal trades generated: {n_trades}")
print(f"Days in market        : {(signals['position'] != 0).sum()}")
print(f"Days flat             : {(signals['position'] == 0).sum()}")

# ── 5. Save signals for Stage 4 (backtesting) ─────────────────────────────
signals.to_csv("signals.csv")
pd.Series(ou_params).to_csv("ou_params.csv")
print("\n✅ Signals saved to signals.csv")
print("✅ OU parameters saved to ou_params.csv")

# ── 6. Plot everything ────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

# ── Plot 1: The spread with rolling mean ──
axes[0].plot(signals["spread"], color="steelblue", linewidth=0.9, label="Spread")
axes[0].plot(signals["roll_mean"], color="black", linewidth=1.0,
             linestyle="--", label=f"Rolling mean ({window}d)")
axes[0].fill_between(signals.index,
                     signals["roll_mean"] - 2 * signals["roll_std"],
                     signals["roll_mean"] + 2 * signals["roll_std"],
                     alpha=0.15, color="orange", label="±2σ band")
axes[0].set_title(f"Spread: log({tick_a}) − {beta:.3f} × log({tick_b})")
axes[0].set_ylabel("Spread")
axes[0].legend(fontsize=8)

# ── Plot 2: Z-score with signal thresholds ──
axes[1].plot(signals["zscore"], color="purple", linewidth=0.9, label="Z-score")
axes[1].axhline( ENTRY_THRESHOLD, color="red",   linestyle="--", linewidth=1,
                label=f"+{ENTRY_THRESHOLD} entry")
axes[1].axhline(-ENTRY_THRESHOLD, color="green", linestyle="--", linewidth=1,
                label=f"-{ENTRY_THRESHOLD} entry")
axes[1].axhline( EXIT_THRESHOLD,  color="gray",  linestyle=":",  linewidth=0.8)
axes[1].axhline(-EXIT_THRESHOLD,  color="gray",  linestyle=":",  linewidth=0.8)
axes[1].axhline(0, color="black", linewidth=0.5)
axes[1].set_title("Rolling Z-score of Spread")
axes[1].set_ylabel("Z-score")
axes[1].legend(fontsize=8)

# ── Plot 3: Position over time ──
axes[2].fill_between(signals.index, signals["position"],
                     step="post", alpha=0.6, color="teal")
axes[2].axhline(0, color="black", linewidth=0.5)
axes[2].set_title("Trading Position  (+1 = Long spread,  −1 = Short spread,  0 = Flat)")
axes[2].set_ylabel("Position")
axes[2].set_xlabel("Date")
axes[2].set_yticks([-1, 0, 1])

plt.tight_layout()
plt.savefig("signals_chart.png", dpi=150)
plt.show()
print("📊 Signals chart saved to signals_chart.png")
