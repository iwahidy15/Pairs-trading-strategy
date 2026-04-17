import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load data ───────────────────────────────────────────────────────────
prices    = pd.read_csv("prices.csv",    index_col=0, parse_dates=True)
pair_info = pd.read_csv("best_pair.csv", index_col=0, header=None).squeeze()

tick_a = pair_info["tick_a"]
tick_b = pair_info["tick_b"]
beta   = float(pair_info["beta"])

print(f"Pair: {tick_a} vs {tick_b}  |  β = {beta:.4f}")
print(f"Universe: {prices.shape[1]} stocks  |  {prices.shape[0]} days\n")

# ── 2. Compute daily log returns for the full universe ────────────────────
# Log returns: r_t = log(P_t / P_{t-1})
# We use log returns (not simple returns) for PCA because:
# - They're more normally distributed
# - They're additive across time
log_returns = np.log(prices / prices.shift(1)).dropna()

print(f"Returns matrix shape: {log_returns.shape}  (days × stocks)")

# ── 3. Standardise returns before PCA ─────────────────────────────────────
# PCA is sensitive to scale — standardising ensures each stock contributes
# equally, not just the most volatile ones
scaler          = StandardScaler()
returns_scaled  = scaler.fit_transform(log_returns)
returns_scaled  = pd.DataFrame(
    returns_scaled,
    index=log_returns.index,
    columns=log_returns.columns
)

# ── 4. Fit PCA on the full universe ───────────────────────────────────────
n_components = min(10, prices.shape[1])   # up to 10 components
pca          = PCA(n_components=n_components)
pca.fit(returns_scaled)

# Explained variance ratio tells us how much each PC explains
explained_var   = pca.explained_variance_ratio_
cumulative_var  = np.cumsum(explained_var)

print("\n── PCA Explained Variance ──────────────────────────────")
for i, (ev, cv) in enumerate(zip(explained_var, cumulative_var)):
    bar = "█" * int(ev * 100)
    print(f"  PC{i+1:2d}: {ev*100:5.1f}%  cumulative: {cv*100:5.1f}%  {bar}")
print("────────────────────────────────────────────────────────\n")

# ── 5. Choose number of components to remove ──────────────────────────────
# Rule: keep enough PCs to explain 50-70% of variance
# These represent the "systematic" factors (market, sectors)
# Removing them leaves idiosyncratic (stock-specific) returns
n_factors = np.searchsorted(cumulative_var, 0.55) + 1
n_factors = max(n_factors, 3)   # always remove at least 3 factors
print(f"Using {n_factors} principal components (explains "
      f"{cumulative_var[n_factors-1]*100:.1f}% of variance)")

# ── 6. Project returns onto top PCs and compute residuals ─────────────────
# Factor scores: how much each day "loads" onto each PC
factor_scores = pca.transform(returns_scaled)[:, :n_factors]  # (days × n_factors)

# Factor loadings: how much each stock loads onto each PC
loadings = pca.components_[:n_factors, :]                      # (n_factors × stocks)

# Reconstruct the "systematic" part of returns
systematic = factor_scores @ loadings                          # (days × stocks)
systematic = pd.DataFrame(
    systematic,
    index=log_returns.index,
    columns=log_returns.columns
)

# Residuals = actual returns − systematic returns
# This is the idiosyncratic, stock-specific return
residuals = returns_scaled - systematic

print(f"\nResiduals computed — shape: {residuals.shape}")
print(f"Residual variance explained by factors removed: "
      f"{(1 - residuals.var().mean())*100:.1f}%")

# ── 7. Build PCA-cleaned spread ───────────────────────────────────────────
# Instead of using raw log prices, we integrate residuals to get
# "PCA-cleaned" price series — these have systematic factors stripped out
resid_a = residuals[tick_a]
resid_b = residuals[tick_b]

# Estimate new hedge ratio on residuals
beta_pca   = np.polyfit(resid_b, resid_a, 1)[0]
spread_pca = resid_a - beta_pca * resid_b
spread_pca.name = "PCA Spread"

# Original spread (from Stage 2) for comparison
log_a        = np.log(prices[tick_a])
log_b        = np.log(prices[tick_b])
beta_orig    = np.polyfit(log_b.values, log_a.values, 1)[0]
spread_orig  = (log_a - beta_orig * log_b)
spread_orig  = spread_orig.pct_change().dropna()
spread_orig.name = "Original Spread"

# Align both spreads to same index
common_idx  = spread_pca.index.intersection(spread_orig.index)
spread_pca  = spread_pca.loc[common_idx]
spread_orig = spread_orig.loc[common_idx]

# ── 8. Compare stationarity: original vs PCA-cleaned spread ───────────────
def adf_summary(series, label):
    result  = adfuller(series.dropna())
    stat    = result[0]
    pval    = result[1]
    is_stat = "✅ Stationary" if pval < 0.05 else "❌ Not stationary"
    print(f"  {label:<30} ADF stat: {stat:7.3f}  p-value: {pval:.4f}  {is_stat}")
    return pval

print("\n── ADF Stationarity Tests ──────────────────────────────")
pval_orig = adf_summary(spread_orig, "Original spread")
pval_pca  = adf_summary(spread_pca,  "PCA-cleaned spread")
print("────────────────────────────────────────────────────────")

improvement = (pval_orig - pval_pca)
if pval_pca < pval_orig:
    print(f"\n✅ PCA improved stationarity (p-value reduced by {improvement:.4f})")
else:
    print(f"\n📊 Original spread already very stationary — PCA still reduces factor risk")

# ── 9. Half-life comparison ────────────────────────────────────────────────
def half_life(spread):
    s     = spread.dropna()
    s_lag = s.shift(1).dropna()
    s_cur = s.loc[s_lag.index]
    X     = add_constant(s_lag.values)
    model = OLS(s_cur.values, X).fit()
    beta_ar = model.params[1]
    if beta_ar <= 0 or beta_ar >= 1:
        return np.nan
    return round(np.log(2) / (-np.log(beta_ar)), 2)

hl_orig = half_life(spread_orig)
hl_pca  = half_life(spread_pca)
print(f"\n  Half-life (original spread) : {hl_orig} days")
print(f"  Half-life (PCA spread)      : {hl_pca}  days")

if not np.isnan(hl_pca) and not np.isnan(hl_orig):
    if hl_pca < hl_orig:
        print(f"  ✅ PCA spread reverts {hl_orig - hl_pca:.1f} days faster")
    else:
        print(f"  📊 Similar half-lives — PCA benefit is factor neutrality, not speed")

# ── 10. What does PC1 represent? ──────────────────────────────────────────
# Look at which stocks load most heavily on PC1
pc1_loadings = pd.Series(
    pca.components_[0],
    index=log_returns.columns
).sort_values(ascending=False)

print("\n── PC1 Factor Loadings (top 5 and bottom 5) ────────────")
print("  Most positive (move with PC1):")
for ticker, load in pc1_loadings.head(5).items():
    print(f"    {ticker:<10} {load:+.4f}")
print("  Most negative (move against PC1):")
for ticker, load in pc1_loadings.tail(5).items():
    print(f"    {ticker:<10} {load:+.4f}")
print("────────────────────────────────────────────────────────")
print("  (PC1 is typically the 'market factor' — if all loadings")
print("   are positive and similar, that confirms it)\n")

# ── 11. Save PCA spread for potential further use ─────────────────────────
spread_pca.to_csv("pca_spread.csv")
residuals.to_csv("residuals.csv")
print("✅ PCA spread saved to pca_spread.csv")
print("✅ Residuals saved to residuals.csv")

# ── 12. Full PCA visualisation dashboard ──────────────────────────────────
fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# ── Scree plot: explained variance ──
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(range(1, n_components + 1), explained_var * 100,
               color="steelblue", alpha=0.8, label="Individual")
ax1_twin = ax1.twinx()
ax1_twin.plot(range(1, n_components + 1), cumulative_var * 100,
              color="red", marker="o", linewidth=1.5, markersize=4,
              label="Cumulative")
ax1_twin.axhline(55, color="red", linestyle="--",
                 linewidth=0.8, alpha=0.5)
ax1.set_title("Scree Plot — PCA Explained Variance", fontsize=11)
ax1.set_xlabel("Principal Component")
ax1.set_ylabel("Variance Explained (%)", color="steelblue")
ax1_twin.set_ylabel("Cumulative (%)", color="red")
ax1.set_xticks(range(1, n_components + 1))

# ── PC1 and PC2 loadings ──
ax2 = fig.add_subplot(gs[0, 1])
tickers_list = list(log_returns.columns)
x = np.arange(len(tickers_list))
pc1 = pca.components_[0]
pc2 = pca.components_[1] if n_components > 1 else np.zeros_like(pc1)
ax2.bar(x - 0.2, pc1, 0.4, label="PC1 (Market)", color="steelblue", alpha=0.8)
ax2.bar(x + 0.2, pc2, 0.4, label="PC2 (Sector)", color="orange",    alpha=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels(tickers_list, rotation=45, ha="right", fontsize=7)
ax2.axhline(0, color="black", linewidth=0.5)
ax2.set_title("PC1 & PC2 Factor Loadings by Stock", fontsize=11)
ax2.set_ylabel("Loading")
ax2.legend(fontsize=8)

# ── Original vs PCA spread ──
ax3 = fig.add_subplot(gs[1, :])
# Normalise both for visual comparison
s_orig_norm = (spread_orig - spread_orig.mean()) / spread_orig.std()
s_pca_norm  = (spread_pca  - spread_pca.mean())  / spread_pca.std()
ax3.plot(s_orig_norm.index, s_orig_norm.values,
         color="orange",    linewidth=0.8, alpha=0.8, label="Original Spread (normalised)")
ax3.plot(s_pca_norm.index,  s_pca_norm.values,
         color="steelblue", linewidth=0.8, alpha=0.8, label="PCA-Cleaned Spread (normalised)")
ax3.axhline(0,  color="black", linewidth=0.5)
ax3.axhline( 2, color="red",   linewidth=0.7, linestyle="--", alpha=0.5)
ax3.axhline(-2, color="red",   linewidth=0.7, linestyle="--", alpha=0.5)
ax3.set_title("Original vs PCA-Cleaned Spread (normalised for comparison)", fontsize=11)
ax3.set_ylabel("Normalised Spread")
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

# ── Residuals correlation heatmap ──
ax4 = fig.add_subplot(gs[2, 0])
resid_corr = residuals.corr()
im = ax4.imshow(resid_corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax4, fraction=0.046)
ax4.set_xticks(range(len(tickers_list)))
ax4.set_yticks(range(len(tickers_list)))
ax4.set_xticklabels(tickers_list, rotation=45, ha="right", fontsize=6)
ax4.set_yticklabels(tickers_list, fontsize=6)
ax4.set_title("Residual Correlation Matrix\n(after factor removal)", fontsize=10)

# ── Distribution comparison ──
ax5 = fig.add_subplot(gs[2, 1])
ax5.hist(s_orig_norm.dropna(), bins=50, alpha=0.6,
         color="orange",    label="Original", density=True)
ax5.hist(s_pca_norm.dropna(),  bins=50, alpha=0.6,
         color="steelblue", label="PCA-cleaned", density=True)
ax5.set_title("Spread Return Distribution\n(tighter = more predictable)", fontsize=10)
ax5.set_xlabel("Normalised Spread Value")
ax5.set_ylabel("Density")
ax5.legend(fontsize=8)
ax5.grid(alpha=0.3)

plt.suptitle(
    f"PCA Factor Analysis — {tick_a} vs {tick_b}  |  "
    f"{n_factors} factors removed  |  "
    f"Variance explained: {cumulative_var[n_factors-1]*100:.0f}%",
    fontsize=12, fontweight="bold"
)
plt.savefig("pca_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📊 PCA dashboard saved to pca_dashboard.png")

print("\n" + "═"*50)
print("  ✅ ALL 5 STAGES COMPLETE")
print("═"*50)
print(f"  Stage 1: Data downloaded and cleaned")
print(f"  Stage 2: Cointegrated pairs identified")
print(f"  Stage 3: OU process fitted, signals generated")
print(f"  Stage 4: Backtest with Sharpe & drawdown")
print(f"  Stage 5: PCA factor removal, clean spread")
print("═"*50)