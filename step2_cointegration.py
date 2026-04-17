import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import coint, adfuller
from itertools import combinations

# ── 1. Load the prices we saved in Stage 1 ────────────────────────────────
prices = pd.read_csv("prices.csv", index_col=0, parse_dates=True)
print(f"Loaded {prices.shape[0]} days × {prices.shape[1]} stocks\n")

# ── 2. The Engle-Granger test — run on every possible pair ────────────────
def find_cointegrated_pairs(prices, significance=0.05):
    """
    Tests every pair of stocks for cointegration.
    Returns a results DataFrame and a heatmap matrix.
    """
    tickers = list(prices.columns)
    n = len(tickers)
    
    # Matrix to store p-values (for heatmap later)
    pvalue_matrix = pd.DataFrame(
        np.ones((n, n)),   # fill with 1.0 (not significant) by default
        index=tickers,
        columns=tickers
    )
    
    results = []  # store significant pairs here
    
    # Test every unique pair (no repeats — combinations not permutations)
    pairs_tested = 0
    for tick_a, tick_b in combinations(tickers, 2):
        pairs_tested += 1
        series_a = prices[tick_a]
        series_b = prices[tick_b]
        
        # statsmodels coint() runs the full Engle-Granger two-step test
        # Returns: test statistic, p-value, critical values
        _, pvalue, _ = coint(series_a, series_b)
        
        pvalue_matrix.loc[tick_a, tick_b] = pvalue
        pvalue_matrix.loc[tick_b, tick_a] = pvalue
        
        if pvalue < significance:
            results.append({
                "Stock A":   tick_a,
                "Stock B":   tick_b,
                "p-value":   round(pvalue, 4)
            })
    
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values("p-value")
    
    print(f"Pairs tested: {pairs_tested}")
    print(f"Cointegrated pairs found (p < {significance}): {len(results_df)}\n")
    
    return results_df, pvalue_matrix

results_df, pvalue_matrix = find_cointegrated_pairs(prices)
print(results_df.to_string(index=False))

# ── 3. Save results ────────────────────────────────────────────────────────
results_df.to_csv("cointegrated_pairs.csv", index=False)
print("\n✅ Saved cointegrated pairs to cointegrated_pairs.csv")

# ── 4. Heatmap of p-values ─────────────────────────────────────────────────
# Visually shows which pairs are significant
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(pvalue_matrix.values, cmap="RdYlGn_r", vmin=0, vmax=0.1)
plt.colorbar(im, ax=ax, label="p-value (green = more significant)")

tickers = list(pvalue_matrix.columns)
ax.set_xticks(range(len(tickers)))
ax.set_yticks(range(len(tickers)))
ax.set_xticklabels(tickers, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(tickers, fontsize=9)
ax.set_title("Cointegration p-value Heatmap\n(Dark green = strongly cointegrated)", pad=15)
plt.tight_layout()
plt.savefig("cointegration_heatmap.png", dpi=150)
plt.show()
print("📊 Heatmap saved to cointegration_heatmap.png")

# ── 5. Zoom into our best pair ────────────────────────────────────────────
if not results_df.empty:
    best = results_df.iloc[0]  # lowest p-value = strongest cointegration
    tick_a, tick_b = best["Stock A"], best["Stock B"]
    print(f"\n🏆 Best pair: {tick_a} vs {tick_b}  (p = {best['p-value']})")
    
    # Estimate the hedge ratio β via OLS
    from numpy.polynomial import polynomial as P
    log_a = np.log(prices[tick_a])
    log_b = np.log(prices[tick_b])
    
    # β = slope of regression of log_a on log_b
    beta = np.polyfit(log_b, log_a, 1)[0]
    print(f"   Hedge ratio β = {beta:.4f}")
    print(f"   Interpretation: for every 1 unit of {tick_b}, hold {beta:.4f} units of {tick_b}")
    
    # Compute the spread
    spread = log_a - beta * log_b
    spread.name = "Spread"
    
    # ADF test on the spread to confirm stationarity
    adf_stat, adf_pval, _, _, crit_vals, _ = adfuller(spread)
    print(f"\n   ADF test on spread:")
    print(f"   Test statistic : {adf_stat:.4f}")
    print(f"   p-value        : {adf_pval:.4f}")
    print(f"   Critical values: {crit_vals}")
    print(f"   Stationary?    : {'✅ YES' if adf_pval < 0.05 else '❌ NO'}")
    
    # Save best pair info for Stage 3
    spread.to_csv("best_spread.csv")
    pd.Series({"tick_a": tick_a, "tick_b": tick_b, "beta": beta}).to_csv("best_pair.csv")
    print(f"\n✅ Spread saved to best_spread.csv")
    
    # Plot the spread
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Top: normalised prices of both stocks
    norm_a = prices[tick_a] / prices[tick_a].iloc[0] * 100
    norm_b = prices[tick_b] / prices[tick_b].iloc[0] * 100
    axes[0].plot(norm_a, label=tick_a, linewidth=1.2)
    axes[0].plot(norm_b, label=tick_b, linewidth=1.2)
    axes[0].set_title(f"Normalised Prices: {tick_a} vs {tick_b}")
    axes[0].legend()
    axes[0].set_ylabel("Price (base=100)")
    
    # Bottom: the spread itself
    axes[1].plot(spread, color="purple", linewidth=1.0)
    axes[1].axhline(spread.mean(), color="black", linestyle="--", linewidth=1, label="Mean")
    axes[1].set_title(f"Spread = log({tick_a}) − {beta:.3f} × log({tick_b})")
    axes[1].set_ylabel("Spread value")
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig("best_pair_spread.png", dpi=150)
    plt.show()
    print("📊 Spread chart saved to best_pair_spread.png")