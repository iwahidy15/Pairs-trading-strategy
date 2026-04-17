import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load everything from previous stages ───────────────────────────────
prices    = pd.read_csv("prices.csv",    index_col=0, parse_dates=True)
signals   = pd.read_csv("signals.csv",   index_col=0, parse_dates=True)
pair_info = pd.read_csv("best_pair.csv", index_col=0, header=None).squeeze()
ou_params = pd.read_csv("ou_params.csv", index_col=0, header=None).squeeze()

tick_a = pair_info["tick_a"]
tick_b = pair_info["tick_b"]
beta   = float(pair_info["beta"])

print(f"Backtesting pair : {tick_a} vs {tick_b}")
print(f"Hedge ratio β    : {beta:.4f}")
print(f"Data points      : {len(signals)}\n")

# ── 2. Calculate daily returns for each stock ─────────────────────────────
ret_a = prices[tick_a].pct_change()   # simple daily return for Stock A
ret_b = prices[tick_b].pct_change()   # simple daily return for Stock B

# ── 3. Compute strategy daily P&L ─────────────────────────────────────────
# Align signals with returns (use previous day's signal for today's return
# — this avoids look-ahead bias, a critical realism point)
position = signals["position"].shift(1)   # shift by 1 day

# Daily P&L = position × (return_A - β × return_B)
# When position = +1: long A, short B (scaled by β)
# When position = -1: short A, long B (scaled by β)
strategy_returns = position * (ret_a - beta * ret_b)

# Remove NaN rows (first row, and rolling window warmup period)
strategy_returns = strategy_returns.dropna()

# ── 4. Build cumulative P&L curve ─────────────────────────────────────────
# We treat each day's return as a fraction of capital
# Start with £1 of notional capital
cumulative_pnl   = (1 + strategy_returns).cumprod()
cumulative_pnl.name = "Cumulative P&L"

# ── 5. Performance metrics ────────────────────────────────────────────────
def calculate_metrics(returns, cumulative, label="Strategy"):
    """Calculate and print all key backtest metrics."""
    
    trading_days = 252
    
    # ── Sharpe Ratio ──
    mean_daily   = returns.mean()
    std_daily    = returns.std()
    sharpe       = (mean_daily / std_daily) * np.sqrt(trading_days)
    
    # ── Annualised Return ──
    total_return     = cumulative.iloc[-1] - 1
    n_years          = len(returns) / trading_days
    annualised_return = (1 + total_return) ** (1 / n_years) - 1
    
    # ── Maximum Drawdown ──
    rolling_max  = cumulative.cummax()          # highest point reached so far
    drawdown     = (cumulative - rolling_max) / rolling_max
    max_drawdown = drawdown.min()               # most negative = worst drawdown
    
    # ── Calmar Ratio (annualised return / max drawdown) ──
    calmar = annualised_return / abs(max_drawdown) if max_drawdown != 0 else np.nan
    
    # ── Win rate ──
    wins     = (returns > 0).sum()
    losses   = (returns < 0).sum()
    win_rate = wins / (wins + losses) * 100
    
    # ── Average win vs average loss ──
    avg_win  = returns[returns > 0].mean() * 100
    avg_loss = returns[returns < 0].mean() * 100
    
    # ── Profit factor ──
    gross_profit = returns[returns > 0].sum()
    gross_loss   = abs(returns[returns < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else np.nan
    
    # ── Days in market ──
    position_series = signals["position"].reindex(returns.index)
    days_in_market  = (position_series != 0).sum()
    pct_in_market   = days_in_market / len(returns) * 100
    
    print(f"{'─'*45}")
    print(f"  BACKTEST RESULTS — {label}")
    print(f"{'─'*45}")
    print(f"  Period              : {returns.index[0].date()} → {returns.index[-1].date()}")
    print(f"  Total return        : {total_return*100:+.2f}%")
    print(f"  Annualised return   : {annualised_return*100:+.2f}%")
    print(f"  Sharpe ratio        : {sharpe:.3f}")
    print(f"  Max drawdown        : {max_drawdown*100:.2f}%")
    print(f"  Calmar ratio        : {calmar:.3f}")
    print(f"{'─'*45}")
    print(f"  Win rate            : {win_rate:.1f}%")
    print(f"  Avg win             : +{avg_win:.3f}%")
    print(f"  Avg loss            : {avg_loss:.3f}%")
    print(f"  Profit factor       : {profit_factor:.3f}")
    print(f"{'─'*45}")
    print(f"  Days in market      : {days_in_market} ({pct_in_market:.1f}%)")
    print(f"{'─'*45}\n")
    
    return {
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
        "annualised_return": annualised_return,
        "calmar": calmar,
        "win_rate": win_rate,
        "drawdown_series": drawdown
    }

metrics = calculate_metrics(strategy_returns, cumulative_pnl)

# ── 6. Benchmark: Buy and hold Stock A ────────────────────────────────────
# Compare strategy vs simply holding the stock
bh_returns    = ret_a.reindex(strategy_returns.index).dropna()
bh_cumulative = (1 + bh_returns).cumprod()
bh_metrics    = calculate_metrics(bh_returns, bh_cumulative, label=f"Buy & Hold {tick_a}")

# ── 7. Rolling Sharpe (to check consistency over time) ────────────────────
rolling_sharpe = (
    strategy_returns
    .rolling(63)                        # 63 trading days ≈ 1 quarter
    .apply(lambda x: (x.mean() / x.std()) * np.sqrt(252) if x.std() > 0 else 0)
)

strategy_returns.to_csv("strategy_returns.csv")
cumulative_pnl.to_csv("cumulative_pnl.csv")
print("✅ Returns and P&L saved")

fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :])  
ax1.plot(cumulative_pnl.index, cumulative_pnl.values,
         color="steelblue", linewidth=1.5, label="Pairs Strategy")
ax1.plot(bh_cumulative.index, bh_cumulative.values,
         color="orange", linewidth=1.2, linestyle="--",
         label=f"Buy & Hold {tick_a}")
ax1.axhline(1.0, color="black", linewidth=0.5, linestyle=":")
ax1.set_title("Cumulative P&L  (starting capital = £1)", fontsize=12)
ax1.set_ylabel("Portfolio Value (£)")
ax1.legend()
ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[1, 0])
dd  = metrics["drawdown_series"]
ax2.fill_between(dd.index, dd.values * 100, 0,
                 color="red", alpha=0.5, label="Drawdown")
ax2.set_title("Drawdown (%)", fontsize=11)
ax2.set_ylabel("Drawdown %")
ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(rolling_sharpe.index, rolling_sharpe.values,
         color="purple", linewidth=0.9)
ax3.axhline(0, color="black", linewidth=0.5)
ax3.axhline(1, color="green", linewidth=0.8,
            linestyle="--", label="Sharpe = 1")
ax3.set_title("Rolling Sharpe Ratio (63-day window)", fontsize=11)
ax3.set_ylabel("Sharpe")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# ── Bottom left: Daily returns distribution ──
ax4 = fig.add_subplot(gs[2, 0])
strategy_returns.hist(bins=60, ax=ax4, color="steelblue",
                      edgecolor="white", alpha=0.8)
ax4.axvline(strategy_returns.mean(), color="red",
            linewidth=1.5, label=f"Mean: {strategy_returns.mean()*100:.3f}%")
ax4.set_title("Distribution of Daily Returns", fontsize=11)
ax4.set_xlabel("Daily Return")
ax4.legend(fontsize=8)
ax4.grid(alpha=0.3)

# ── Bottom right: Monthly returns heatmap ──
ax5 = fig.add_subplot(gs[2, 1])
monthly = strategy_returns.resample("ME").sum() * 100
colors  = ["red" if v < 0 else "steelblue" for v in monthly.values]
ax5.bar(range(len(monthly)), monthly.values, color=colors, alpha=0.8)
ax5.axhline(0, color="black", linewidth=0.5)
ax5.set_title("Monthly Returns (%)", fontsize=11)
ax5.set_ylabel("Return %")
ax5.set_xticks(range(len(monthly)))
ax5.set_xticklabels(
    [d.strftime("%b %y") for d in monthly.index],
    rotation=45, ha="right", fontsize=7
)
ax5.grid(alpha=0.3, axis="y")

plt.suptitle(
    f"Pairs Trading Backtest: {tick_a} vs {tick_b}  |  "
    f"Sharpe: {metrics['sharpe']:.2f}  |  "
    f"Max DD: {metrics['max_drawdown']*100:.1f}%",
    fontsize=13, fontweight="bold", y=1.01
)

plt.savefig("backtest_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("📊 Dashboard saved to backtest_dashboard.png")