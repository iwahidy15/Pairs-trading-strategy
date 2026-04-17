# Pairs Trading Strategy
FTSE 100 statistical arbitrage exploiting cointegration between equity pairs.

## Overview
- Engle-Granger cointegration testing across FTSE 100 universe
- Ornstein-Uhlenbeck process fitted to spread dynamics (half-life: 12.21 days)
- Z-score entry/exit signals backtested over 2-year window
- Sharpe ratio: 0.763 | Max drawdown: 12.97% vs 27.17% buy-and-hold
- PCA factor decomposition for market/sector neutrality

## Files
- step1_data.py — data download and cleaning
- step2_cointegration.py — Engle-Granger testing
- step3_signals.py — OU process and z-score signals
- step4_backtest.py — P&L, Sharpe, drawdown
- step5_pca.py — PCA factor decomposition

## Requirements
pip install pandas numpy matplotlib statsmodels yfinance scipy scikit-learn


