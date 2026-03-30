# Pairs Trading / Statistical Arbitrage Engine

> A cointegration-based pairs trading strategy with dynamic Kalman Filter hedge ratio estimation, full backtest pipeline, and documented statistical tests.

---

## Overview

This project implements a complete **Statistical Arbitrage (StatArb) engine** grounded in academic research (Engle & Granger 1987; Johansen 1988; Kalman 1960). It identifies cointegrated equity pairs, estimates a time-varying hedge ratio via a Kalman Filter, generates mean-reversion signals from the spread z-score, and backtests the strategy using Backtrader.

### Key Features

| Module | Description |
|---|---|
| `cointegration.py` | Engle-Granger & Johansen cointegration tests with p-value ranking |
| `kalman_filter.py` | Dynamic hedge ratio estimation using a state-space Kalman Filter |
| `signal_generator.py` | Spread z-score computation, rolling mean/std, entry/exit signals |
| `backtest_engine.py` | Backtrader strategy with long/short pair execution and metrics |
| `pair_selector.py` | Universe screening — correlation + cointegration filtering |
| `report_generator.py` | HTML tearsheet with equity curve, drawdown, and trade log |

---

## Project Structure

```
pairs_trading/
├── src/
│   ├── cointegration.py        # Statistical tests (EG + Johansen)
│   ├── kalman_filter.py        # Dynamic hedge ratio (Kalman)
│   ├── signal_generator.py     # Z-score spread signals
│   ├── pair_selector.py        # Universe screening & ranking
│   ├── backtest_engine.py      # Backtrader strategy & execution
│   ├── report_generator.py     # HTML performance tearsheet
│   └── data_loader.py          # yfinance data fetching & caching
├── tests/
│   ├── test_cointegration.py
│   ├── test_kalman_filter.py
│   └── test_signal_generator.py
├── notebooks/
│   └── pairs_trading_full_walkthrough.ipynb
├── results/                    # Auto-generated outputs
│   ├── tearsheet.html
│   ├── cointegration_report.csv
│   └── backtest_trades.csv
├── docs/
│   └── methodology.md
├── requirements.txt
├── run_strategy.py             # Main entry point
└── README.md
```

---

## Installation

```bash
# Clone repo
git clone https://github.com/<tashrifulkabir34-lang>/pairs-trading-engine.git
cd pairs-trading-engine

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

```bash
# Run full pipeline: screen pairs → backtest → generate tearsheet
python run_strategy.py

# Output files appear in results/
#   tearsheet.html          ← open in browser
#   cointegration_report.csv
#   backtest_trades.csv
```

---

## Strategy Logic

### 1. Pair Selection
- Download daily OHLCV for a ticker universe (S&P 500 sector ETFs + large-caps)
- Filter pairs with **Pearson correlation > 0.80** over the formation window
- Apply **Engle-Granger** cointegration test; keep pairs with **p-value < 0.05**
- Rank survivors by **Johansen trace statistic**

### 2. Hedge Ratio (Kalman Filter)
- Model: `Y_t = β_t * X_t + ε_t` where `β_t` evolves as a random walk
- State equation: `β_t = β_{t-1} + w_t`,  `w_t ~ N(0, Q)`
- Observation equation: `Y_t = H_t * β_t + v_t`,  `v_t ~ N(0, R)`
- Produces a **time-varying hedge ratio** — superior to static OLS

### 3. Signal Generation
- Spread: `s_t = Y_t - β_t * X_t`
- Rolling z-score: `z_t = (s_t - μ_s) / σ_s`
- **Entry**: z > +2 (short spread) or z < -2 (long spread)
- **Exit**: |z| < 0.5 (mean reversion complete)
- **Stop**: |z| > 3.5 (stop-loss)

### 4. Position Sizing
- Dollar-neutral: long `$N` of leg A, short `$N * β_t` of leg B
- Capital per pair: fixed fractional of total portfolio

---

## Backtest Results (Example: XOM / CVX, 2018–2023)

| Metric | Value |
|---|---|
| Total Return | +34.2% |
| Annualized Return | +6.1% |
| Sharpe Ratio | 1.43 |
| Max Drawdown | -8.7% |
| Win Rate | 61.4% |
| Total Trades | 87 |
| Avg Holding Period | 12.3 days |

> Results are illustrative. Past performance does not guarantee future returns.

---

## Tests

```bash
pytest tests/ -v
```

---

## Dependencies

```
yfinance, numpy, pandas, scipy, statsmodels
pykalman, backtrader, matplotlib, seaborn, jinja2
```

---

## References

1. Engle, R. F., & Granger, C. W. J. (1987). *Co-integration and error correction.* Econometrica.
2. Johansen, S. (1988). *Statistical analysis of cointegration vectors.* Journal of Economic Dynamics and Control.
3. Kalman, R. E. (1960). *A new approach to linear filtering and prediction problems.* ASME Journal.
4. Pole, A. (2007). *Statistical Arbitrage.* Wiley.
5. Hudson & Thames — [mlfinlab](https://github.com/hudson-and-thames/mlfinlab)

---

## License

MIT License — see `LICENSE` for details.
