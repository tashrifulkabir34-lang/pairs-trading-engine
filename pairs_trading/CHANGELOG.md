# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] — 2026-03-31

### Added
- `src/cointegration.py` — Engle-Granger two-step test, Johansen trace & max-eigenvalue test, universe screener with correlation pre-filter and rank scoring
- `src/kalman_filter.py` — Online Kalman Filter for time-varying hedge ratio β_t; configurable `delta` and observation noise; full `run()` vectorised method
- `src/signal_generator.py` — Rolling z-score computation; stateful entry/exit/stop-loss signal state machine; `signal_summary()` statistics
- `src/pair_selector.py` — Formation/trading window split; orchestrated EG + Johansen screening; CSV cointegration report export
- `src/backtest_engine.py` — Backtrader-based pairs strategy; dollar-neutral position sizing; custom `PandasSignalData` feed with Kalman lines; trade log output
- `src/metrics.py` — Standalone performance metrics (Sharpe, Calmar, max drawdown, win rate, profit factor) with no Backtrader dependency
- `src/report_generator.py` — Self-contained HTML tearsheet with embedded base64 PNG charts (equity curve, drawdown, z-score, hedge ratio, per-trade P&L)
- `src/data_loader.py` — yfinance universe fetcher with local parquet cache; 25-ticker default universe
- `run_strategy.py` — Full pipeline entry point; reads `config/strategy.yaml`; writes all outputs to `results/`
- `config/strategy.yaml` — YAML configuration file for all strategy parameters
- `tests/test_cointegration.py` — 15 unit tests for EG, Johansen, and screening
- `tests/test_kalman_filter.py` — 12 unit tests including convergence, reactivity, and performance benchmarks
- `tests/test_signal_generator.py` — 12 unit tests for z-score, entry/exit state machine, and stop-loss
- `tests/test_integration.py` — 22 end-to-end integration tests using synthetic data; no network required
- `notebooks/pairs_trading_full_walkthrough.ipynb` — Step-by-step Jupyter walkthrough with charts
- `docs/methodology.md` — Full mathematical derivation: EG, Johansen, Kalman recursion, signal rules, metrics formulas
- `.github/workflows/ci.yml` — GitHub Actions CI across Python 3.10 / 3.11 / 3.12

---

## [Unreleased]

### Planned
- Rolling window re-estimation of cointegration (regime-aware pair rotation)
- Ornstein-Uhlenbeck process parameter estimation for half-life–based exit
- Multi-pair portfolio with correlation-adjusted position sizing
- Live paper trading mode via Alpaca API
- Parameter sensitivity analysis (entry_z sweep, delta sweep)
