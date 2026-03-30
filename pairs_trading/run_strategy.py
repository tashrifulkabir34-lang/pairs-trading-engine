"""
run_strategy.py
---------------
Main entry point for the Pairs Trading / Statistical Arbitrage Engine.

Pipeline
--------
1. Load price data (yfinance, with local parquet cache)
2. Screen universe for cointegrated pairs (EG + Johansen)
3. Estimate dynamic hedge ratios via Kalman Filter
4. Generate mean-reversion signals (z-score entry/exit)
5. Backtest each pair via Backtrader
6. Save cointegration report, trade log, and HTML tearsheet

Usage
-----
    python run_strategy.py

All outputs are written to the  results/  directory.
"""

import logging
import os
import sys

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd

from data_loader     import fetch_universe, DEFAULT_UNIVERSE
from pair_selector   import select_pairs, save_cointegration_report, SelectorConfig
from kalman_filter   import KalmanHedgeRatio, KalmanFilterConfig
from signal_generator import generate_signals, SignalConfig, signal_summary
from backtest_engine import run_backtest
from report_generator import generate_tearsheet

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration  (edit these to customise the run)
# ---------------------------------------------------------------------------

START_DATE  = "2018-01-01"
END_DATE    = "2023-12-31"

SELECTOR_CFG = SelectorConfig(
    formation_months=18,
    trading_months=12,
    correlation_min=0.80,
    eg_pvalue_max=0.05,
    top_n_pairs=5,
)

KALMAN_CFG = KalmanFilterConfig(
    delta=5e-5,        # Slower adaptation → smoother β
    obs_noise_var=1e-3,
)

SIGNAL_CFG = SignalConfig(
    entry_z=2.0,
    exit_z=0.5,
    stop_z=3.5,
    zscore_window=30,
    min_periods=20,
)

STARTING_CASH     = 100_000.0
CAPITAL_PER_PAIR  =  40_000.0
COMMISSION        =   0.001      # 10 bps per side

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 60)
    logger.info("  Pairs Trading / Statistical Arbitrage Engine")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load Data
    # ------------------------------------------------------------------
    logger.info(f"Fetching universe: {len(DEFAULT_UNIVERSE)} tickers "
                f"[{START_DATE} → {END_DATE}]")
    prices = fetch_universe(DEFAULT_UNIVERSE, START_DATE, END_DATE, use_cache=True)
    logger.info(f"Universe loaded: {prices.shape[0]} days × {prices.shape[1]} tickers")

    # ------------------------------------------------------------------
    # 2. Pair Selection (EG + Johansen)
    # ------------------------------------------------------------------
    selected_pairs, formation_df, trading_df = select_pairs(prices, SELECTOR_CFG)

    coint_report = save_cointegration_report(
        selected_pairs,
        output_path=os.path.join(RESULTS_DIR, "cointegration_report.csv"),
    )
    logger.info(f"\nCointegration Report:\n{coint_report.to_string(index=False)}\n")

    if not selected_pairs:
        logger.error("No cointegrated pairs found. Exiting.")
        return

    # ------------------------------------------------------------------
    # 3-5. Per-pair: Kalman → Signals → Backtest → Tearsheet
    # ------------------------------------------------------------------
    all_trades = []
    all_metrics = []

    # Use trading window prices for backtest
    backtest_prices = trading_df.copy()

    for pair_result in selected_pairs:
        y_ticker = pair_result.ticker_y
        x_ticker = pair_result.ticker_x
        label    = f"{y_ticker}/{x_ticker}"

        logger.info(f"\n{'─'*50}")
        logger.info(f"  Processing pair: {label}")
        logger.info(f"{'─'*50}")

        # Guard: both tickers must be in trading_df
        if y_ticker not in backtest_prices or x_ticker not in backtest_prices:
            logger.warning(f"Skipping {label} — ticker not in trading data.")
            continue

        # --- Kalman Filter ---
        kf = KalmanHedgeRatio(KALMAN_CFG)
        kalman_df = kf.run(backtest_prices[y_ticker], backtest_prices[x_ticker])

        # --- Signal Generation ---
        signal_df = generate_signals(kalman_df, SIGNAL_CFG)
        sig_stats = signal_summary(signal_df)
        logger.info(
            f"  Signals: {sig_stats['total_entries']} entries | "
            f"{sig_stats['pct_in_market']}% time in market | "
            f"z-score range [{-sig_stats['zscore_abs_max']:.2f}, "
            f"{sig_stats['zscore_abs_max']:.2f}]"
        )

        # --- Backtest ---
        metrics, trades_df, portfolio_values = run_backtest(
            prices=backtest_prices,
            ticker_y=y_ticker,
            ticker_x=x_ticker,
            signal_df=signal_df,
            starting_cash=STARTING_CASH,
            capital_per_pair=CAPITAL_PER_PAIR,
            commission=COMMISSION,
            verbose=True,
        )

        metrics["pair"] = label
        all_metrics.append(metrics)

        if not trades_df.empty:
            trades_df["pair"] = label
            all_trades.append(trades_df)

        # --- Tearsheet ---
        tearsheet_path = os.path.join(RESULTS_DIR, f"tearsheet_{y_ticker}_{x_ticker}.html")
        generate_tearsheet(
            ticker_y=y_ticker,
            ticker_x=x_ticker,
            metrics=metrics,
            signal_df=signal_df,
            trades_df=trades_df,
            portfolio_values=portfolio_values,
            output_path=tearsheet_path,
        )

        logger.info(
            f"  ✓ {label} | Return={metrics['total_return_pct']}% "
            f"Sharpe={metrics['sharpe_ratio']} MaxDD={metrics['max_drawdown_pct']}%"
        )

    # ------------------------------------------------------------------
    # 6. Save combined outputs
    # ------------------------------------------------------------------
    if all_trades:
        all_trades_df = pd.concat(all_trades, ignore_index=True)
        trades_path   = os.path.join(RESULTS_DIR, "backtest_trades.csv")
        all_trades_df.to_csv(trades_path, index=False)
        logger.info(f"\nTrade log saved → {trades_path} ({len(all_trades_df)} trades)")

    if all_metrics:
        metrics_df   = pd.DataFrame(all_metrics)
        cols         = ["pair"] + [c for c in metrics_df.columns if c != "pair"]
        metrics_df   = metrics_df[cols]
        metrics_path = os.path.join(RESULTS_DIR, "metrics_summary.csv")
        metrics_df.to_csv(metrics_path, index=False)

        logger.info("\n" + "=" * 60)
        logger.info("  SUMMARY RESULTS")
        logger.info("=" * 60)
        logger.info(
            metrics_df[["pair", "total_return_pct", "sharpe_ratio",
                         "max_drawdown_pct", "n_trades", "win_rate_pct"]].to_string(index=False)
        )

    logger.info("\n✓ Pipeline complete. Check results/ for outputs.")


if __name__ == "__main__":
    main()
