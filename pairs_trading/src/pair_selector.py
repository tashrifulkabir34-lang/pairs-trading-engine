"""
pair_selector.py
----------------
Orchestrates the full pair screening pipeline:
  1. Correlation filter
  2. Engle-Granger cointegration test
  3. Johansen cointegration test (confirmation)
  4. Ranking by cointegration strength
  5. Formation / trading window split

Designed to be called once before the backtest.
"""

import logging
from dataclasses import dataclass

import pandas as pd

from cointegration import (
    screen_universe,
    cointegration_report,
    PairResult,
)

logger = logging.getLogger(__name__)


@dataclass
class SelectorConfig:
    """Configuration for the pair selection stage."""
    formation_months: int   = 12    # History used for cointegration screening
    trading_months:   int   = 6     # Out-of-sample trading window
    correlation_min:  float = 0.80  # Minimum Pearson correlation
    eg_pvalue_max:    float = 0.05  # Max EG p-value to accept
    top_n_pairs:      int   = 5     # How many pairs to trade


def split_windows(
    prices: pd.DataFrame,
    formation_months: int,
    trading_months: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the price DataFrame into formation (in-sample) and trading (OOS) windows.

    Uses calendar month arithmetic so the split is consistent regardless of
    trading day counts.

    Parameters
    ----------
    prices : pd.DataFrame  (DatetimeIndex)
    formation_months : int
    trading_months : int

    Returns
    -------
    (formation_df, trading_df)
    """
    total_end = prices.index[-1]
    split_date = total_end - pd.DateOffset(months=trading_months)
    form_start = split_date - pd.DateOffset(months=formation_months)

    formation = prices.loc[form_start:split_date]
    trading   = prices.loc[split_date:]

    logger.info(
        f"Formation window: {formation.index[0].date()} → {formation.index[-1].date()} "
        f"({len(formation)} days)"
    )
    logger.info(
        f"Trading window:   {trading.index[0].date()} → {trading.index[-1].date()} "
        f"({len(trading)} days)"
    )
    return formation, trading


def select_pairs(
    prices: pd.DataFrame,
    config: SelectorConfig = None,
) -> tuple[list[PairResult], pd.DataFrame, pd.DataFrame]:
    """
    Run the full pair selection pipeline.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history; DatetimeIndex.
    config : SelectorConfig

    Returns
    -------
    selected_pairs : list of PairResult
    formation_df   : pd.DataFrame (in-sample prices)
    trading_df     : pd.DataFrame (OOS prices)
    """
    cfg = config or SelectorConfig()

    formation_df, trading_df = split_windows(
        prices, cfg.formation_months, cfg.trading_months
    )

    logger.info("Running cointegration screening on formation window …")
    selected_pairs = screen_universe(
        prices=formation_df,
        correlation_threshold=cfg.correlation_min,
        eg_pvalue_threshold=cfg.eg_pvalue_max,
        top_n=cfg.top_n_pairs,
    )

    if not selected_pairs:
        logger.warning("No cointegrated pairs found — relaxing correlation threshold to 0.70.")
        selected_pairs = screen_universe(
            prices=formation_df,
            correlation_threshold=0.70,
            eg_pvalue_threshold=cfg.eg_pvalue_max,
            top_n=cfg.top_n_pairs,
        )

    logger.info(f"Selected {len(selected_pairs)} pairs for trading.")
    for pr in selected_pairs:
        logger.info(f"  {pr.ticker_y}/{pr.ticker_x} | corr={pr.correlation:.3f} | "
                    f"EG p={pr.eg.eg_pvalue:.4f} | β={pr.eg.hedge_ratio_ols:.4f}")

    return selected_pairs, formation_df, trading_df


def save_cointegration_report(
    pair_results: list[PairResult],
    output_path: str = "results/cointegration_report.csv",
) -> pd.DataFrame:
    """Save cointegration test results to CSV."""
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    report = cointegration_report(pair_results)
    report.to_csv(output_path, index=False)
    logger.info(f"Cointegration report saved → {output_path}")
    return report
