"""
cointegration.py
----------------
Implements Engle-Granger and Johansen cointegration tests for pair screening.

References
----------
- Engle & Granger (1987), Econometrica
- Johansen (1988), Journal of Economic Dynamics and Control
- statsmodels documentation: coint, vecm.coint_johansen
"""

import logging
from itertools import combinations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EngleGrangerResult:
    """Result of an Engle-Granger cointegration test for one pair."""
    ticker_y: str
    ticker_x: str
    eg_pvalue: float
    eg_tstat: float
    adf_resid_pvalue: float       # ADF on regression residuals
    hedge_ratio_ols: float        # Static OLS β
    intercept_ols: float
    is_cointegrated: bool         # p < significance_level

    def __repr__(self):
        return (
            f"EG({self.ticker_y}/{self.ticker_x}) "
            f"p={self.eg_pvalue:.4f} β={self.hedge_ratio_ols:.4f} "
            f"cointegrated={self.is_cointegrated}"
        )


@dataclass
class JohansenResult:
    """Result of a Johansen cointegration test for one pair."""
    ticker_y: str
    ticker_x: str
    trace_stat: float
    trace_crit_95: float
    max_eig_stat: float
    max_eig_crit_95: float
    n_cointegrating_relations: int   # 0, 1, or 2
    is_cointegrated: bool

    def __repr__(self):
        return (
            f"Johansen({self.ticker_y}/{self.ticker_x}) "
            f"trace={self.trace_stat:.2f} crit95={self.trace_crit_95:.2f} "
            f"r={self.n_cointegrating_relations}"
        )


@dataclass
class PairResult:
    """Combined screening result for a pair."""
    ticker_y: str
    ticker_x: str
    correlation: float
    eg: Optional[EngleGrangerResult] = None
    johansen: Optional[JohansenResult] = None
    pass_filter: bool = False
    rank_score: float = 0.0       # Lower is better (−log p)

    def summary_dict(self) -> dict:
        d = {
            "ticker_y": self.ticker_y,
            "ticker_x": self.ticker_x,
            "correlation": round(self.correlation, 4),
            "pass_filter": self.pass_filter,
            "rank_score": round(self.rank_score, 4),
        }
        if self.eg:
            d["eg_pvalue"] = round(self.eg.eg_pvalue, 6)
            d["eg_tstat"] = round(self.eg.eg_tstat, 4)
            d["hedge_ratio_ols"] = round(self.eg.hedge_ratio_ols, 4)
            d["adf_resid_pvalue"] = round(self.eg.adf_resid_pvalue, 6)
        if self.johansen:
            d["johansen_trace"] = round(self.johansen.trace_stat, 4)
            d["johansen_trace_crit95"] = round(self.johansen.trace_crit_95, 4)
            d["johansen_r"] = self.johansen.n_cointegrating_relations
        return d


# ---------------------------------------------------------------------------
# Core test functions
# ---------------------------------------------------------------------------

def engle_granger_test(
    y: pd.Series,
    x: pd.Series,
    significance_level: float = 0.05,
) -> EngleGrangerResult:
    """
    Run the Engle-Granger two-step cointegration test.

    Step 1: OLS regression y ~ β*x + c → obtain residuals ê
    Step 2: ADF unit root test on ê

    Parameters
    ----------
    y, x : pd.Series
        Price series (aligned, same index, no NaN).
    significance_level : float
        Threshold for declaring cointegration.

    Returns
    -------
    EngleGrangerResult
    """
    y = y.dropna()
    x = x.dropna()
    common_idx = y.index.intersection(x.index)
    y, x = y.loc[common_idx], x.loc[common_idx]

    # statsmodels coint returns (t-stat, p-value, critical values)
    t_stat, p_value, _ = coint(y, x)

    # OLS for static hedge ratio and residuals
    x_mat = np.column_stack([x.values, np.ones(len(x))])
    coeffs, *_ = np.linalg.lstsq(x_mat, y.values, rcond=None)
    beta, intercept = coeffs[0], coeffs[1]
    residuals = y.values - (beta * x.values + intercept)

    # ADF on residuals (no constant, no trend — residuals should be mean-zero)
    adf_result = adfuller(residuals, autolag="AIC", regression="n")
    adf_pvalue = adf_result[1]

    return EngleGrangerResult(
        ticker_y=y.name,
        ticker_x=x.name,
        eg_pvalue=p_value,
        eg_tstat=t_stat,
        adf_resid_pvalue=adf_pvalue,
        hedge_ratio_ols=beta,
        intercept_ols=intercept,
        is_cointegrated=(p_value < significance_level),
    )


def johansen_test(
    y: pd.Series,
    x: pd.Series,
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> JohansenResult:
    """
    Run the Johansen cointegration test (trace & max-eigenvalue statistics).

    Parameters
    ----------
    y, x : pd.Series
        Price series.
    det_order : int
        -1 = no constant, 0 = constant, 1 = constant + trend.
    k_ar_diff : int
        Number of lagged differences in the VECM.

    Returns
    -------
    JohansenResult
    """
    common_idx = y.index.intersection(x.index)
    data = pd.DataFrame({"y": y.loc[common_idx], "x": x.loc[common_idx]}).dropna()

    result = coint_johansen(data, det_order=det_order, k_ar_diff=k_ar_diff)

    # Trace test: H0: r <= 0 vs H1: r >= 1
    trace_stat = result.lr1[0]           # trace statistic for r=0
    trace_crit_95 = result.cvt[0, 1]    # 95% critical value

    # Max-eigenvalue test
    max_eig_stat = result.lr2[0]
    max_eig_crit_95 = result.cvm[0, 1]

    # Number of cointegrating relations (where trace > critical value)
    n_relations = int(np.sum(result.lr1 > result.cvt[:, 1]))

    return JohansenResult(
        ticker_y=y.name,
        ticker_x=x.name,
        trace_stat=trace_stat,
        trace_crit_95=trace_crit_95,
        max_eig_stat=max_eig_stat,
        max_eig_crit_95=max_eig_crit_95,
        n_cointegrating_relations=n_relations,
        is_cointegrated=(n_relations >= 1),
    )


# ---------------------------------------------------------------------------
# Universe screening
# ---------------------------------------------------------------------------

def screen_universe(
    prices: pd.DataFrame,
    correlation_threshold: float = 0.80,
    eg_pvalue_threshold: float = 0.05,
    top_n: int = 10,
) -> list[PairResult]:
    """
    Screen all pairs in the universe:
      1. Compute pairwise correlations → filter by threshold
      2. Apply Engle-Granger test
      3. Apply Johansen test for confirmation
      4. Rank surviving pairs by −log(EG p-value)

    Parameters
    ----------
    prices : pd.DataFrame
        Columns = tickers, rows = dates.
    correlation_threshold : float
        Minimum Pearson correlation to enter EG testing.
    eg_pvalue_threshold : float
        EG p-value required to pass screening.
    top_n : int
        Return only the top N ranked pairs.

    Returns
    -------
    list of PairResult, sorted by rank_score descending (best first).
    """
    tickers = list(prices.columns)
    corr_matrix = prices.pct_change().dropna().corr()
    results: list[PairResult] = []

    pairs = list(combinations(tickers, 2))
    logger.info(f"Testing {len(pairs)} pairs from {len(tickers)} tickers.")

    for y_ticker, x_ticker in pairs:
        corr = corr_matrix.loc[y_ticker, x_ticker]

        if abs(corr) < correlation_threshold:
            continue

        y = prices[y_ticker]
        x = prices[x_ticker]

        try:
            eg = engle_granger_test(y, x, eg_pvalue_threshold)
        except Exception as e:
            logger.warning(f"EG failed for {y_ticker}/{x_ticker}: {e}")
            continue

        if not eg.is_cointegrated:
            continue

        try:
            joh = johansen_test(y, x)
        except Exception as e:
            logger.warning(f"Johansen failed for {y_ticker}/{x_ticker}: {e}")
            joh = None

        rank_score = -np.log(eg.eg_pvalue + 1e-12)
        pr = PairResult(
            ticker_y=y_ticker,
            ticker_x=x_ticker,
            correlation=corr,
            eg=eg,
            johansen=joh,
            pass_filter=True,
            rank_score=rank_score,
        )
        results.append(pr)
        logger.info(f"  ✓ {pr}")

    results.sort(key=lambda r: r.rank_score, reverse=True)
    logger.info(f"Pairs passing filter: {len(results)}. Returning top {top_n}.")
    return results[:top_n]


def cointegration_report(pair_results: list[PairResult]) -> pd.DataFrame:
    """Convert list of PairResult to a summary DataFrame."""
    return pd.DataFrame([pr.summary_dict() for pr in pair_results])
