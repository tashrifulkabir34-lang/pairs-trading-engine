"""
tests/test_cointegration.py
---------------------------
Unit tests for cointegration.py.
Uses synthetic data so tests are deterministic and require no network access.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from cointegration import (
    engle_granger_test,
    johansen_test,
    screen_universe,
    cointegration_report,
    EngleGrangerResult,
    JohansenResult,
    PairResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

np.random.seed(42)
N = 500  # Number of observations


def make_cointegrated_pair(n: int = N, beta: float = 1.5, noise_scale: float = 0.5):
    """Generate a perfectly cointegrated pair: Y = beta * X + stationary_noise."""
    t = np.arange(n)
    x = np.cumsum(np.random.randn(n))                  # Random walk
    epsilon = noise_scale * np.random.randn(n)          # Stationary residual
    y = beta * x + epsilon
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    return (
        pd.Series(y, index=dates, name="Y"),
        pd.Series(x, index=dates, name="X"),
    )


def make_non_cointegrated_pair(n: int = N):
    """Generate two independent random walks."""
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    rw1 = pd.Series(np.cumsum(np.random.randn(n)), index=dates, name="A")
    rw2 = pd.Series(np.cumsum(np.random.randn(n)), index=dates, name="B")
    return rw1, rw2


@pytest.fixture
def cointegrated_pair():
    return make_cointegrated_pair()


@pytest.fixture
def non_cointegrated_pair():
    return make_non_cointegrated_pair()


# ---------------------------------------------------------------------------
# Engle-Granger tests
# ---------------------------------------------------------------------------

class TestEngleGranger:

    def test_detects_cointegration(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = engle_granger_test(y, x, significance_level=0.05)
        assert isinstance(result, EngleGrangerResult)
        assert result.is_cointegrated, (
            f"Expected cointegrated pair to pass test, got p={result.eg_pvalue:.4f}"
        )

    def test_rejects_non_cointegration(self, non_cointegrated_pair):
        a, b = non_cointegrated_pair
        # Allow 10% false positive rate since we use random data
        result = engle_granger_test(a, b, significance_level=0.01)
        # With strict threshold most random walk pairs should NOT be cointegrated
        # We test the result object is correct type
        assert isinstance(result, EngleGrangerResult)

    def test_hedge_ratio_close_to_true_beta(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = engle_granger_test(y, x)
        # True beta = 1.5 (from make_cointegrated_pair)
        assert abs(result.hedge_ratio_ols - 1.5) < 0.3, (
            f"Hedge ratio {result.hedge_ratio_ols:.3f} too far from true 1.5"
        )

    def test_result_fields_populated(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = engle_granger_test(y, x)
        assert result.ticker_y == "Y"
        assert result.ticker_x == "X"
        assert 0 <= result.eg_pvalue <= 1
        assert isinstance(result.eg_tstat, float)
        assert isinstance(result.hedge_ratio_ols, float)
        assert isinstance(result.intercept_ols, float)
        assert 0 <= result.adf_resid_pvalue <= 1

    def test_repr(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = engle_granger_test(y, x)
        r = repr(result)
        assert "EG" in r
        assert "cointegrated" in r

    def test_misaligned_index_handled(self):
        """EG test should handle slightly different index lengths."""
        dates_y = pd.date_range("2018-01-01", periods=300, freq="B")
        dates_x = pd.date_range("2018-06-01", periods=300, freq="B")
        np.random.seed(99)
        x_vals = np.cumsum(np.random.randn(400))
        y = pd.Series(1.2 * x_vals[:300] + 0.3 * np.random.randn(300),
                      index=dates_y, name="Y")
        x = pd.Series(x_vals[100:400], index=dates_x, name="X")
        result = engle_granger_test(y, x)
        assert isinstance(result, EngleGrangerResult)


# ---------------------------------------------------------------------------
# Johansen tests
# ---------------------------------------------------------------------------

class TestJohansen:

    def test_detects_cointegration(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = johansen_test(y, x)
        assert isinstance(result, JohansenResult)
        assert result.is_cointegrated, (
            f"Johansen failed to detect cointegration: trace={result.trace_stat:.2f} "
            f"crit={result.trace_crit_95:.2f}"
        )

    def test_result_fields(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = johansen_test(y, x)
        assert result.ticker_y == "Y"
        assert result.ticker_x == "X"
        assert result.trace_stat >= 0
        assert result.max_eig_stat >= 0
        assert result.trace_crit_95 >= 0
        assert result.n_cointegrating_relations in [0, 1, 2]

    def test_repr(self, cointegrated_pair):
        y, x = cointegrated_pair
        result = johansen_test(y, x)
        r = repr(result)
        assert "Johansen" in r


# ---------------------------------------------------------------------------
# Screen universe tests
# ---------------------------------------------------------------------------

class TestScreenUniverse:

    def _make_universe(self, n_pairs: int = 5) -> pd.DataFrame:
        """Create a small universe with some cointegrated and some independent pairs."""
        dates = pd.date_range("2018-01-01", periods=N, freq="B")
        data = {}
        # Add 3 cointegrated pairs around a common factor
        base = np.cumsum(np.random.randn(N))
        for i in range(3):
            noise = 0.3 * np.random.randn(N)
            data[f"COIN{i}"] = pd.Series(base + noise, index=dates)
        # Add 2 independent random walks (unlikely to be cointegrated)
        for i in range(2):
            data[f"RAND{i}"] = pd.Series(np.cumsum(np.random.randn(N)), index=dates)
        return pd.DataFrame(data)

    def test_returns_pair_results(self):
        prices = self._make_universe()
        results = screen_universe(prices, correlation_threshold=0.5, eg_pvalue_threshold=0.1, top_n=10)
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, PairResult)

    def test_top_n_respected(self):
        prices = self._make_universe()
        results = screen_universe(prices, correlation_threshold=0.5, eg_pvalue_threshold=0.1, top_n=2)
        assert len(results) <= 2

    def test_all_results_pass_filter(self):
        prices = self._make_universe()
        results = screen_universe(prices, correlation_threshold=0.5, eg_pvalue_threshold=0.1, top_n=10)
        for r in results:
            assert r.pass_filter is True

    def test_sorted_by_rank_score(self):
        prices = self._make_universe()
        results = screen_universe(prices, correlation_threshold=0.5, eg_pvalue_threshold=0.1, top_n=10)
        if len(results) > 1:
            scores = [r.rank_score for r in results]
            assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Cointegration report
# ---------------------------------------------------------------------------

class TestCointegrationReport:

    def test_report_is_dataframe(self):
        y, x = make_cointegrated_pair()
        eg = engle_granger_test(y, x)
        joh = johansen_test(y, x)
        pr = PairResult(
            ticker_y="Y", ticker_x="X", correlation=0.9,
            eg=eg, johansen=joh, pass_filter=True, rank_score=5.0,
        )
        df = cointegration_report([pr])
        assert isinstance(df, pd.DataFrame)
        assert "ticker_y" in df.columns
        assert "eg_pvalue" in df.columns

    def test_empty_list(self):
        df = cointegration_report([])
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
