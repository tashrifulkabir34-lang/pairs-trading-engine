"""
tests/test_kalman_filter.py
----------------------------
Unit tests for kalman_filter.py.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from kalman_filter import KalmanHedgeRatio, KalmanFilterConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N = 300

@pytest.fixture
def simple_pair():
    np.random.seed(0)
    dates = pd.date_range("2020-01-01", periods=N, freq="B")
    x = pd.Series(np.cumsum(np.random.randn(N)) + 100, index=dates, name="X")
    y = pd.Series(1.8 * x.values + 0.5 * np.random.randn(N), index=dates, name="Y")
    return y, x


@pytest.fixture
def default_kf():
    return KalmanHedgeRatio()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestKalmanHedgeRatio:

    def test_run_returns_dataframe(self, simple_pair, default_kf):
        y, x = simple_pair
        df = default_kf.run(y, x)
        assert isinstance(df, pd.DataFrame)

    def test_output_columns(self, simple_pair, default_kf):
        y, x = simple_pair
        df = default_kf.run(y, x)
        for col in ("beta", "spread", "forecast_var", "beta_var"):
            assert col in df.columns, f"Missing column: {col}"

    def test_output_length_matches_input(self, simple_pair, default_kf):
        y, x = simple_pair
        df = default_kf.run(y, x)
        common = y.index.intersection(x.index)
        assert len(df) == len(common)

    def test_beta_converges_toward_true_value(self, simple_pair):
        """After enough observations, β should be near 1.8 (true value)."""
        y, x = simple_pair
        kf = KalmanHedgeRatio(KalmanFilterConfig(delta=1e-4))
        df = kf.run(y, x)
        final_beta = df["beta"].iloc[-50:].mean()
        assert abs(final_beta - 1.8) < 0.5, (
            f"Beta {final_beta:.4f} did not converge toward 1.8"
        )

    def test_no_nan_in_output(self, simple_pair, default_kf):
        y, x = simple_pair
        df = default_kf.run(y, x)
        assert not df["beta"].isna().any()
        assert not df["spread"].isna().any()

    def test_forecast_var_positive(self, simple_pair, default_kf):
        y, x = simple_pair
        df = default_kf.run(y, x)
        assert (df["forecast_var"] > 0).all()

    def test_beta_var_positive(self, simple_pair, default_kf):
        y, x = simple_pair
        df = default_kf.run(y, x)
        assert (df["beta_var"] > 0).all()

    def test_single_update(self, default_kf):
        beta, spread, fvar = default_kf.update(105.0, 70.0)
        assert isinstance(beta, float)
        assert isinstance(spread, float)
        assert isinstance(fvar, float)
        assert fvar > 0

    def test_state_resets_on_run(self, simple_pair):
        """Calling run() twice should give identical results (state reset)."""
        y, x = simple_pair
        kf = KalmanHedgeRatio()
        df1 = kf.run(y, x)
        df2 = kf.run(y, x)
        pd.testing.assert_frame_equal(df1, df2)

    def test_high_delta_more_reactive(self, simple_pair):
        """Higher delta → larger beta_var (more uncertainty, more reactive)."""
        y, x = simple_pair
        kf_low  = KalmanHedgeRatio(KalmanFilterConfig(delta=1e-6))
        kf_high = KalmanHedgeRatio(KalmanFilterConfig(delta=1e-2))
        df_low  = kf_low.run(y, x)
        df_high = kf_high.run(y, x)
        assert df_high["beta"].std() > df_low["beta"].std(), (
            "Higher delta should produce more variable beta estimates"
        )

    def test_misaligned_index(self):
        """Kalman Filter should handle partially overlapping indices gracefully."""
        dates_y = pd.date_range("2021-01-01", periods=200, freq="B")
        dates_x = pd.date_range("2021-06-01", periods=200, freq="B")
        np.random.seed(7)
        y = pd.Series(np.cumsum(np.random.randn(200)) + 50, index=dates_y, name="Y")
        x = pd.Series(np.cumsum(np.random.randn(200)) + 50, index=dates_x, name="X")
        kf = KalmanHedgeRatio()
        df = kf.run(y, x)
        assert len(df) > 0

    def test_config_defaults(self):
        cfg = KalmanFilterConfig()
        assert cfg.delta > 0
        assert cfg.obs_noise_var > 0
        assert cfg.initial_beta == 1.0
        assert cfg.initial_var > 0

    def test_large_series_performance(self):
        """Should complete 2000-observation run in reasonable time."""
        import time
        np.random.seed(42)
        n = 2000
        dates = pd.date_range("2010-01-01", periods=n, freq="B")
        x = pd.Series(np.cumsum(np.random.randn(n)) + 100, index=dates, name="X")
        y = pd.Series(2.0 * x + 0.5 * np.random.randn(n), index=dates, name="Y")
        kf = KalmanHedgeRatio()
        t0 = time.time()
        kf.run(y, x)
        elapsed = time.time() - t0
        assert elapsed < 5.0, f"Kalman run took {elapsed:.1f}s (too slow)"
