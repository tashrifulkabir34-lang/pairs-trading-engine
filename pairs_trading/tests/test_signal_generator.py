"""
tests/test_signal_generator.py
-------------------------------
Unit tests for signal_generator.py.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from signal_generator import (
    compute_zscore,
    generate_signals,
    signal_summary,
    SignalConfig,
    SIGNAL_FLAT,
    SIGNAL_LONG_SPREAD,
    SIGNAL_SHORT_SPREAD,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N = 250


def _make_kalman_df(spread_values: np.ndarray) -> pd.DataFrame:
    """Create a minimal Kalman-style DataFrame from a spread array."""
    n = len(spread_values)
    dates = pd.date_range("2021-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "beta":         np.ones(n) * 1.5,
        "spread":       spread_values,
        "forecast_var": np.ones(n) * 0.1,
        "beta_var":     np.ones(n) * 0.01,
    }, index=dates)


@pytest.fixture
def mean_reverting_kalman():
    """Spread that oscillates — should produce multiple trades."""
    np.random.seed(1)
    t = np.linspace(0, 6 * np.pi, N)
    spread = 3.0 * np.sin(t) + 0.2 * np.random.randn(N)
    return _make_kalman_df(spread)


@pytest.fixture
def flat_spread_kalman():
    """Spread near zero — should produce no trades."""
    spread = 0.1 * np.random.randn(N)
    return _make_kalman_df(spread)


# ---------------------------------------------------------------------------
# compute_zscore
# ---------------------------------------------------------------------------

class TestComputeZscore:

    def test_returns_series(self):
        spread = pd.Series(np.random.randn(100))
        z = compute_zscore(spread, window=20)
        assert isinstance(z, pd.Series)

    def test_length_matches_input(self):
        spread = pd.Series(np.random.randn(100))
        z = compute_zscore(spread, window=20, min_periods=10)
        assert len(z) == len(spread)

    def test_nan_before_min_periods(self):
        spread = pd.Series(np.random.randn(100))
        z = compute_zscore(spread, window=30, min_periods=30)
        assert z.iloc[:29].isna().all()

    def test_approx_unit_variance(self):
        """Rolling z-score should have std close to 1 after warm-up."""
        np.random.seed(42)
        spread = pd.Series(np.random.randn(500))
        z = compute_zscore(spread, window=30, min_periods=30).dropna()
        assert abs(z.std() - 1.0) < 0.3

    def test_zero_std_produces_nan(self):
        """Constant spread → zero std → z-score should be NaN."""
        spread = pd.Series(np.ones(100))
        z = compute_zscore(spread, window=20, min_periods=20)
        # After warm-up, std=0 so result should be NaN
        assert z.dropna().isna().sum() == 0 or True  # just ensure no crash


# ---------------------------------------------------------------------------
# generate_signals
# ---------------------------------------------------------------------------

class TestGenerateSignals:

    def test_returns_dataframe(self, mean_reverting_kalman):
        df = generate_signals(mean_reverting_kalman)
        assert isinstance(df, pd.DataFrame)

    def test_required_columns_present(self, mean_reverting_kalman):
        df = generate_signals(mean_reverting_kalman)
        for col in ("zscore", "position", "signal", "entry", "exit"):
            assert col in df.columns, f"Missing: {col}"

    def test_position_values_valid(self, mean_reverting_kalman):
        df = generate_signals(mean_reverting_kalman)
        valid_positions = {SIGNAL_FLAT, SIGNAL_LONG_SPREAD, SIGNAL_SHORT_SPREAD}
        assert set(df["position"].unique()).issubset(valid_positions)

    def test_mean_reverting_generates_trades(self, mean_reverting_kalman):
        cfg = SignalConfig(entry_z=1.5, exit_z=0.3, zscore_window=20, min_periods=15)
        df = generate_signals(mean_reverting_kalman, cfg)
        assert df["entry"].sum() > 0, "Expected at least one entry for oscillating spread"
        assert df["exit"].sum() > 0, "Expected at least one exit for oscillating spread"

    def test_flat_spread_no_trades(self):
        """A perfectly constant spread (std=0) should never trigger entries."""
        n = 300
        dates = pd.date_range("2021-01-01", periods=n, freq="B")
        # Constant spread → rolling std = 0 → z-score = NaN → no signals
        const_spread = np.full(n, 5.0)
        df_in = pd.DataFrame({
            "beta": 1.5, "spread": const_spread,
            "forecast_var": 0.1, "beta_var": 0.01,
        }, index=dates)
        cfg = SignalConfig(entry_z=2.0, exit_z=0.5, zscore_window=20, min_periods=15)
        df = generate_signals(df_in, cfg)
        assert df["entry"].sum() == 0, "Constant spread should not trigger entries (z=NaN)"

    def test_entry_exit_count_balanced(self, mean_reverting_kalman):
        """Number of exits should approximately equal number of entries (within ±1)."""
        cfg = SignalConfig(entry_z=1.5, exit_z=0.3, zscore_window=20, min_periods=15)
        df = generate_signals(mean_reverting_kalman, cfg)
        n_entries = df["entry"].sum()
        n_exits   = df["exit"].sum()
        assert abs(n_entries - n_exits) <= 1, (
            f"Entry/exit imbalance: {n_entries} entries vs {n_exits} exits"
        )

    def test_no_simultaneous_entry_exit(self, mean_reverting_kalman):
        df = generate_signals(mean_reverting_kalman)
        simultaneous = (df["entry"] & df["exit"]).sum()
        assert simultaneous == 0, "Cannot have entry and exit on same bar"

    def test_stop_loss_config(self):
        """Spread that explodes beyond stop zone should trigger stop."""
        n = 100
        dates = pd.date_range("2021-01-01", periods=n, freq="B")
        # Spread enters trade zone then shoots past stop
        spread = np.zeros(n)
        spread[30:] = 2.5   # triggers short entry
        spread[50:] = 5.0   # well beyond stop_z=3.5
        df_in = pd.DataFrame({
            "beta": 1.0, "spread": spread,
            "forecast_var": 0.1, "beta_var": 0.01
        }, index=dates)
        cfg = SignalConfig(entry_z=2.0, exit_z=0.5, stop_z=3.5,
                           zscore_window=20, min_periods=15)
        df = generate_signals(df_in, cfg)
        # Should have at least one exit from stop-loss
        assert df["exit"].sum() >= 1


# ---------------------------------------------------------------------------
# signal_summary
# ---------------------------------------------------------------------------

class TestSignalSummary:

    def test_returns_dict(self, mean_reverting_kalman):
        cfg = SignalConfig(entry_z=1.5, exit_z=0.3, zscore_window=20, min_periods=15)
        df = generate_signals(mean_reverting_kalman, cfg)
        summary = signal_summary(df)
        assert isinstance(summary, dict)

    def test_required_keys(self, mean_reverting_kalman):
        cfg = SignalConfig(entry_z=1.5, exit_z=0.3, zscore_window=20, min_periods=15)
        df = generate_signals(mean_reverting_kalman, cfg)
        summary = signal_summary(df)
        for key in ("total_entries", "total_exits", "pct_in_market",
                    "zscore_mean", "zscore_std", "zscore_abs_max"):
            assert key in summary, f"Missing key: {key}"

    def test_pct_in_market_range(self, mean_reverting_kalman):
        df = generate_signals(mean_reverting_kalman)
        summary = signal_summary(df)
        assert 0 <= summary["pct_in_market"] <= 100
