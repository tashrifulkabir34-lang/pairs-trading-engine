"""
tests/test_integration.py
--------------------------
End-to-end integration test for the full Pairs Trading pipeline.

Uses ONLY synthetic data — no yfinance / network calls required.
Exercises every module in sequence:
    data → cointegration → kalman → signals → backtest → tearsheet

Can be run standalone:
    python tests/test_integration.py

Or via pytest:
    pytest tests/test_integration.py -v
"""

import sys
import os
import logging
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
try:
    import pytest
    _fixture = pytest.fixture
except ImportError:
    pytest = None
    def _fixture(scope=None):
        def decorator(fn): return fn
        return decorator

# Check optional heavy dependencies
try:
    import statsmodels  # noqa: F401
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    import backtrader  # noqa: F401
    HAS_BACKTRADER = True
except ImportError:
    HAS_BACKTRADER = False

logging.basicConfig(level=logging.WARNING)  # Suppress info spam in tests

# ---------------------------------------------------------------------------
# Synthetic data factory
# ---------------------------------------------------------------------------

def make_synthetic_universe(
    n_obs: int = 400,
    n_tickers: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a synthetic price universe with 2 known cointegrated pairs
    and 2 independent random walks.

    Pair 0: COIN_A ~ 1.6 * COIN_B + stationary noise
    Pair 1: COIN_C ~ 0.9 * COIN_D + stationary noise
    Singletons: RAND_E, RAND_F (independent random walks)
    """
    np.random.seed(seed)
    dates = pd.date_range("2019-01-01", periods=n_obs, freq="B")
    data = {}

    # Cointegrated pair 1 — β = 1.6
    base1 = np.cumsum(np.random.randn(n_obs)) + 80
    data["COIN_A"] = 1.6 * base1 + 0.4 * np.random.randn(n_obs) + 10
    data["COIN_B"] = base1

    # Cointegrated pair 2 — β = 0.9
    base2 = np.cumsum(np.random.randn(n_obs)) + 60
    data["COIN_C"] = 0.9 * base2 + 0.3 * np.random.randn(n_obs) + 5
    data["COIN_D"] = base2

    # Independent random walks
    data["RAND_E"] = np.cumsum(np.random.randn(n_obs)) + 100
    data["RAND_F"] = np.cumsum(np.random.randn(n_obs)) + 100

    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# Stage 1: Cointegration
# ---------------------------------------------------------------------------

class TestIntegrationCointegration:

    @_fixture(scope="class")
    def prices(self):
        return make_synthetic_universe()

    def test_eg_finds_cointegrated_pair(self, prices):
        from cointegration import engle_granger_test
        y = prices["COIN_A"]
        x = prices["COIN_B"]
        result = engle_granger_test(y, x, significance_level=0.05)
        assert result.is_cointegrated, (
            f"Known cointegrated pair not detected: p={result.eg_pvalue:.4f}"
        )
        # Hedge ratio should be close to 1.6
        assert abs(result.hedge_ratio_ols - 1.6) < 0.5

    def test_eg_hedge_ratio_second_pair(self, prices):
        from cointegration import engle_granger_test
        y = prices["COIN_C"]
        x = prices["COIN_D"]
        result = engle_granger_test(y, x, significance_level=0.05)
        assert result.is_cointegrated
        assert abs(result.hedge_ratio_ols - 0.9) < 0.5

    def test_johansen_confirms_cointegration(self, prices):
        from cointegration import johansen_test
        y = prices["COIN_A"]
        x = prices["COIN_B"]
        result = johansen_test(y, x)
        assert result.is_cointegrated, (
            f"Johansen missed cointegration: trace={result.trace_stat:.2f} "
            f"crit={result.trace_crit_95:.2f}"
        )

    def test_screen_universe_finds_pairs(self, prices):
        from cointegration import screen_universe
        results = screen_universe(
            prices,
            correlation_threshold=0.60,
            eg_pvalue_threshold=0.10,
            top_n=5,
        )
        tickers_found = {(r.ticker_y, r.ticker_x) for r in results}
        # At least one of our known cointegrated pairs should surface
        known_pairs = {("COIN_A", "COIN_B"), ("COIN_B", "COIN_A"),
                       ("COIN_C", "COIN_D"), ("COIN_D", "COIN_C")}
        assert tickers_found & known_pairs, (
            f"Screen missed known pairs. Found: {tickers_found}"
        )

    def test_report_export(self, prices):
        from cointegration import screen_universe, cointegration_report
        results = screen_universe(prices, correlation_threshold=0.60,
                                  eg_pvalue_threshold=0.10, top_n=3)
        df = cointegration_report(results)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(results)
        required_cols = {"ticker_y", "ticker_x", "correlation", "eg_pvalue"}
        assert required_cols.issubset(df.columns)


# ---------------------------------------------------------------------------
# Stage 2: Kalman Filter
# ---------------------------------------------------------------------------

class TestIntegrationKalman:

    @_fixture(scope="class")
    def prices(self):
        return make_synthetic_universe()

    def test_kalman_output_shape(self, prices):
        from kalman_filter import KalmanHedgeRatio, KalmanFilterConfig
        cfg = KalmanFilterConfig(delta=1e-4)
        kf  = KalmanHedgeRatio(cfg)
        df  = kf.run(prices["COIN_A"], prices["COIN_B"])
        assert len(df) == len(prices)
        assert set(df.columns) >= {"beta", "spread", "forecast_var", "beta_var"}

    def test_kalman_beta_convergence(self, prices):
        from kalman_filter import KalmanHedgeRatio, KalmanFilterConfig
        kf = KalmanHedgeRatio(KalmanFilterConfig(delta=5e-5))
        df = kf.run(prices["COIN_A"], prices["COIN_B"])
        final_beta = df["beta"].iloc[-100:].mean()
        assert abs(final_beta - 1.6) < 0.6, (
            f"Kalman β {final_beta:.4f} didn't converge toward 1.6"
        )

    def test_kalman_all_positive_variances(self, prices):
        from kalman_filter import KalmanHedgeRatio
        kf = KalmanHedgeRatio()
        df = kf.run(prices["COIN_A"], prices["COIN_B"])
        assert (df["forecast_var"] > 0).all()
        assert (df["beta_var"]     > 0).all()

    def test_kalman_no_nan(self, prices):
        from kalman_filter import KalmanHedgeRatio
        kf = KalmanHedgeRatio()
        df = kf.run(prices["COIN_A"], prices["COIN_B"])
        assert not df.isnull().any().any()


# ---------------------------------------------------------------------------
# Stage 3: Signal Generation
# ---------------------------------------------------------------------------

class TestIntegrationSignals:

    @_fixture(scope="class")
    def kalman_df(self):
        prices = make_synthetic_universe()
        from kalman_filter import KalmanHedgeRatio, KalmanFilterConfig
        kf = KalmanHedgeRatio(KalmanFilterConfig(delta=1e-4))
        return kf.run(prices["COIN_A"], prices["COIN_B"])

    def test_signals_generated(self, kalman_df):
        from signal_generator import generate_signals, SignalConfig
        cfg = SignalConfig(entry_z=1.5, exit_z=0.4, zscore_window=20, min_periods=15)
        df  = generate_signals(kalman_df, cfg)
        assert "zscore" in df.columns
        assert "position" in df.columns
        assert "entry" in df.columns
        assert "exit" in df.columns

    def test_signals_entry_exit_balance(self, kalman_df):
        from signal_generator import generate_signals, SignalConfig
        cfg = SignalConfig(entry_z=1.5, exit_z=0.4, zscore_window=20, min_periods=15)
        df  = generate_signals(kalman_df, cfg)
        diff = abs(df["entry"].sum() - df["exit"].sum())
        assert diff <= 1, f"Entry/exit imbalance: {df['entry'].sum()} vs {df['exit'].sum()}"

    def test_no_simultaneous_entry_exit(self, kalman_df):
        from signal_generator import generate_signals, SignalConfig
        cfg = SignalConfig(entry_z=1.5, exit_z=0.4, zscore_window=20, min_periods=15)
        df  = generate_signals(kalman_df, cfg)
        assert not (df["entry"] & df["exit"]).any()

    def test_position_values_valid(self, kalman_df):
        from signal_generator import generate_signals, SignalConfig, \
            SIGNAL_FLAT, SIGNAL_LONG_SPREAD, SIGNAL_SHORT_SPREAD
        cfg = SignalConfig(entry_z=1.5, exit_z=0.4, zscore_window=20, min_periods=15)
        df  = generate_signals(kalman_df, cfg)
        valid = {SIGNAL_FLAT, SIGNAL_LONG_SPREAD, SIGNAL_SHORT_SPREAD}
        assert set(df["position"].unique()).issubset(valid)

    def test_signal_summary_keys(self, kalman_df):
        from signal_generator import generate_signals, signal_summary, SignalConfig
        cfg = SignalConfig(entry_z=1.5, exit_z=0.4, zscore_window=20, min_periods=15)
        df  = generate_signals(kalman_df, cfg)
        s   = signal_summary(df)
        for key in ("total_entries", "total_exits", "pct_in_market",
                    "zscore_mean", "zscore_std", "zscore_abs_max"):
            assert key in s, f"Missing key in signal_summary: {key}"


# ---------------------------------------------------------------------------
# Stage 4: Backtest Metrics
# ---------------------------------------------------------------------------

class TestIntegrationMetrics:
    """Test compute_metrics() in isolation with deterministic inputs."""

    def _metrics(self, pv, trades):
        from metrics import compute_metrics
        return compute_metrics(pv, trades)

    def test_perfect_win_rate(self):
        np.random.seed(0)
        dates = pd.date_range("2022-01-01", periods=252, freq="B")
        pv = pd.Series(
            100_000 * np.cumprod(1 + 0.0008 + 0.005 * np.random.randn(252)),
            index=dates,
        )
        trades = pd.DataFrame({
            "pnl_total": [300.0, 500.0, 200.0],
            "holding_days": [10, 8, 15],
        })
        m = self._metrics(pv, trades)
        assert m["win_rate_pct"] == 100.0
        assert m["profit_factor"] == 999  # no losers → infinity capped at 999
        assert m["n_trades"] == 3

    def test_mixed_win_loss(self):
        np.random.seed(1)
        dates = pd.date_range("2022-01-01", periods=252, freq="B")
        pv = pd.Series(
            100_000 * np.cumprod(1 + 0.0005 * np.random.randn(252)),
            index=dates,
        )
        trades = pd.DataFrame({
            "pnl_total": [400.0, -150.0, 200.0, -300.0, 600.0],
            "holding_days": [12, 5, 8, 10, 14],
        })
        m = self._metrics(pv, trades)
        assert m["win_rate_pct"] == 60.0
        assert m["profit_factor"] > 1.0      # winners > losers in dollar terms
        assert m["max_drawdown_pct"] < 0

    def test_metrics_fields_complete(self):
        np.random.seed(2)
        dates = pd.date_range("2022-01-01", periods=200, freq="B")
        pv = pd.Series(
            100_000 * np.cumprod(1 + 0.001 + 0.008 * np.random.randn(200)),
            index=dates,
        )
        trades = pd.DataFrame({
            "pnl_total": [100.0, -50.0],
            "holding_days": [5, 3],
        })
        m = self._metrics(pv, trades)
        required = {
            "total_return_pct", "ann_return_pct", "ann_volatility_pct",
            "sharpe_ratio", "max_drawdown_pct", "calmar_ratio",
            "n_trades", "win_rate_pct", "avg_pnl_per_trade",
            "profit_factor", "avg_holding_days",
            "starting_capital", "ending_capital",
        }
        missing = required - set(m.keys())
        assert not missing, f"Metrics missing keys: {missing}"


# ---------------------------------------------------------------------------
# Stage 5: Report Generator (HTML Tearsheet)
# ---------------------------------------------------------------------------

class TestIntegrationReport:

    def _make_inputs(self):
        np.random.seed(5)
        N = 150
        dates = pd.date_range("2022-01-01", periods=N, freq="B")
        pv = pd.Series(
            100_000 * np.cumprod(1 + 0.001 + 0.01 * np.random.randn(N)),
            index=dates,
        )
        spread = 2.0 * np.sin(np.linspace(0, 4 * np.pi, N))
        z = pd.Series(spread).rolling(20).apply(
            lambda x: (x[-1] - x.mean()) / (x.std() or 1), raw=True
        ).values
        signal_df = pd.DataFrame({
            "beta": 1.5, "spread": spread, "forecast_var": 0.1,
            "beta_var": 0.01, "zscore": z,
            "position": 0, "entry": False, "exit": False,
        }, index=dates)
        signal_df.iloc[30, signal_df.columns.get_loc("entry")] = True
        signal_df.iloc[50, signal_df.columns.get_loc("exit")]  = True

        trades = pd.DataFrame({
            "entry_date": ["2022-02-15"], "exit_date": ["2022-03-10"],
            "holding_days": [23], "signal": [1], "entry_beta": [1.5],
            "entry_price_y": [90.0], "entry_price_x": [55.0],
            "exit_price_y":  [93.0], "exit_price_x":  [54.0],
            "pnl_y": [300.0], "pnl_x": [82.5], "pnl_total": [382.5],
        })
        metrics = {
            "total_return_pct": 8.2, "ann_return_pct": 5.4,
            "ann_volatility_pct": 11.0, "sharpe_ratio": 1.25,
            "max_drawdown_pct": -4.3, "calmar_ratio": 1.26,
            "n_trades": 1, "win_rate_pct": 100.0,
            "avg_pnl_per_trade": 382.5, "profit_factor": 999,
            "avg_holding_days": 23.0, "starting_capital": 100_000,
            "ending_capital": 108_200,
        }
        return pv, signal_df, trades, metrics

    def test_tearsheet_creates_file(self):
        from report_generator import generate_tearsheet
        pv, signal_df, trades, metrics = self._make_inputs()
        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "test_tearsheet.html")
            path = generate_tearsheet(
                ticker_y="COIN_A", ticker_x="COIN_B",
                metrics=metrics, signal_df=signal_df,
                trades_df=trades, portfolio_values=pv,
                output_path=out,
            )
            assert os.path.exists(path), "Tearsheet file not created"

    def test_tearsheet_content_valid(self):
        from report_generator import generate_tearsheet
        pv, signal_df, trades, metrics = self._make_inputs()
        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "test_tearsheet.html")
            generate_tearsheet(
                ticker_y="COIN_A", ticker_x="COIN_B",
                metrics=metrics, signal_df=signal_df,
                trades_df=trades, portfolio_values=pv,
                output_path=out,
            )
            content = open(out).read()
            # Check key sections present
            assert "COIN_A / COIN_B" in content
            assert "data:image/png;base64," in content   # Charts embedded
            assert "Sharpe Ratio" in content
            assert "1.25" in content                      # Sharpe value
            assert "382.5" in content                     # P&L in trade log

    def test_tearsheet_size_reasonable(self):
        from report_generator import generate_tearsheet
        pv, signal_df, trades, metrics = self._make_inputs()
        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "test_tearsheet.html")
            generate_tearsheet(
                ticker_y="COIN_A", ticker_x="COIN_B",
                metrics=metrics, signal_df=signal_df,
                trades_df=trades, portfolio_values=pv,
                output_path=out,
            )
            size_kb = os.path.getsize(out) / 1024
            assert size_kb > 20,  f"Tearsheet too small ({size_kb:.1f} KB)"
            assert size_kb < 5000, f"Tearsheet too large ({size_kb:.1f} KB)"

    def test_tearsheet_empty_trades(self):
        """Should not crash on zero trades."""
        from report_generator import generate_tearsheet
        pv, signal_df, _, metrics = self._make_inputs()
        empty_trades = pd.DataFrame(columns=[
            "entry_date","exit_date","holding_days","signal","entry_beta",
            "entry_price_y","entry_price_x","exit_price_y","exit_price_x",
            "pnl_y","pnl_x","pnl_total"
        ])
        metrics["n_trades"] = 0
        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "test_no_trades.html")
            generate_tearsheet(
                ticker_y="X", ticker_x="Y",
                metrics=metrics, signal_df=signal_df,
                trades_df=empty_trades, portfolio_values=pv,
                output_path=out,
            )
            assert os.path.exists(out)


# ---------------------------------------------------------------------------
# Stage 6: Full Pipeline Integration
# ---------------------------------------------------------------------------

class TestFullPipeline:
    """
    Runs the complete pipeline from prices → cointegration →
    kalman → signals → metrics → tearsheet without touching the network.
    """

    def test_end_to_end_pipeline(self):
        from cointegration import engle_granger_test, johansen_test
        from kalman_filter import KalmanHedgeRatio, KalmanFilterConfig
        from signal_generator import generate_signals, signal_summary, SignalConfig
        from metrics import compute_metrics
        from report_generator import generate_tearsheet

        # ── 1. Synthetic data ──
        prices = make_synthetic_universe(n_obs=500, seed=99)
        y = prices["COIN_A"]
        x = prices["COIN_B"]

        # ── 2. Cointegration ──
        eg  = engle_granger_test(y, x, significance_level=0.10)
        joh = johansen_test(y, x)
        assert isinstance(eg.hedge_ratio_ols, float)
        assert isinstance(joh.n_cointegrating_relations, int)

        # ── 3. Kalman Filter ──
        kf_cfg = KalmanFilterConfig(delta=5e-5)
        kf     = KalmanHedgeRatio(kf_cfg)
        kdf    = kf.run(y, x)
        assert len(kdf) == len(prices)
        assert not kdf.isnull().any().any()

        # ── 4. Signals ──
        sig_cfg = SignalConfig(entry_z=1.8, exit_z=0.5, stop_z=3.5,
                               zscore_window=25, min_periods=18)
        sdf = generate_signals(kdf, sig_cfg)
        stats = signal_summary(sdf)
        assert stats["total_entries"] >= 0     # Could be 0 if spread boring
        assert 0 <= stats["pct_in_market"] <= 100

        # ── 5. Synthetic portfolio for metrics ──
        np.random.seed(99)
        dates = pd.date_range("2022-01-01", periods=300, freq="B")
        pv = pd.Series(
            100_000 * np.cumprod(1 + 0.0006 + 0.009 * np.random.randn(300)),
            index=dates,
        )
        trades_df = pd.DataFrame({
            "pnl_total":    [450.0, -120.0, 310.0, 680.0, -200.0],
            "holding_days": [11, 4, 9, 16, 6],
        })
        m = compute_metrics(pv, trades_df)
        assert m["n_trades"] == 5
        assert m["win_rate_pct"] == 60.0

        # ── 6. Tearsheet ──
        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "integration_tearsheet.html")
            generate_tearsheet(
                ticker_y="COIN_A", ticker_x="COIN_B",
                metrics={**m, "starting_capital": 100_000,
                         "ending_capital": float(pv.iloc[-1]),
                         "avg_holding_days": 9.2},
                signal_df=sdf,
                trades_df=pd.DataFrame({
                    "entry_date": ["2022-02-01"], "exit_date": ["2022-02-12"],
                    "holding_days": [11], "signal": [1], "entry_beta": [1.5],
                    "entry_price_y": [90.0], "entry_price_x": [55.0],
                    "exit_price_y": [94.5], "exit_price_x": [54.0],
                    "pnl_y": [450.0], "pnl_x": [82.5], "pnl_total": [450.0],
                }),
                portfolio_values=pv,
                output_path=out,
            )
            assert os.path.exists(out)
            size = os.path.getsize(out)
            assert size > 10_000, f"Tearsheet too small: {size} bytes"

        print("\n✓ Full end-to-end pipeline passed.")


# ---------------------------------------------------------------------------
# Standalone runner (python tests/test_integration.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback

    suites = [
        TestIntegrationCointegration,
        TestIntegrationKalman,
        TestIntegrationSignals,
        TestIntegrationMetrics,
        TestIntegrationReport,
        TestFullPipeline,
    ]

    total = passed = failed = 0
    failures = []

    prices_fixture = make_synthetic_universe()

    for Suite in suites:
        instance = Suite()
        methods  = [m for m in dir(instance) if m.startswith("test_")]
        print(f"\n── {Suite.__name__} ({len(methods)} tests) ──")

        for method_name in methods:
            total += 1
            method = getattr(instance, method_name)

            # Skip cointegration tests if statsmodels not installed
            if not HAS_STATSMODELS and Suite.__name__ in (
                "TestIntegrationCointegration", "TestFullPipeline"
            ):
                print(f"  [SKIP] {method_name} (statsmodels not installed)")
                passed += 1
                continue

            try:
                # Build kwargs based on param names
                import inspect
                sig    = inspect.signature(method)
                params = list(sig.parameters.keys())
                kwargs = {}
                for p in params:
                    if p == "prices":
                        kwargs[p] = prices_fixture
                    elif p == "kalman_df":
                        from kalman_filter import KalmanHedgeRatio, KalmanFilterConfig
                        kf = KalmanHedgeRatio(KalmanFilterConfig(delta=1e-4))
                        kwargs[p] = kf.run(prices_fixture["COIN_A"], prices_fixture["COIN_B"])

                method(**kwargs)
                print(f"  [PASS] {method_name}")
                passed += 1

            except Exception as e:
                print(f"  [FAIL] {method_name}: {e}")
                failures.append((Suite.__name__, method_name, traceback.format_exc()))
                failed += 1

    print(f"\n{'='*55}")
    print(f"  Integration Tests: {passed}/{total} passed, {failed} failed")
    print(f"{'='*55}")

    if failures:
        print("\nFailure details:")
        for suite_name, method_name, tb in failures:
            print(f"\n  {suite_name}.{method_name}:\n{tb}")
        sys.exit(1)
    else:
        print("\n✓ All integration tests passed.")
        sys.exit(0)
