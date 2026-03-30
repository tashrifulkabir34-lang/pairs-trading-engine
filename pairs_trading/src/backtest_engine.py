"""
backtest_engine.py
------------------
Backtrader-based backtesting engine for the pairs trading strategy.

Architecture
------------
- PairsData        : Custom Backtrader data feed that carries pre-computed
                     Kalman spread, z-score, and signal alongside OHLCV.
- PairsStrategy    : Backtrader Strategy that reads signals and executes
                     dollar-neutral long/short trades.
- run_backtest()   : Orchestrator that wires everything together and returns
                     a performance metrics dictionary + trade log.

Dollar Neutrality
-----------------
On each entry bar:
    Long Y, Short X  (LONG_SPREAD signal)
        buy  qty_y  = capital_per_pair / price_y
        sell qty_x  = qty_y * beta_t
    Short Y, Long X  (SHORT_SPREAD signal)
        sell qty_y  = capital_per_pair / price_y
        buy  qty_x  = qty_y * beta_t
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import backtrader as bt
import backtrader.feeds as btfeeds
import backtrader.analyzers as btanalyzers

from signal_generator import SIGNAL_LONG_SPREAD, SIGNAL_SHORT_SPREAD, SIGNAL_FLAT
from metrics import compute_metrics  # re-exported for convenience

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Backtrader custom data feed
# ---------------------------------------------------------------------------

class PandasSignalData(bt.feeds.PandasData):
    """
    Extends the default PandasData feed to include pre-computed
    Kalman/signal columns as extra lines.
    """
    lines = ("beta", "spread", "zscore", "signal_col",)
    params = (
        ("beta",       -1),
        ("spread",     -1),
        ("zscore",     -1),
        ("signal_col", -1),
    )


def _build_feed_df(
    prices_y: pd.Series,
    prices_x: pd.Series,
    signal_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Merge price and signal data into DataFrames suitable for PandasSignalData.
    """
    def _ohlcv(series: pd.Series) -> pd.DataFrame:
        """Create a fake OHLCV from a close-only series."""
        return pd.DataFrame({
            "open":   series,
            "high":   series,
            "low":    series,
            "close":  series,
            "volume": 1_000_000,
            "openinterest": 0,
        })

    # Align on signal_df index (already inner-joined by Kalman run)
    idx = signal_df.index
    sy = prices_y.reindex(idx).ffill()
    sx = prices_x.reindex(idx).ffill()

    df_y = _ohlcv(sy)
    df_y["beta"]       = signal_df["beta"]
    df_y["spread"]     = signal_df["spread"]
    df_y["zscore"]     = signal_df["zscore"]
    df_y["signal_col"] = signal_df["signal"]

    df_x = _ohlcv(sx)
    df_x["beta"]       = signal_df["beta"]
    df_x["spread"]     = signal_df["spread"]
    df_x["zscore"]     = signal_df["zscore"]
    df_x["signal_col"] = signal_df["signal"]

    return df_y, df_x


# ---------------------------------------------------------------------------
# Backtrader Strategy
# ---------------------------------------------------------------------------

class PairsStrategy(bt.Strategy):
    """
    Dollar-neutral pairs trading strategy driven by pre-computed signals.

    Parameters
    ----------
    capital_per_pair : float   Capital allocated to this pair.
    commission       : float   Round-trip commission fraction.
    verbose          : bool    If True, log every trade action.
    """

    params = dict(
        capital_per_pair=50_000.0,
        commission=0.001,
        verbose=True,
    )

    def __init__(self):
        self.data_y = self.datas[0]   # Dependent leg
        self.data_x = self.datas[1]   # Independent leg

        self.order_y = None
        self.order_x = None
        self.position_state = SIGNAL_FLAT

        self.trades: list[dict] = []
        self._entry_date  = None
        self._entry_price_y = None
        self._entry_price_x = None
        self._entry_beta    = None
        self._entry_signal  = None

    # ------------------------------------------------------------------
    def log(self, msg: str):
        if self.params.verbose:
            logger.info(f"[{self.data_y.datetime.date(0)}] {msg}")

    # ------------------------------------------------------------------
    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            side = "BUY" if order.isbuy() else "SELL"
            self.log(
                f"  ORDER {side} {order.data._name}: "
                f"qty={order.executed.size:.2f} @${order.executed.price:.2f}"
            )
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log(f"  ORDER FAILED: {order.data._name} status={order.status}")

    # ------------------------------------------------------------------
    def next(self):
        signal = int(self.data_y.signal_col[0])
        beta   = float(self.data_y.beta[0])
        zscore = float(self.data_y.zscore[0])

        price_y = float(self.data_y.close[0])
        price_x = float(self.data_x.close[0])

        if np.isnan(beta) or np.isnan(zscore):
            return

        # ---- Entry -------------------------------------------------------
        if self.position_state == SIGNAL_FLAT and signal != SIGNAL_FLAT:
            qty_y = self.params.capital_per_pair / price_y
            qty_x = qty_y * abs(beta)

            if signal == SIGNAL_LONG_SPREAD:
                self.order_y = self.buy(data=self.data_y, size=qty_y)
                self.order_x = self.sell(data=self.data_x, size=qty_x)
                self.log(f"ENTRY LONG spread | z={zscore:.2f} β={beta:.4f}")
            else:  # SHORT_SPREAD
                self.order_y = self.sell(data=self.data_y, size=qty_y)
                self.order_x = self.buy(data=self.data_x, size=qty_x)
                self.log(f"ENTRY SHORT spread | z={zscore:.2f} β={beta:.4f}")

            self.position_state = signal
            self._entry_date    = self.data_y.datetime.date(0)
            self._entry_price_y = price_y
            self._entry_price_x = price_x
            self._entry_beta    = beta
            self._entry_signal  = signal

        # ---- Exit --------------------------------------------------------
        elif self.position_state != SIGNAL_FLAT and signal == SIGNAL_FLAT:
            pos_y = self.getposition(self.data_y).size
            pos_x = self.getposition(self.data_x).size

            if pos_y != 0:
                self.order_y = self.close(data=self.data_y)
            if pos_x != 0:
                self.order_x = self.close(data=self.data_x)

            exit_date = self.data_y.datetime.date(0)
            holding   = (
                pd.Timestamp(exit_date) - pd.Timestamp(self._entry_date)
            ).days

            pnl_y = (price_y - self._entry_price_y) * (
                1 if self._entry_signal == SIGNAL_LONG_SPREAD else -1
            )
            pnl_x = (price_x - self._entry_price_x) * (
                -1 if self._entry_signal == SIGNAL_LONG_SPREAD else 1
            ) * abs(self._entry_beta)

            trade = {
                "entry_date":   str(self._entry_date),
                "exit_date":    str(exit_date),
                "holding_days": holding,
                "signal":       self._entry_signal,
                "entry_beta":   round(self._entry_beta, 4),
                "entry_price_y": self._entry_price_y,
                "entry_price_x": self._entry_price_x,
                "exit_price_y":  price_y,
                "exit_price_x":  price_x,
                "pnl_y":         round(pnl_y, 2),
                "pnl_x":         round(pnl_x, 2),
                "pnl_total":     round(pnl_y + pnl_x, 2),
            }
            self.trades.append(trade)
            self.log(
                f"EXIT | holding={holding}d pnl=${trade['pnl_total']:.2f} z={zscore:.2f}"
            )
            self.position_state = SIGNAL_FLAT


# ---------------------------------------------------------------------------
# Main backtest runner
# ---------------------------------------------------------------------------

def run_backtest(
    prices: pd.DataFrame,
    ticker_y: str,
    ticker_x: str,
    signal_df: pd.DataFrame,
    starting_cash: float = 100_000.0,
    capital_per_pair: float = 50_000.0,
    commission: float = 0.001,
    verbose: bool = True,
) -> tuple[dict, pd.DataFrame, pd.Series]:
    """
    Run a Backtrader backtest for a single pair.

    Parameters
    ----------
    prices : pd.DataFrame
    ticker_y, ticker_x : str
    signal_df : pd.DataFrame   Output of generate_signals()
    starting_cash : float
    capital_per_pair : float
    commission : float
    verbose : bool

    Returns
    -------
    metrics : dict
    trades_df : pd.DataFrame
    portfolio_values : pd.Series
    """
    df_y, df_x = _build_feed_df(prices[ticker_y], prices[ticker_x], signal_df)

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(starting_cash)
    cerebro.broker.setcommission(commission=commission)

    # Add data feeds
    feed_y = PandasSignalData(
        dataname=df_y,
        beta="beta", spread="spread", zscore="zscore", signal_col="signal_col",
        name=ticker_y,
    )
    feed_x = PandasSignalData(
        dataname=df_x,
        beta="beta", spread="spread", zscore="zscore", signal_col="signal_col",
        name=ticker_x,
    )
    cerebro.adddata(feed_y, name=ticker_y)
    cerebro.adddata(feed_x, name=ticker_x)

    # Strategy
    cerebro.addstrategy(
        PairsStrategy,
        capital_per_pair=capital_per_pair,
        commission=commission,
        verbose=verbose,
    )

    # Analyzers
    cerebro.addanalyzer(btanalyzers.TimeReturn, timeframe=bt.TimeFrame.Days, _name="daily_returns")
    cerebro.addanalyzer(btanalyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(btanalyzers.SharpeRatio, riskfreerate=0.02, _name="sharpe")

    logger.info(f"Running backtest: {ticker_y}/{ticker_x} "
                f"[{signal_df.index[0].date()} → {signal_df.index[-1].date()}]")

    strats = cerebro.run()
    strat = strats[0]

    # Reconstruct daily portfolio values from daily returns
    daily_rets_dict = strat.analyzers.daily_returns.get_analysis()
    if daily_rets_dict:
        rets_series = pd.Series(daily_rets_dict)
        portfolio_values = starting_cash * (1 + rets_series).cumprod()
        portfolio_values.index = pd.to_datetime(portfolio_values.index)
    else:
        portfolio_values = pd.Series(
            [starting_cash, cerebro.broker.getvalue()],
            index=[signal_df.index[0], signal_df.index[-1]],
        )

    trades_df = pd.DataFrame(strat.trades)
    metrics   = compute_metrics(portfolio_values, trades_df)

    logger.info(f"Backtest complete. Sharpe={metrics['sharpe_ratio']:.2f} "
                f"Return={metrics['total_return_pct']:.1f}%")

    return metrics, trades_df, portfolio_values
