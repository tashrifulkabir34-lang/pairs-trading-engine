"""
metrics.py
----------
Standalone performance metrics — no backtrader dependency.
compute_metrics() is also re-exported from backtest_engine.py.
"""

import numpy as np
import pandas as pd


def compute_metrics(portfolio_values: pd.Series, trades_df: pd.DataFrame) -> dict:
    """
    Compute standard performance metrics from daily portfolio values.

    Parameters
    ----------
    portfolio_values : pd.Series  (DatetimeIndex, $ values)
    trades_df : pd.DataFrame  (must have columns: pnl_total, holding_days)

    Returns
    -------
    dict of metric_name → value
    """
    rets         = portfolio_values.pct_change().dropna()
    total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
    ann_return   = (1 + total_return) ** (252 / max(len(rets), 1)) - 1
    ann_vol      = rets.std() * np.sqrt(252)
    sharpe       = ann_return / ann_vol if ann_vol > 0 else 0.0

    rolling_max  = portfolio_values.cummax()
    drawdown     = (portfolio_values - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    calmar       = ann_return / abs(max_drawdown) if max_drawdown != 0 else 0.0

    n_trades = len(trades_df)
    if n_trades > 0:
        winners       = trades_df[trades_df["pnl_total"] > 0]
        losers        = trades_df[trades_df["pnl_total"] < 0]
        win_rate      = len(winners) / n_trades
        avg_pnl       = trades_df["pnl_total"].mean()
        avg_hold      = trades_df["holding_days"].mean()
        profit_factor = (
            winners["pnl_total"].sum() / abs(losers["pnl_total"].sum())
            if len(losers) > 0 else 999.0
        )
    else:
        win_rate = avg_pnl = avg_hold = profit_factor = 0.0

    return {
        "total_return_pct":   round(total_return * 100, 2),
        "ann_return_pct":     round(ann_return * 100, 2),
        "ann_volatility_pct": round(ann_vol * 100, 2),
        "sharpe_ratio":       round(sharpe, 3),
        "max_drawdown_pct":   round(max_drawdown * 100, 2),
        "calmar_ratio":       round(calmar, 3),
        "n_trades":           n_trades,
        "win_rate_pct":       round(win_rate * 100, 2),
        "avg_pnl_per_trade":  round(avg_pnl, 2),
        "avg_holding_days":   round(avg_hold, 1) if n_trades else 0.0,
        "profit_factor":      round(profit_factor, 3),
        "starting_capital":   round(portfolio_values.iloc[0], 2),
        "ending_capital":     round(portfolio_values.iloc[-1], 2),
    }
