"""
signal_generator.py
-------------------
Generates mean-reversion trading signals from the Kalman-filtered spread.

Signal Logic
------------
1. Compute rolling z-score of the spread:
       z_t = (spread_t - μ_t) / σ_t
   where μ_t and σ_t are computed over a rolling window.

2. Entry signals:
       z_t > +ENTRY_Z  →  SHORT spread  (sell Y, buy X)
       z_t < -ENTRY_Z  →  LONG spread   (buy Y, sell X)

3. Exit signals:
       |z_t| < EXIT_Z  →  close position (mean reversion complete)

4. Stop-loss:
       |z_t| > STOP_Z  →  emergency exit
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SignalConfig:
    """Parameters controlling signal generation."""
    entry_z:      float = 2.0   # Open trade when |z| crosses this
    exit_z:       float = 0.5   # Close trade when |z| falls below this
    stop_z:       float = 3.5   # Emergency stop when |z| exceeds this
    zscore_window: int  = 30    # Rolling window for z-score normalisation
    min_periods:  int   = 20    # Minimum observations before z-score fires


# Signal encoding  (used as integer column in DataFrames)
SIGNAL_FLAT        =  0
SIGNAL_LONG_SPREAD =  1   # long Y, short X
SIGNAL_SHORT_SPREAD= -1   # short Y, long X


def compute_zscore(
    spread: pd.Series,
    window: int = 30,
    min_periods: int = 20,
) -> pd.Series:
    """
    Rolling z-score of the spread.

    z_t = (spread_t − rolling_mean_t) / rolling_std_t

    Parameters
    ----------
    spread : pd.Series
    window : int
    min_periods : int

    Returns
    -------
    pd.Series  (z-score, NaN before sufficient history)
    """
    roll_mean = spread.rolling(window=window, min_periods=min_periods).mean()
    roll_std  = spread.rolling(window=window, min_periods=min_periods).std()
    z = (spread - roll_mean) / roll_std.replace(0, np.nan)
    return z


def generate_signals(
    kalman_df: pd.DataFrame,
    config: SignalConfig = None,
) -> pd.DataFrame:
    """
    Generate entry/exit signals from Kalman Filter output.

    Parameters
    ----------
    kalman_df : pd.DataFrame
        Output of KalmanHedgeRatio.run() — must contain 'spread' column.
    config : SignalConfig

    Returns
    -------
    pd.DataFrame with original columns plus:
        zscore      – rolling z-score of spread
        raw_signal  – raw ±1/0 signal from z-score thresholds
        signal      – final signal (honours existing position state)
        position    – current position  (+1, 0, −1)
        entry       – boolean, True at trade entry bar
        exit        – boolean, True at trade exit bar
    """
    cfg = config or SignalConfig()
    df = kalman_df.copy()

    df["zscore"] = compute_zscore(
        df["spread"], window=cfg.zscore_window, min_periods=cfg.min_periods
    )

    # -----------------------------------------------------------------------
    # State machine: track current position to avoid flip-flopping
    # -----------------------------------------------------------------------
    n = len(df)
    position    = np.zeros(n, dtype=int)
    signal      = np.zeros(n, dtype=int)
    entry_flag  = np.zeros(n, dtype=bool)
    exit_flag   = np.zeros(n, dtype=bool)

    current_pos = SIGNAL_FLAT

    for i, z in enumerate(df["zscore"].values):
        if np.isnan(z):
            position[i] = SIGNAL_FLAT
            continue

        prev_pos = current_pos

        if current_pos == SIGNAL_FLAT:
            # Look for entries
            if z > cfg.entry_z:
                current_pos = SIGNAL_SHORT_SPREAD
                entry_flag[i] = True
            elif z < -cfg.entry_z:
                current_pos = SIGNAL_LONG_SPREAD
                entry_flag[i] = True

        elif current_pos == SIGNAL_LONG_SPREAD:
            # Long spread exits when z reverts above exit_z or stop triggered
            if abs(z) < cfg.exit_z:
                current_pos = SIGNAL_FLAT
                exit_flag[i] = True
            elif z > cfg.stop_z:
                current_pos = SIGNAL_FLAT
                exit_flag[i] = True
                logger.debug(f"Stop-loss triggered (LONG) at i={i}, z={z:.2f}")

        elif current_pos == SIGNAL_SHORT_SPREAD:
            # Short spread exits when z reverts below -exit_z or stop triggered
            if abs(z) < cfg.exit_z:
                current_pos = SIGNAL_FLAT
                exit_flag[i] = True
            elif z < -cfg.stop_z:
                current_pos = SIGNAL_FLAT
                exit_flag[i] = True
                logger.debug(f"Stop-loss triggered (SHORT) at i={i}, z={z:.2f}")

        position[i] = current_pos
        signal[i]   = current_pos

    df["position"]   = position
    df["signal"]     = signal
    df["entry"]      = entry_flag
    df["exit"]       = exit_flag

    n_long  = int((df["position"] == SIGNAL_LONG_SPREAD).sum())
    n_short = int((df["position"] == SIGNAL_SHORT_SPREAD).sum())
    n_entry = int(entry_flag.sum())
    n_exit  = int(exit_flag.sum())

    logger.info(
        f"Signals: {n_entry} entries, {n_exit} exits | "
        f"Long days={n_long}, Short days={n_short}"
    )
    return df


def signal_summary(signal_df: pd.DataFrame) -> dict:
    """High-level summary statistics from the signal DataFrame."""
    entries = signal_df[signal_df["entry"]]
    exits   = signal_df[signal_df["exit"]]
    return {
        "total_entries":   len(entries),
        "total_exits":     len(exits),
        "long_entries":    int((signal_df["entry"] & (signal_df["signal"] == SIGNAL_LONG_SPREAD)).sum()),
        "short_entries":   int((signal_df["entry"] & (signal_df["signal"] == SIGNAL_SHORT_SPREAD)).sum()),
        "pct_in_market":   round(
            (signal_df["position"] != SIGNAL_FLAT).mean() * 100, 2
        ),
        "zscore_mean":     round(signal_df["zscore"].mean(), 4),
        "zscore_std":      round(signal_df["zscore"].std(), 4),
        "zscore_abs_max":  round(signal_df["zscore"].abs().max(), 4),
    }
