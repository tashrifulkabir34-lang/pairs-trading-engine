"""
kalman_filter.py
----------------
Dynamic hedge ratio estimation using a Kalman Filter state-space model.

Model
-----
State equation:   β_t = β_{t-1} + w_t          w_t ~ N(0, Q)
Observation eq:   Y_t = β_t * X_t + v_t         v_t ~ N(0, R)

The Kalman Filter tracks how the hedge ratio β_t changes over time,
producing a smoother and more adaptive estimate than rolling OLS.

References
----------
- Kalman, R. E. (1960). A new approach to linear filtering.
- Pole, A. (2007). Statistical Arbitrage. Wiley Finance.
- Chan, E. (2013). Algorithmic Trading. Wiley.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class KalmanFilterConfig:
    """Hyperparameters for the Kalman Filter hedge ratio tracker."""
    delta: float = 1e-4     # State noise: controls how fast β can change
                             # Smaller = smoother (slower adaptation)
                             # Larger  = more reactive (noisier)
    obs_noise_var: float = 1e-3   # Initial observation noise variance R
    initial_beta: float = 1.0     # Prior mean for β
    initial_var: float = 1.0      # Prior variance for β (C_0)


class KalmanHedgeRatio:
    """
    Online Kalman Filter for estimating a time-varying hedge ratio β_t.

    Usage
    -----
    kf = KalmanHedgeRatio(config)
    for y_t, x_t in zip(y_series, x_series):
        beta, spread, forecast_var = kf.update(y_t, x_t)
    """

    def __init__(self, config: KalmanFilterConfig = None):
        self.cfg = config or KalmanFilterConfig()

        # State: β_t (scalar)
        self.beta = self.cfg.initial_beta      # Filtered mean  μ_{t|t}
        self.var  = self.cfg.initial_var       # Filtered var   C_{t|t}

        # Process noise covariance Q = delta / (1 - delta)
        self.Q = self.cfg.delta / (1.0 - self.cfg.delta)
        self.R = self.cfg.obs_noise_var

        # History for vectorised results
        self._betas: list[float] = []
        self._vars:  list[float] = []
        self._spreads: list[float] = []
        self._forecast_vars: list[float] = []

    def update(self, y_t: float, x_t: float) -> tuple[float, float, float]:
        """
        Process one new observation and return updated estimates.

        Parameters
        ----------
        y_t : float   Dependent price (log or raw)
        x_t : float   Independent price

        Returns
        -------
        beta_t   : float   Updated hedge ratio estimate
        spread_t : float   Current spread  y_t − β_t * x_t
        forecast_var : float   Forecast error variance (for z-score normalisation)
        """
        # --- Predict ---
        beta_pred = self.beta                        # E[β_t | t-1]
        var_pred  = self.var + self.Q                # Var[β_t | t-1] = C_{t-1} + Q

        # Observation model: H_t = x_t (scalar)
        H = x_t

        # Forecast error (innovation)
        y_hat = H * beta_pred
        innovation = y_t - y_hat

        # Forecast error variance: S = H * C_pred * H' + R
        S = H * var_pred * H + self.R

        # --- Update (Kalman gain) ---
        K = var_pred * H / S       # Kalman gain

        self.beta = beta_pred + K * innovation
        self.var  = (1.0 - K * H) * var_pred

        spread_t = y_t - self.beta * x_t

        self._betas.append(self.beta)
        self._vars.append(self.var)
        self._spreads.append(spread_t)
        self._forecast_vars.append(S)

        return self.beta, spread_t, S

    def run(self, y: pd.Series, x: pd.Series) -> pd.DataFrame:
        """
        Run the Kalman Filter over full price series.

        Parameters
        ----------
        y, x : pd.Series  Aligned price series (same index).

        Returns
        -------
        pd.DataFrame with columns:
            beta        – dynamic hedge ratio
            spread      – y − β * x
            forecast_var– forecast error variance
            beta_var    – posterior variance of β
        """
        # Reset history
        self.__init__(self.cfg)

        common = y.index.intersection(x.index)
        y_aligned = y.loc[common]
        x_aligned = x.loc[common]

        for y_t, x_t in zip(y_aligned.values, x_aligned.values):
            self.update(float(y_t), float(x_t))

        df = pd.DataFrame(
            {
                "beta":         self._betas,
                "spread":       self._spreads,
                "forecast_var": self._forecast_vars,
                "beta_var":     self._vars,
            },
            index=common,
        )
        logger.info(
            f"Kalman Filter run: {len(df)} observations. "
            f"β range [{df.beta.min():.4f}, {df.beta.max():.4f}]"
        )
        return df


# ---------------------------------------------------------------------------
# Convenience: batch run for a list of pairs
# ---------------------------------------------------------------------------

def run_kalman_for_pairs(
    prices: pd.DataFrame,
    pairs: list[tuple[str, str]],
    config: KalmanFilterConfig = None,
) -> dict[tuple[str, str], pd.DataFrame]:
    """
    Run the Kalman Filter for multiple pairs.

    Parameters
    ----------
    prices : pd.DataFrame
    pairs : list of (ticker_y, ticker_x) tuples
    config : KalmanFilterConfig

    Returns
    -------
    dict mapping (y, x) → DataFrame of Kalman outputs
    """
    results = {}
    for y_ticker, x_ticker in pairs:
        logger.info(f"Kalman Filter: {y_ticker} ~ {x_ticker}")
        kf = KalmanHedgeRatio(config)
        results[(y_ticker, x_ticker)] = kf.run(
            prices[y_ticker], prices[x_ticker]
        )
    return results
