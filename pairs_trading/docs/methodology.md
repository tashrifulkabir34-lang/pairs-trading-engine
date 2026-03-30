# Methodology — Pairs Trading / Statistical Arbitrage Engine

## 1. Theoretical Foundation

### 1.1 Cointegration
Two non-stationary price series $Y_t$ and $X_t$ are **cointegrated** if there exists a linear combination $Y_t - \beta X_t$ that is stationary (mean-reverting). This implies a long-run equilibrium between the two assets.

The formal requirement is:
$$Y_t \sim I(1), \quad X_t \sim I(1), \quad \text{but} \quad Y_t - \beta X_t \sim I(0)$$

where $I(d)$ denotes integration of order $d$.

---

### 1.2 Engle-Granger Two-Step Test

**Step 1 — OLS Regression:**
$$Y_t = \hat{\beta} X_t + \hat{c} + \hat{\varepsilon}_t$$

**Step 2 — ADF Unit Root Test on residuals:**
$$\Delta \hat{\varepsilon}_t = \alpha \hat{\varepsilon}_{t-1} + \sum_{k=1}^{p} \gamma_k \Delta \hat{\varepsilon}_{t-k} + u_t$$

$H_0$: $\alpha = 0$ (unit root — no cointegration)  
$H_1$: $\alpha < 0$ (stationary residuals — cointegration exists)

We reject $H_0$ when the t-statistic falls below the Engle-Granger critical values at the chosen significance level.

**Limitation:** EG tests for cointegration in one direction only ($Y$ given $X$). The Johansen test is used for confirmation.

---

### 1.3 Johansen Cointegration Test

The Johansen test uses a Vector Error Correction Model (VECM) framework and can detect multiple cointegrating relations. Two statistics are computed:

**Trace Statistic:**
$$\lambda_{\text{trace}}(r) = -T \sum_{i=r+1}^{n} \ln(1 - \hat{\lambda}_i)$$

Tests $H_0$: at most $r$ cointegrating relations.

**Max-Eigenvalue Statistic:**
$$\lambda_{\max}(r, r+1) = -T \ln(1 - \hat{\lambda}_{r+1})$$

Tests $H_0$: exactly $r$ relations vs $H_1$: $r+1$ relations.

We declare cointegration when the trace statistic exceeds its 95% critical value.

---

## 2. Kalman Filter Hedge Ratio

### 2.1 Motivation

Static OLS gives a single hedge ratio $\hat{\beta}$ estimated over the formation window. In practice, the true hedge ratio drifts over time due to changing correlations, fundamental shifts, and regime changes. A **Kalman Filter** estimates $\beta_t$ dynamically.

### 2.2 State-Space Formulation

**State equation** (β evolves as a random walk):
$$\beta_t = \beta_{t-1} + w_t, \quad w_t \sim \mathcal{N}(0, Q)$$

**Observation equation:**
$$Y_t = \beta_t \cdot X_t + v_t, \quad v_t \sim \mathcal{N}(0, R)$$

where:
- $Q = \delta / (1 - \delta)$ — process noise, controlled by hyperparameter $\delta$
- $R$ — observation noise variance (estimated or set as hyperparameter)

### 2.3 Kalman Recursion

**Predict:**
$$\hat{\beta}_{t|t-1} = \hat{\beta}_{t-1|t-1}$$
$$P_{t|t-1} = P_{t-1|t-1} + Q$$

**Update:**
$$\nu_t = Y_t - X_t \hat{\beta}_{t|t-1} \quad \text{(innovation)}$$
$$S_t = X_t P_{t|t-1} X_t + R \quad \text{(innovation variance)}$$
$$K_t = P_{t|t-1} X_t / S_t \quad \text{(Kalman gain)}$$
$$\hat{\beta}_{t|t} = \hat{\beta}_{t|t-1} + K_t \nu_t$$
$$P_{t|t} = (1 - K_t X_t) P_{t|t-1}$$

### 2.4 Hyperparameter Selection

| Parameter | Role | Typical Range |
|---|---|---|
| $\delta$ | Speed of β adaptation | $10^{-6}$ (slow) to $10^{-2}$ (fast) |
| $R$ | Observation noise | $10^{-4}$ to $10^{-1}$ |

A smaller $\delta$ produces smoother hedge ratio estimates that adapt slowly. A larger $\delta$ reacts faster but produces noisier estimates. Default: $\delta = 10^{-4}$.

---

## 3. Spread and Z-Score

### 3.1 Spread Computation

$$s_t = Y_t - \hat{\beta}_t \cdot X_t$$

Unlike static OLS residuals, this spread uses the **time-varying Kalman hedge ratio**.

### 3.2 Rolling Z-Score

$$z_t = \frac{s_t - \mu_t}{\sigma_t}$$

where $\mu_t$ and $\sigma_t$ are the rolling mean and standard deviation over a window of $W$ days (default $W = 30$).

---

## 4. Trading Rules

| Condition | Action |
|---|---|
| $z_t > +z_{\text{entry}}$ | Enter **short spread**: sell $Y$, buy $\beta_t \cdot X$ |
| $z_t < -z_{\text{entry}}$ | Enter **long spread**: buy $Y$, sell $\beta_t \cdot X$ |
| $\|z_t\| < z_{\text{exit}}$ | **Close position** (mean reversion complete) |
| $\|z_t\| > z_{\text{stop}}$ | **Stop-loss exit** (spread diverging) |

Default thresholds: $z_{\text{entry}} = 2.0$, $z_{\text{exit}} = 0.5$, $z_{\text{stop}} = 3.5$.

### 4.1 Position Sizing (Dollar Neutrality)

On entry, the position sizes are set to be **dollar-neutral**:

$$N_Y = \frac{C_{\text{pair}}}{P_Y}, \quad N_X = N_Y \cdot |\hat{\beta}_t|$$

where $C_{\text{pair}}$ is the capital allocated per pair and $P_Y$ is the current price of $Y$.

This ensures the trade is approximately market-neutral at entry.

---

## 5. Performance Metrics

| Metric | Formula |
|---|---|
| Total Return | $(V_T - V_0) / V_0$ |
| Annualised Return | $(1 + R_{\text{total}})^{252/T} - 1$ |
| Sharpe Ratio | $\bar{r} / \sigma_r \cdot \sqrt{252}$ |
| Max Drawdown | $\min_t [(V_t - \max_{s \le t} V_s) / \max_{s \le t} V_s]$ |
| Calmar Ratio | Ann. Return / \|Max Drawdown\| |
| Win Rate | Trades with $P\&L > 0$ / Total Trades |
| Profit Factor | $\sum \text{winning P\&L} / \|\sum \text{losing P\&L}\|$ |

---

## 6. Risk Considerations

1. **Spread divergence risk**: Cointegrated pairs can temporarily diverge further than expected; the stop-loss at $z = 3.5$ limits this risk.
2. **Regime change**: Cointegration is not permanent; the formation/trading window split ensures the relationship is tested on recent data.
3. **Liquidity risk**: Position sizing assumes sufficient liquidity in both legs.
4. **Transaction costs**: Commissions are applied per side; high-frequency signals may be eroded by costs.
5. **Leverage**: Dollar-neutral pairs trades still carry basis risk; the strategy uses no explicit leverage.

---

## 7. References

1. Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. *Econometrica*, 55(2), 251–276.
2. Johansen, S. (1988). Statistical analysis of cointegration vectors. *Journal of Economic Dynamics and Control*, 12(2–3), 231–254.
3. Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
4. Pole, A. (2007). *Statistical Arbitrage: Algorithmic Trading Insights and Techniques*. Wiley Finance.
5. Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
6. Hudson & Thames. (2019). *mlfinlab*. https://github.com/hudson-and-thames/mlfinlab
