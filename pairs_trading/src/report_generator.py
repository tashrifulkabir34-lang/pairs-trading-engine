"""
report_generator.py
-------------------
Generates a self-contained HTML performance tearsheet with:
  - Portfolio equity curve
  - Drawdown chart
  - Spread & z-score chart
  - Performance metrics table
  - Trade log table

Uses matplotlib for charts (embedded as base64 PNG), Jinja2 for templating.
"""

import base64
import io
import logging
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

CHART_STYLE = {
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#c9d1d9",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "lines.linewidth":   1.5,
}


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def _plot_equity_drawdown(portfolio_values: pd.Series, pair_label: str) -> str:
    """Equity curve + drawdown sub-chart."""
    with plt.rc_context(CHART_STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6),
                                        gridspec_kw={"height_ratios": [3, 1]})
        fig.suptitle(f"Equity Curve — {pair_label}", color="#58a6ff", fontsize=14)

        # Equity
        ax1.plot(portfolio_values.index, portfolio_values.values,
                 color="#58a6ff", linewidth=1.8, label="Portfolio Value")
        ax1.fill_between(portfolio_values.index, portfolio_values.values,
                         portfolio_values.min(), alpha=0.15, color="#58a6ff")
        ax1.set_ylabel("Portfolio Value ($)")
        ax1.legend(loc="upper left", fontsize=9)
        ax1.grid(True)

        # Drawdown
        roll_max  = portfolio_values.cummax()
        drawdown  = (portfolio_values - roll_max) / roll_max * 100
        ax2.fill_between(drawdown.index, drawdown.values, 0,
                         color="#f85149", alpha=0.7)
        ax2.set_ylabel("Drawdown (%)")
        ax2.set_xlabel("Date")
        ax2.grid(True)

        fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_spread_zscore(signal_df: pd.DataFrame, pair_label: str) -> str:
    """Spread and z-score with entry/exit markers."""
    with plt.rc_context(CHART_STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        fig.suptitle(f"Spread & Z-Score — {pair_label}", color="#58a6ff", fontsize=14)

        # Spread
        ax1.plot(signal_df.index, signal_df["spread"], color="#d2a8ff", linewidth=1.2)
        ax1.set_ylabel("Spread")
        ax1.grid(True)

        # Z-score with bands
        ax2.plot(signal_df.index, signal_df["zscore"], color="#79c0ff", linewidth=1.2)
        for level, color, ls in [(2.0, "#3fb950", "--"), (-2.0, "#f85149", "--"),
                                   (0.5, "#8b949e", ":"), (-0.5, "#8b949e", ":")]:
            ax2.axhline(level, color=color, linestyle=ls, linewidth=0.9, alpha=0.8)
        ax2.axhline(0, color="#c9d1d9", linewidth=0.6)

        # Entry/exit markers
        entries = signal_df[signal_df["entry"]]
        exits   = signal_df[signal_df["exit"]]
        ax2.scatter(entries.index, entries["zscore"], marker="^",
                    color="#3fb950", s=60, zorder=5, label="Entry")
        ax2.scatter(exits.index, exits["zscore"], marker="v",
                    color="#f85149", s=60, zorder=5, label="Exit")
        ax2.set_ylabel("Z-Score")
        ax2.set_xlabel("Date")
        ax2.legend(loc="upper right", fontsize=9)
        ax2.grid(True)

        fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_hedge_ratio(signal_df: pd.DataFrame, pair_label: str) -> str:
    """Dynamic Kalman hedge ratio over time."""
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(12, 3))
        fig.suptitle(f"Kalman Hedge Ratio β — {pair_label}", color="#58a6ff", fontsize=13)

        ax.plot(signal_df.index, signal_df["beta"], color="#ffa657", linewidth=1.5)
        ax.fill_between(
            signal_df.index,
            signal_df["beta"] - np.sqrt(signal_df.get("beta_var", signal_df["beta"] * 0)),
            signal_df["beta"] + np.sqrt(signal_df.get("beta_var", signal_df["beta"] * 0)),
            alpha=0.2, color="#ffa657",
        )
        ax.set_ylabel("β (hedge ratio)")
        ax.set_xlabel("Date")
        ax.grid(True)
        fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_trade_pnl(trades_df: pd.DataFrame, pair_label: str) -> str:
    """Bar chart of individual trade P&L."""
    if trades_df.empty:
        return ""
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(12, 3))
        fig.suptitle(f"Trade P&L — {pair_label}", color="#58a6ff", fontsize=13)

        colors = ["#3fb950" if p >= 0 else "#f85149" for p in trades_df["pnl_total"]]
        ax.bar(range(len(trades_df)), trades_df["pnl_total"], color=colors, width=0.7)
        ax.axhline(0, color="#c9d1d9", linewidth=0.8)
        ax.set_xlabel("Trade #")
        ax.set_ylabel("P&L ($)")
        ax.grid(True, axis="y")
        fig.tight_layout()
    return _fig_to_b64(fig)


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pairs Trading Tearsheet — {pair_label}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', system-ui, sans-serif; padding: 32px; }}
  h1 {{ color: #58a6ff; font-size: 1.8rem; margin-bottom: 4px; }}
  .subtitle {{ color: #8b949e; margin-bottom: 32px; font-size: 0.95rem; }}
  .section {{ margin-bottom: 32px; }}
  .section-title {{ color: #79c0ff; font-size: 1.1rem; font-weight: 600;
                    border-bottom: 1px solid #21262d; padding-bottom: 8px; margin-bottom: 16px; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }}
  .metric-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px;
                  padding: 14px; }}
  .metric-label {{ color: #8b949e; font-size: 0.78rem; text-transform: uppercase;
                   letter-spacing: 0.05em; margin-bottom: 6px; }}
  .metric-value {{ font-size: 1.4rem; font-weight: 700; }}
  .positive {{ color: #3fb950; }}
  .negative {{ color: #f85149; }}
  .neutral  {{ color: #e3b341; }}
  .chart-img {{ width: 100%; border-radius: 8px; border: 1px solid #21262d; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th {{ background: #161b22; color: #79c0ff; padding: 10px 12px; text-align: left;
        border-bottom: 1px solid #30363d; font-weight: 600; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #21262d; }}
  tr:hover td {{ background: #1c2128; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;
           font-weight: 600; }}
  .tag-long  {{ background: #0f3a1a; color: #3fb950; border: 1px solid #3fb950; }}
  .tag-short {{ background: #3a0f0f; color: #f85149; border: 1px solid #f85149; }}
  .footer {{ color: #484f58; font-size: 0.8rem; text-align: center; margin-top: 48px; }}
</style>
</head>
<body>

<h1>Pairs Trading Tearsheet</h1>
<p class="subtitle">{pair_label} &nbsp;·&nbsp; {date_range} &nbsp;·&nbsp; Generated {generated}</p>

<div class="section">
  <div class="section-title">Performance Metrics</div>
  <div class="metrics-grid">
    <div class="metric-card">
      <div class="metric-label">Total Return</div>
      <div class="metric-value {ret_class}">{total_return_pct}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Ann. Return</div>
      <div class="metric-value {ann_ret_class}">{ann_return_pct}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Sharpe Ratio</div>
      <div class="metric-value {sharpe_class}">{sharpe_ratio}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Max Drawdown</div>
      <div class="metric-value negative">{max_drawdown_pct}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Calmar Ratio</div>
      <div class="metric-value neutral">{calmar_ratio}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Ann. Volatility</div>
      <div class="metric-value neutral">{ann_volatility_pct}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Total Trades</div>
      <div class="metric-value neutral">{n_trades}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Win Rate</div>
      <div class="metric-value {win_class}">{win_rate_pct}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Avg P&L / Trade</div>
      <div class="metric-value {avgpnl_class}">${avg_pnl_per_trade}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Profit Factor</div>
      <div class="metric-value {pf_class}">{profit_factor}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Avg Holding</div>
      <div class="metric-value neutral">{avg_holding_days}d</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Ending Capital</div>
      <div class="metric-value neutral">${ending_capital:,.0f}</div>
    </div>
  </div>
</div>

<div class="section">
  <div class="section-title">Equity Curve & Drawdown</div>
  <img class="chart-img" src="data:image/png;base64,{equity_chart}" alt="Equity Curve">
</div>

<div class="section">
  <div class="section-title">Spread & Z-Score</div>
  <img class="chart-img" src="data:image/png;base64,{zscore_chart}" alt="Z-Score">
</div>

<div class="section">
  <div class="section-title">Kalman Hedge Ratio β</div>
  <img class="chart-img" src="data:image/png;base64,{beta_chart}" alt="Hedge Ratio">
</div>

{trade_pnl_section}

<div class="section">
  <div class="section-title">Trade Log</div>
  {trade_table}
</div>

<div class="footer">
  Pairs Trading / Statistical Arbitrage Engine &nbsp;·&nbsp;
  Cointegration (Engle-Granger + Johansen) + Kalman Filter Hedge Ratio &nbsp;·&nbsp;
  For research purposes only. Not financial advice.
</div>
</body>
</html>"""


def _color_class(value: float, positive_good: bool = True) -> str:
    if value > 0:
        return "positive" if positive_good else "negative"
    elif value < 0:
        return "negative" if positive_good else "positive"
    return "neutral"


def _build_trade_table(trades_df: pd.DataFrame) -> str:
    if trades_df.empty:
        return "<p style='color:#8b949e'>No trades recorded.</p>"
    rows = ""
    for _, row in trades_df.iterrows():
        sig_tag = (
            '<span class="tag tag-long">LONG</span>'
            if row["signal"] == 1 else
            '<span class="tag tag-short">SHORT</span>'
        )
        pnl_color = "#3fb950" if row["pnl_total"] >= 0 else "#f85149"
        rows += f"""
        <tr>
          <td>{row['entry_date']}</td>
          <td>{row['exit_date']}</td>
          <td>{row['holding_days']}d</td>
          <td>{sig_tag}</td>
          <td>{row['entry_beta']}</td>
          <td>${row['entry_price_y']:.2f}</td>
          <td>${row['exit_price_y']:.2f}</td>
          <td style="color:{pnl_color};font-weight:600">${row['pnl_total']:,.2f}</td>
        </tr>"""
    return f"""<table>
    <thead><tr>
      <th>Entry</th><th>Exit</th><th>Holding</th><th>Side</th>
      <th>β</th><th>Entry Y</th><th>Exit Y</th><th>P&L</th>
    </tr></thead>
    <tbody>{rows}</tbody>
    </table>"""


def generate_tearsheet(
    ticker_y: str,
    ticker_x: str,
    metrics: dict,
    signal_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    portfolio_values: pd.Series,
    output_path: str = "results/tearsheet.html",
) -> str:
    """
    Generate and save the HTML tearsheet.

    Returns
    -------
    str  Path to the saved HTML file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pair_label = f"{ticker_y} / {ticker_x}"
    date_range = (
        f"{signal_df.index[0].date()} → {signal_df.index[-1].date()}"
    )

    equity_chart = _plot_equity_drawdown(portfolio_values, pair_label)
    zscore_chart  = _plot_spread_zscore(signal_df, pair_label)
    beta_chart    = _plot_hedge_ratio(signal_df, pair_label)
    trade_pnl_b64 = _plot_trade_pnl(trades_df, pair_label)

    trade_pnl_section = ""
    if trade_pnl_b64:
        trade_pnl_section = f"""
        <div class="section">
          <div class="section-title">Per-Trade P&L</div>
          <img class="chart-img" src="data:image/png;base64,{trade_pnl_b64}" alt="Trade PnL">
        </div>"""

    ending_capital = metrics.get("ending_capital", 0)

    html = HTML_TEMPLATE.format(
        pair_label=pair_label,
        date_range=date_range,
        generated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        total_return_pct=metrics["total_return_pct"],
        ann_return_pct=metrics["ann_return_pct"],
        sharpe_ratio=metrics["sharpe_ratio"],
        max_drawdown_pct=metrics["max_drawdown_pct"],
        calmar_ratio=metrics["calmar_ratio"],
        ann_volatility_pct=metrics["ann_volatility_pct"],
        n_trades=metrics["n_trades"],
        win_rate_pct=metrics["win_rate_pct"],
        avg_pnl_per_trade=metrics["avg_pnl_per_trade"],
        profit_factor=metrics["profit_factor"],
        avg_holding_days=metrics["avg_holding_days"],
        ending_capital=ending_capital,
        ret_class=_color_class(metrics["total_return_pct"]),
        ann_ret_class=_color_class(metrics["ann_return_pct"]),
        sharpe_class=_color_class(metrics["sharpe_ratio"]),
        win_class=_color_class(metrics["win_rate_pct"] - 50),
        avgpnl_class=_color_class(metrics["avg_pnl_per_trade"]),
        pf_class=_color_class(metrics["profit_factor"] - 1),
        equity_chart=equity_chart,
        zscore_chart=zscore_chart,
        beta_chart=beta_chart,
        trade_pnl_section=trade_pnl_section,
        trade_table=_build_trade_table(trades_df),
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info(f"Tearsheet saved → {output_path}")
    return output_path
