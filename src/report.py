"""HTML report generation with Plotly charts and Jinja2 templating."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from jinja2 import Template

from src import ROOT

log = logging.getLogger(__name__)


def build_equity_curve_plot(results: dict) -> str:
    """Interactive Plotly chart of equity curves for all variants."""
    fig = go.Figure()

    for name, (eq, trades, metrics) in results.items():
        if eq is None:
            continue
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq["cumulative_pnl"],
            mode="lines", name=name.replace("_", " "),
        ))

    fig.update_layout(
        title="Cumulative Profit/Loss by Strategy Variant",
        xaxis_title="Date",
        yaxis_title="Cumulative P&L ($)",
        template="plotly_white",
        height=500,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_drawdown_plot(results: dict) -> str:
    """Plotly chart of drawdowns for all variants."""
    fig = go.Figure()

    for name, (eq, trades, metrics) in results.items():
        if eq is None or "drawdown" not in eq.columns:
            continue
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq["drawdown"] * 100,
            mode="lines", name=name.replace("_", " "),
            fill="tozeroy",
        ))

    fig.update_layout(
        title="Drawdown Over Time",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_white",
        height=400,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_convergence_plot(spread_frame: pd.DataFrame) -> str:
    """Plotly chart showing z-score and half-life over time."""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Z-Score of Gold/Silver Spread", "Rolling Half-Life (Days)"),
        shared_xaxes=True,
        vertical_spacing=0.12,
    )

    # Z-score
    zscore = spread_frame["zscore"].dropna()
    fig.add_trace(
        go.Scatter(x=zscore.index, y=zscore, mode="lines", name="Z-Score",
                   line=dict(width=1)),
        row=1, col=1,
    )
    fig.add_hline(y=2, line_dash="dash", line_color="red", row=1, col=1)
    fig.add_hline(y=-2, line_dash="dash", line_color="green", row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", row=1, col=1)

    # Half-life
    if "half_life_days" in spread_frame.columns:
        hl = spread_frame["half_life_days"].dropna()
        fig.add_trace(
            go.Scatter(x=hl.index, y=hl, mode="lines", name="Half-Life",
                       line=dict(width=1, color="orange")),
            row=2, col=1,
        )
        fig.add_hline(y=45, line_dash="dash", line_color="red", row=2, col=1,
                      annotation_text="Max short DTE")

    fig.update_layout(template="plotly_white", height=600, showlegend=True)
    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_metrics_table(comparison_df: pd.DataFrame) -> str:
    """Format comparison DataFrame as an HTML table."""
    if comparison_df.empty:
        return "<p>No comparison data available.</p>"

    # Format numbers
    fmt = comparison_df.copy()
    for col in fmt.columns:
        if col == "variant":
            continue
        if "rate" in col or "return" in col or "drawdown" in col:
            fmt[col] = fmt[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "N/A")
        elif "ratio" in col or "factor" in col:
            fmt[col] = fmt[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")
        elif "pnl" in col or "debit" in col or "profit" in col:
            fmt[col] = fmt[col].apply(lambda x: f"${x:,.2f}" if pd.notna(x) else "N/A")
        elif "trade" in col.lower() or col == "num_trades":
            fmt[col] = fmt[col].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "N/A")
        else:
            fmt[col] = fmt[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")

    # Rename columns to plain English
    rename = {
        "variant": "Strategy",
        "total_return": "Total Return",
        "annualized_return": "Annual Return",
        "sharpe_ratio": "Sharpe Ratio",
        "max_drawdown": "Max Drawdown",
        "num_trades": "Trades",
        "win_rate": "Win Rate",
        "avg_pnl_per_trade": "Avg P&L/Trade",
        "profit_factor": "Profit Factor",
        "avg_days_in_trade": "Avg Days",
        "full_win_rate": "Full Win Rate",
        "avg_net_debit": "Avg Cost",
        "avg_max_profit": "Avg Max Profit",
        "sortino_ratio": "Sortino",
    }
    fmt = fmt.rename(columns=rename)

    return fmt.to_html(index=False, classes="metrics-table", border=0)


def build_convergence_analysis(results: dict) -> str:
    """Analyze which leg did the converging: did silver move to gold, or gold to silver?"""
    rows = []
    for name, (eq, trades, metrics) in results.items():
        if eq is None:
            continue
        for t in trades:
            if not hasattr(t, "slv_at_signal") or not hasattr(t, "slv_at_expiry"):
                continue
            if t.slv_at_expiry is None:
                continue

            slv_move = abs(t.slv_at_expiry - t.slv_at_signal) if hasattr(t, "slv_at_signal") else 0
            fair_move = abs(t.fair_slv_at_signal - t.slv_at_signal) if hasattr(t, "fair_slv_at_signal") else 0
            reached_fair = False
            if hasattr(t, "direction"):
                if t.direction == "bull_call":
                    reached_fair = t.slv_at_expiry >= t.fair_slv_at_signal
                elif t.direction == "bear_put":
                    reached_fair = t.slv_at_expiry <= t.fair_slv_at_signal

            rows.append({
                "variant": name,
                "direction": getattr(t, "direction", "N/A"),
                "slv_moved_pct": slv_move / t.slv_at_signal * 100 if t.slv_at_signal else 0,
                "reached_fair_value": reached_fair,
            })

    if not rows:
        return "<p>No trade data available for convergence analysis.</p>"

    df = pd.DataFrame(rows)
    summary_parts = []

    for variant in df["variant"].unique():
        vdf = df[df["variant"] == variant]
        n = len(vdf)
        reached = vdf["reached_fair_value"].sum()
        pct = reached / n * 100 if n > 0 else 0
        avg_move = vdf["slv_moved_pct"].mean()
        summary_parts.append(
            f"<li><strong>{variant}</strong>: Silver reached fair value in "
            f"{reached}/{n} trades ({pct:.0f}%). Average SLV move: {avg_move:.1f}%.</li>"
        )

    return "<ul>" + "\n".join(summary_parts) + "</ul>"


REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Gold/Silver Pairs Trading Backtest</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #ffffff;
            color: #333333;
            line-height: 1.6;
        }
        h1 { color: #1a1a1a; border-bottom: 2px solid #e0e0e0; padding-bottom: 10px; }
        h2 { color: #2c2c2c; margin-top: 2em; }
        .summary-box {
            background: #f8f9fa;
            border-left: 4px solid #4a90d9;
            padding: 15px 20px;
            margin: 20px 0;
            border-radius: 0 4px 4px 0;
        }
        .warning-box {
            background: #fff8e1;
            border-left: 4px solid #ffc107;
            padding: 15px 20px;
            margin: 20px 0;
            border-radius: 0 4px 4px 0;
        }
        .metrics-table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        .metrics-table th, .metrics-table td {
            padding: 10px 12px;
            text-align: left;
            border-bottom: 1px solid #e0e0e0;
        }
        .metrics-table th {
            background: #f5f5f5;
            font-weight: 600;
        }
        .metrics-table tr:hover { background: #f9f9f9; }
        .meta { color: #888; font-size: 0.9em; }
        pre { background: #f5f5f5; padding: 15px; border-radius: 4px; overflow-x: auto; }
    </style>
</head>
<body>
    <h1>Gold/Silver Pairs Trading Backtest</h1>
    <p class="meta">Generated: {{ generated_at }} | Data: {{ data_start }} to {{ data_end }} | {{ data_days }} trading days</p>

    <h2>1. What This Means</h2>
    <div class="summary-box">
        {{ summary_text }}
    </div>

    {% if vol_warning %}
    <div class="warning-box">
        <strong>Note:</strong> {{ vol_warning }}
    </div>
    {% endif %}

    <h2>2. How Tightly Gold and Silver Are Tied</h2>
    <p>{{ coint_text }}</p>
    {{ convergence_plot | safe }}

    <h2>3. Strategy Comparison</h2>
    {{ metrics_table | safe }}

    <h2>4. How Often Silver Reached Fair Value Before Expiry</h2>
    {{ convergence_analysis | safe }}

    <h2>5. Equity Curves</h2>
    {{ equity_curve_plot | safe }}

    <h2>6. Drawdowns</h2>
    {{ drawdown_plot | safe }}

    {% if wf_summary %}
    <h2>7. Walk-Forward Validation</h2>
    <div class="summary-box">
        {{ wf_summary }}
    </div>
    {% endif %}

    <h2>8. Assumptions and Methodology</h2>
    <pre>{{ assumptions_text }}</pre>
</body>
</html>"""


def render_report(
    results: dict,
    comparison_df: pd.DataFrame,
    spread_frame: Optional[pd.DataFrame] = None,
    coint_result: Optional[dict] = None,
    halflife_result: Optional[dict] = None,
    wf_results: Optional[dict] = None,
    cfg: Optional[dict] = None,
    output_path: Optional[str] = None,
) -> str:
    """Render the full HTML report."""
    template = Template(REPORT_TEMPLATE)

    # Summary text
    if comparison_df.empty:
        summary = "No variant results to compare."
    else:
        best = comparison_df.iloc[0]
        summary = (
            f"<p>The best-performing variant by Sharpe ratio is <strong>{best.get('variant', 'N/A')}</strong> "
            f"with a Sharpe of {best.get('sharpe_ratio', 0):.2f}.</p>"
        )
        if halflife_result and halflife_result.get("verdict"):
            summary += f"<p><strong>Half-life verdict:</strong> {halflife_result['verdict']}</p>"

    # Cointegration text
    coint_text = ""
    if coint_result:
        coint_text = coint_result.get("interpretation", "")

    # Vol warning
    vol_warning = "Option prices are modeled using Black-Scholes with estimated volatility. All results are optimistic compared to real-market execution."

    # Walk-forward summary
    wf_summary = ""
    if wf_results:
        for name, wf_df in wf_results.items():
            if wf_df.empty:
                continue
            from src.walk_forward import summarize_walk_forward
            s = summarize_walk_forward(wf_df)
            wf_summary += (
                f"<p><strong>{name}</strong>: Mean Sharpe {s['mean_sharpe']:.2f} "
                f"(±{s['std_sharpe']:.2f}), "
                f"{s['pct_profitable_windows']:.0%} profitable windows, "
                f"Mean max drawdown {s['mean_max_drawdown']:.2%}.</p>"
            )

    # Assumptions text
    assumptions_path = ROOT / "ASSUMPTIONS.md"
    assumptions_text = ""
    if assumptions_path.exists():
        assumptions_text = assumptions_path.read_text()

    # Data range
    data_start = data_end = data_days = "N/A"
    if spread_frame is not None and len(spread_frame) > 0:
        data_start = str(spread_frame.index[0].date())
        data_end = str(spread_frame.index[-1].date())
        data_days = str(len(spread_frame))

    html = template.render(
        generated_at=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        data_start=data_start,
        data_end=data_end,
        data_days=data_days,
        summary_text=summary,
        vol_warning=vol_warning,
        coint_text=coint_text,
        convergence_plot=build_convergence_plot(spread_frame) if spread_frame is not None else "",
        metrics_table=build_metrics_table(comparison_df),
        convergence_analysis=build_convergence_analysis(results),
        equity_curve_plot=build_equity_curve_plot(results),
        drawdown_plot=build_drawdown_plot(results),
        wf_summary=wf_summary if wf_summary else None,
        assumptions_text=assumptions_text,
    )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        log.info(f"Report written to {out}")

    return html
