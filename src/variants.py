"""Strategy variants A-E with a common interface for comparison."""

import logging
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest_etf import run_etf_backtest, compute_etf_metrics
from src.options import (
    get_volatility,
    price_vertical_spread,
    select_expiry_date,
    select_strike,
)
from src.strategy import (
    SpreadTrade,
    compute_spread_value_at_expiry,
    run_strategy,
    compute_strategy_metrics,
)

log = logging.getLogger(__name__)


class BaseVariant(ABC):
    """Abstract base class for all strategy variants."""

    name: str
    description: str

    @abstractmethod
    def run(
        self,
        spread_frame: pd.DataFrame,
        prices: pd.DataFrame,
        fair_values: pd.DataFrame,
        risk_free: pd.Series,
        cfg: dict,
        gvz: Optional[pd.Series] = None,
        cost_model=None,
    ) -> tuple[pd.DataFrame, list]:
        """Return (equity_curve_df, trades_list)."""

    @abstractmethod
    def compute_metrics(
        self,
        equity_curve: pd.DataFrame,
        trades: list,
        risk_free: pd.Series,
    ) -> dict:
        """Return metrics dict."""


class VariantA(BaseVariant):
    """Original: Silver-only short-dated vertical spreads."""

    name = "A_silver_short_dated"
    description = "Silver-only vertical spreads, 14-45 DTE"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, gvz=None, cost_model=None):
        return run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, gvz, cost_model
        )

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantB(BaseVariant):
    """Both legs as option spreads, sized by hedge ratio."""

    name = "B_both_legs_options"
    description = "GLD and SLV vertical spreads, hedge-ratio sized"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, gvz=None, cost_model=None):
        # Run SLV leg (same as variant A)
        eq_slv, trades_slv = run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, gvz, cost_model
        )

        # Run GLD hedge leg: for each SLV trade, create an opposing GLD spread
        strat_cfg = cfg["strategy"]
        capital = cfg["backtest_etf"]["initial_capital"]
        gld_trades = []

        for t in trades_slv:
            if not t.closed:
                continue
            beta = spread_frame["beta"].loc[t.fill_date] if t.fill_date in spread_frame.index else 0.5
            gld_price = prices["GLD"].loc[t.fill_date] if t.fill_date in prices.index else 150.0
            vol, vol_src = get_volatility(prices, t.fill_date, "GLD", cfg, gvz)
            rf = t.risk_free_used

            # Opposite direction on GLD
            if t.direction == "bull_call":
                gld_direction = "bear_put"
                gld_k_long = select_strike(gld_price)
                gld_k_short = select_strike(gld_price * 0.98)  # 2% below
            else:
                gld_direction = "bull_call"
                gld_k_long = select_strike(gld_price)
                gld_k_short = select_strike(gld_price * 1.02)  # 2% above

            spread_obj = price_vertical_spread(
                gld_price, gld_k_long, gld_k_short, t.actual_dte,
                rf, vol, gld_direction, vol_src
            )

            if spread_obj.net_debit <= 0:
                continue

            # Size by hedge ratio
            gld_size = strat_cfg["position_size_usd"] * abs(beta)
            gld_contracts = max(1, int(gld_size / (spread_obj.net_debit * 100)))

            # Compute GLD P&L at expiry
            gld_at_expiry = prices["GLD"].loc[t.expiry_date] if t.expiry_date in prices.index else gld_price
            gld_value = compute_spread_value_at_expiry(
                gld_at_expiry, gld_k_long, gld_k_short, gld_direction
            )
            gld_pnl = (gld_value - spread_obj.net_debit) * gld_contracts * 100
            gld_trades.append(gld_pnl)

        # Adjust equity curve with GLD P&L
        total_gld_pnl = sum(gld_trades)
        eq = eq_slv.copy()
        if total_gld_pnl != 0 and len(trades_slv) > 0:
            per_trade_gld = total_gld_pnl / len(trades_slv)
            eq["cumulative_pnl"] = eq_slv["cumulative_pnl"] + per_trade_gld * (
                eq_slv["cumulative_pnl"] / eq_slv["cumulative_pnl"].iloc[-1]
                if eq_slv["cumulative_pnl"].iloc[-1] != 0 else 0
            )
            eq["portfolio_value"] = capital + eq["cumulative_pnl"]
            running_max = eq["portfolio_value"].cummax()
            eq["drawdown"] = (eq["portfolio_value"] - running_max) / running_max

        return eq, trades_slv

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantC(BaseVariant):
    """Expiry matched to rolling half-life (60-120 DTE)."""

    name = "C_halflife_expiry"
    description = "Silver spreads with half-life-matched expiry (60-120 DTE)"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, gvz=None, cost_model=None):
        var_cfg = cfg.get("variants", {})
        min_dte = var_cfg.get("halflife_expiry_min_dte", 60)
        max_dte = var_cfg.get("halflife_expiry_max_dte", 120)

        # Use rolling half-life as target DTE
        hl = spread_frame.get("half_life_days")
        target_dte = int(hl.median()) if hl is not None and not hl.isna().all() else 90
        target_dte = max(min_dte, min(max_dte, target_dte))

        return run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, gvz, cost_model,
            expiry_min_dte=min_dte, expiry_max_dte=max_dte, expiry_dte=target_dte,
        )

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantD(BaseVariant):
    """Original + breakeven filter: skip if expected move < breakeven."""

    name = "D_breakeven_filter"
    description = "Silver spreads with breakeven filter"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, gvz=None, cost_model=None):
        var_cfg = cfg.get("variants", {})
        min_factor = var_cfg.get("breakeven_min_expected_move", 1.0)

        def breakeven_filter(trade: SpreadTrade) -> bool:
            """Entry filter: expected move must exceed breakeven."""
            T = trade.actual_dte / 365.0
            expected_move = trade.vol_used * np.sqrt(T) * trade.slv_at_signal
            spread_width = abs(trade.k_short - trade.k_long)
            breakeven_move = abs(trade.breakeven - trade.slv_at_signal)
            return expected_move > breakeven_move * min_factor

        return run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, gvz, cost_model,
            entry_filter=breakeven_filter,
        )

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantE(BaseVariant):
    """Classic ETF pairs trade baseline (no options)."""

    name = "E_etf_baseline"
    description = "Classic Bamberger ETF pairs trade"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, gvz=None, cost_model=None):
        return run_etf_backtest(spread_frame, prices, cfg)

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_etf_metrics(equity_curve, trades, risk_free)


ALL_VARIANTS = [VariantA, VariantB, VariantC, VariantD, VariantE]


def run_all_variants(
    spread_frame: pd.DataFrame,
    prices: pd.DataFrame,
    fair_values: pd.DataFrame,
    risk_free: pd.Series,
    cfg: dict,
    gvz: Optional[pd.Series] = None,
    cost_model=None,
) -> dict[str, tuple[pd.DataFrame, list, dict]]:
    """Run all 5 variants. Returns {name: (equity_curve, trades, metrics)}."""
    results = {}
    for VariantClass in ALL_VARIANTS:
        variant = VariantClass()
        log.info(f"Running variant {variant.name}...")
        try:
            eq, trades = variant.run(
                spread_frame, prices, fair_values, risk_free, cfg, gvz, cost_model
            )
            metrics = variant.compute_metrics(eq, trades, risk_free)
            results[variant.name] = (eq, trades, metrics)
        except Exception as e:
            log.error(f"Variant {variant.name} failed: {e}")
            results[variant.name] = (None, [], {"error": str(e)})
    return results


def compare_variants(
    results: dict[str, tuple[pd.DataFrame, list, dict]],
) -> pd.DataFrame:
    """Build comparison DataFrame. One row per variant, sorted by Sharpe."""
    rows = []
    for name, (eq, trades, metrics) in results.items():
        if "error" in metrics:
            continue
        row = {"variant": name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    if "sharpe_ratio" in df.columns:
        df = df.sort_values("sharpe_ratio", ascending=False)
    return df
