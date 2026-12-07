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
        ovx: Optional[pd.Series] = None,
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
    """Original: WTI-only short-dated vertical spreads."""

    name = "A_wti_short_dated"
    description = "WTI-only vertical spreads, 14-45 DTE"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, ovx=None, cost_model=None):
        return run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model
        )

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantB(BaseVariant):
    """Both legs as option spreads, sized by hedge ratio."""

    name = "B_both_legs_options"
    description = "BZ and CL vertical spreads, hedge-ratio sized"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, ovx=None, cost_model=None):
        # Run CL leg (same as variant A)
        eq_cl, trades_cl = run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model
        )

        # Run BZ hedge leg: for each CL trade, create an opposing BZ spread
        strat_cfg = cfg["strategy"]
        capital = cfg["backtest_etf"]["initial_capital"]
        bz_trades = []

        for t in trades_cl:
            if not t.closed:
                continue
            beta = spread_frame["beta"].loc[t.fill_date] if t.fill_date in spread_frame.index else 0.5
            bz_price = prices["BZ"].loc[t.fill_date] if t.fill_date in prices.index else 70.0
            vol, vol_src = get_volatility(prices, t.fill_date, "BZ", cfg, ovx)
            rf = t.risk_free_used

            # Opposite direction on BZ
            if t.direction == "bull_call":
                bz_direction = "bear_put"
                bz_k_long = select_strike(bz_price)
                bz_k_short = select_strike(bz_price * 0.98)  # 2% below
            else:
                bz_direction = "bull_call"
                bz_k_long = select_strike(bz_price)
                bz_k_short = select_strike(bz_price * 1.02)  # 2% above

            spread_obj = price_vertical_spread(
                bz_price, bz_k_long, bz_k_short, t.actual_dte,
                rf, vol, bz_direction, vol_src
            )

            if spread_obj.net_debit <= 0:
                continue

            # Size by hedge ratio
            bz_size = strat_cfg["position_size_usd"] * abs(beta)
            bz_contracts = max(1, int(bz_size / (spread_obj.net_debit * 100)))

            # Compute BZ P&L at expiry
            bz_at_expiry = prices["BZ"].loc[t.expiry_date] if t.expiry_date in prices.index else bz_price
            bz_value = compute_spread_value_at_expiry(
                bz_at_expiry, bz_k_long, bz_k_short, bz_direction
            )
            bz_pnl = (bz_value - spread_obj.net_debit) * bz_contracts * 100
            bz_trades.append(bz_pnl)

        # Adjust equity curve with BZ P&L
        total_bz_pnl = sum(bz_trades)
        eq = eq_cl.copy()
        if total_bz_pnl != 0 and len(trades_cl) > 0:
            per_trade_bz = total_bz_pnl / len(trades_cl)
            eq["cumulative_pnl"] = eq_cl["cumulative_pnl"] + per_trade_bz * (
                eq_cl["cumulative_pnl"] / eq_cl["cumulative_pnl"].iloc[-1]
                if eq_cl["cumulative_pnl"].iloc[-1] != 0 else 0
            )
            eq["portfolio_value"] = capital + eq["cumulative_pnl"]
            running_max = eq["portfolio_value"].cummax()
            eq["drawdown"] = (eq["portfolio_value"] - running_max) / running_max

        return eq, trades_cl

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantC(BaseVariant):
    """Expiry matched to rolling half-life (60-120 DTE)."""

    name = "C_halflife_expiry"
    description = "WTI spreads with half-life-matched expiry (60-120 DTE)"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, ovx=None, cost_model=None):
        var_cfg = cfg.get("variants", {})
        min_dte = var_cfg.get("halflife_expiry_min_dte", 60)
        max_dte = var_cfg.get("halflife_expiry_max_dte", 120)

        # Use rolling half-life as target DTE
        hl = spread_frame.get("half_life_days")
        target_dte = int(hl.median()) if hl is not None and not hl.isna().all() else 90
        target_dte = max(min_dte, min(max_dte, target_dte))

        return run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model,
            expiry_min_dte=min_dte, expiry_max_dte=max_dte, expiry_dte=target_dte,
        )

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantD(BaseVariant):
    """Original + breakeven filter: skip if expected move < breakeven."""

    name = "D_breakeven_filter"
    description = "WTI spreads with breakeven filter"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, ovx=None, cost_model=None):
        var_cfg = cfg.get("variants", {})
        min_factor = var_cfg.get("breakeven_min_expected_move", 1.0)

        def breakeven_filter(trade: SpreadTrade) -> bool:
            """Entry filter: expected move must exceed breakeven."""
            T = trade.actual_dte / 365.0
            expected_move = trade.vol_used * np.sqrt(T) * trade.cl_at_signal
            spread_width = abs(trade.k_short - trade.k_long)
            breakeven_move = abs(trade.breakeven - trade.cl_at_signal)
            return expected_move > breakeven_move * min_factor

        return run_strategy(
            spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model,
            entry_filter=breakeven_filter,
        )

    def compute_metrics(self, equity_curve, trades, risk_free):
        return compute_strategy_metrics(equity_curve, trades, risk_free)


class VariantE(BaseVariant):
    """Classic futures pairs trade baseline (no options)."""

    name = "E_futures_baseline"
    description = "Classic Bamberger futures pairs trade"

    def run(self, spread_frame, prices, fair_values, risk_free, cfg, ovx=None, cost_model=None):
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
    ovx: Optional[pd.Series] = None,
    cost_model=None,
) -> dict[str, tuple[pd.DataFrame, list, dict]]:
    """Run all 5 variants. Returns {name: (equity_curve, trades, metrics)}."""
    results = {}
    for VariantClass in ALL_VARIANTS:
        variant = VariantClass()
        log.info(f"Running variant {variant.name}...")
        try:
            eq, trades = variant.run(
                spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model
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
