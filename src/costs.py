"""Cost model: option bid-ask, commissions, and ETF slippage."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class CostModel:
    options_bid_ask_pct: float = 0.02
    etf_slippage_pct: float = 0.001
    commission_per_contract: float = 0.65
    commission_per_etf_share: float = 0.005

    @classmethod
    def from_config(cls, cfg: dict) -> "CostModel":
        c = cfg.get("costs", {})
        return cls(
            options_bid_ask_pct=c.get("options_bid_ask_pct", 0.02),
            etf_slippage_pct=c.get("etf_slippage_pct", 0.001),
            commission_per_contract=c.get("commission_per_contract", 0.65),
            commission_per_etf_share=c.get("commission_per_etf_share", 0.005),
        )


def apply_option_costs(
    net_debit: float,
    underlying_price: float,
    num_contracts: int = 1,
    cost_model: Optional[CostModel] = None,
) -> float:
    """Total cost to enter a vertical spread including friction.

    Returns net_debit + friction per contract.
    bid_ask_friction = net_debit * bid_ask_pct * 2 (each leg)
    commissions = 2 * commission_per_contract * num_contracts (2 legs)
    """
    if cost_model is None:
        cost_model = CostModel()

    bid_ask = net_debit * cost_model.options_bid_ask_pct * 2
    commissions = 2 * cost_model.commission_per_contract * num_contracts
    total_friction = bid_ask * num_contracts * 100 + commissions
    total_cost = net_debit * num_contracts * 100 + total_friction
    return total_cost / (num_contracts * 100) if num_contracts > 0 else net_debit


def apply_etf_costs(
    trade_value: float,
    num_shares: float,
    cost_model: Optional[CostModel] = None,
) -> float:
    """Total friction for one ETF leg.

    slippage = trade_value * slippage_pct
    commissions = abs(num_shares) * commission_per_share
    Returns friction amount (always positive).
    """
    if cost_model is None:
        cost_model = CostModel()

    slippage = abs(trade_value) * cost_model.etf_slippage_pct
    commissions = abs(num_shares) * cost_model.commission_per_etf_share
    return slippage + commissions
