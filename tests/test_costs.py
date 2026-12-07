"""Tests for src.costs module."""

import pytest
from src.costs import CostModel, apply_option_costs, apply_etf_costs


def test_option_costs_increase_net_debit():
    """Net debit after costs > before costs."""
    model = CostModel()
    original = 1.50
    adjusted = apply_option_costs(original, 25.0, 1, model)
    assert adjusted > original


def test_etf_costs_positive():
    """ETF friction is always positive."""
    model = CostModel()
    friction = apply_etf_costs(5000.0, 200.0, model)
    assert friction > 0


def test_zero_costs_model():
    """With all costs=0, net debit is unchanged."""
    model = CostModel(
        options_bid_ask_pct=0.0,
        etf_slippage_pct=0.0,
        commission_per_contract=0.0,
        commission_per_etf_share=0.0,
    )
    original = 1.50
    adjusted = apply_option_costs(original, 25.0, 1, model)
    assert abs(adjusted - original) < 1e-10


def test_etf_zero_costs():
    """Zero costs → zero friction."""
    model = CostModel(
        options_bid_ask_pct=0.0,
        etf_slippage_pct=0.0,
        commission_per_contract=0.0,
        commission_per_etf_share=0.0,
    )
    friction = apply_etf_costs(5000.0, 200.0, model)
    assert friction == 0.0


def test_costs_from_config():
    """Load from config dict and verify values."""
    cfg = {
        "costs": {
            "options_bid_ask_pct": 0.03,
            "etf_slippage_pct": 0.002,
            "commission_per_contract": 0.75,
            "commission_per_etf_share": 0.01,
        }
    }
    model = CostModel.from_config(cfg)
    assert model.options_bid_ask_pct == 0.03
    assert model.commission_per_contract == 0.75
