"""Entry point: python -m src.run_all — runs the full pipeline and generates the report."""

import argparse
import logging
import sys

from src import ROOT
from src.costs import CostModel
from src.data import load_all_data, load_config
from src.fair_value import compute_all_fair_values
from src.report import render_report
from src.spread import (
    build_spread_frame,
    compute_halflife,
    compute_log_prices,
    engle_granger_full,
    rolling_ols_hedge_ratio,
)
from src.variants import ALL_VARIANTS, compare_variants, run_all_variants
from src.walk_forward import run_walk_forward

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)


def main(cfg_path=None, run_wf=True, force_refresh=False):
    """Full pipeline: data -> spread -> fair value -> variants -> costs -> report."""
    log.info("Loading configuration...")
    cfg = load_config(cfg_path)

    log.info("Loading price data...")
    prices, risk_free = load_all_data(cfg, force_refresh=force_refresh)
    log.info(f"  {len(prices)} trading days loaded")

    # Try to download OVX for crude oil volatility
    ovx = None
    try:
        from src.data import download_equity_prices
        cache_dir = ROOT / cfg["data"]["cache_dir"]
        fmt = cfg["data"].get("cache_format", "parquet")
        ovx_df = download_equity_prices(
            ["^OVX"], cfg["data"]["start_date"], cfg["data"].get("end_date"),
            cache_dir, fmt, force_refresh,
        )
        ovx_col = "OVX" if "OVX" in ovx_df.columns else "^OVX"
        if ovx_col in ovx_df.columns:
            ovx = ovx_df[ovx_col]
            log.info(f"  OVX loaded: {len(ovx)} data points")
    except Exception as e:
        log.warning(f"Could not load OVX: {e}. Using realized vol for all assets.")

    log.info("Computing spread frame...")
    spread_frame = build_spread_frame(prices, cfg)

    log.info("Running cointegration test...")
    log_prices = compute_log_prices(prices)
    coint_result = engle_granger_full(log_prices, cfg["spread"]["coint_alpha"])
    log.info(f"  {coint_result['interpretation']}")

    log.info("Computing half-life...")
    spread_clean = spread_frame["spread"].dropna()
    halflife_result = compute_halflife(spread_clean)
    log.info(f"  {halflife_result['verdict']}")

    log.info("Computing fair values...")
    hedge_params = rolling_ols_hedge_ratio(log_prices, cfg["spread"]["ols_window"])
    fair_values = compute_all_fair_values(
        prices, hedge_params, cfg["fair_value"]["lookbacks"]
    )

    # Run variants without costs
    log.info("Running all variants (no costs)...")
    results_no_cost = run_all_variants(
        spread_frame, prices, fair_values, risk_free, cfg, ovx
    )

    # Run variants with costs
    log.info("Running all variants (with costs)...")
    cost_model = CostModel.from_config(cfg)
    results_with_cost = run_all_variants(
        spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model
    )

    # Use results with costs for the main comparison
    comparison = compare_variants(results_with_cost)
    log.info(f"Comparison table:\n{comparison.to_string()}")

    # Walk-forward testing
    wf_results = None
    if run_wf:
        log.info("Running walk-forward validation...")
        wf_results = {}
        for VariantClass in ALL_VARIANTS:
            name = VariantClass.name
            log.info(f"  Walk-forward: {name}")
            try:
                wf_df = run_walk_forward(
                    spread_frame, prices, fair_values, risk_free, cfg,
                    variant_factory=VariantClass, gvz=ovx, cost_model=cost_model,
                )
                wf_results[name] = wf_df
                if not wf_df.empty:
                    log.info(f"    {len(wf_df)} windows completed")
            except Exception as e:
                log.warning(f"    Walk-forward for {name} failed: {e}")
                wf_results[name] = __import__("pandas").DataFrame()

    # Generate report
    log.info("Generating report...")
    output_path = cfg["report"]["output_path"]
    render_report(
        results=results_with_cost,
        comparison_df=comparison,
        spread_frame=spread_frame,
        coint_result=coint_result,
        halflife_result=halflife_result,
        wf_results=wf_results,
        cfg=cfg,
        output_path=output_path,
    )

    log.info(f"Done. Report at {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run WTI/Brent crude oil pairs backtest")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--no-walk-forward", action="store_true")
    parser.add_argument(
        "--force-refresh", action="store_true",
        help="Re-download data ignoring cache",
    )
    args = parser.parse_args()
    main(
        cfg_path=args.config,
        run_wf=not args.no_walk_forward,
        force_refresh=args.force_refresh,
    )
