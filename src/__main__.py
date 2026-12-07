"""Allow running as: python -m src"""
from src.run_all import main
import argparse

parser = argparse.ArgumentParser(description="Run gold/silver pairs backtest")
parser.add_argument("--config", default=None, help="Path to config.yaml")
parser.add_argument("--no-walk-forward", action="store_true")
parser.add_argument("--force-refresh", action="store_true",
                    help="Re-download data ignoring cache")
args = parser.parse_args()
main(cfg_path=args.config, run_wf=not args.no_walk_forward,
     force_refresh=args.force_refresh)
