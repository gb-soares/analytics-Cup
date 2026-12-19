"""Single entry point to run the complete Liga ACB analysis pipeline in order."""

from __future__ import annotations

import argparse
import time

from src.causal_delta_xp import run_causal_matching_and_decomposition
from src.data_pipeline import main as run_data_pipeline
from src.delayed_advantage import build_delayed_advantage_dataset
from src.screen_detector import run_all_games as run_screen_detector
from src.xp_model import train_xp_model


def run_all(overwrite_tracking: bool = False) -> None:
    """Execute all 5 pipeline stages sequentially."""
    t_total = time.perf_counter()

    steps = [
        ("1/5 Data pipeline (Macro, Micro & 25fps tracking)", lambda: run_data_pipeline(overwrite_tracking=overwrite_tracking)),
        ("2/5 25fps screen detection", run_screen_detector),
        ("3/5 Shooter-identity-free xP model", train_xp_model),
        ("4/5 Causal matching & delta-xP decomposition", run_causal_matching_and_decomposition),
        ("5/5 Delayed advantage pass-chain dataset", lambda: build_delayed_advantage_dataset(save=True)),
    ]

    for label, fn in steps:
        print(f"\n=== [{label}] ===")
        t0 = time.perf_counter()
        fn()
        print(f"=== Completed {label} in {time.perf_counter() - t0:.1f}s ===")

    print(f"\nAll 5 pipeline stages completed in {time.perf_counter() - t_total:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete Liga ACB screen & shot-quality pipeline.")
    parser.add_argument(
        "--overwrite-tracking",
        action="store_true",
        help="Recompute 25fps tracking parquet caches even if they already exist.",
    )
    args = parser.parse_args()
    run_all(overwrite_tracking=args.overwrite_tracking)


if __name__ == "__main__":
    main()
