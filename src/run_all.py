"""Single entry point to run the complete Liga ACB analysis pipeline in order."""

from __future__ import annotations

import argparse
import time

from src.causal_delta_xp import run_causal_matching_and_decomposition
from src.data_pipeline import main as run_data_pipeline
from src.delayed_advantage import build_delayed_advantage_dataset
from src.generate_readme_figure import generate_readme_figure
from src.screen_detector import evaluate_saved_detections, run_all_games as run_screen_detector
from src.tactical_decision import validate_simulator_on_real_possessions
from src.xp_model import train_xp_model


def run_all(overwrite_tracking: bool = False, skip_data_pipeline: bool = False) -> None:
    """Execute pipeline stages sequentially (optionally starting from cached processed data)."""
    t_total = time.perf_counter()

    steps: list[tuple[str, object]] = []
    if not skip_data_pipeline:
        steps.append(("1/6 Data pipeline (Macro, Micro & 25 fps tracking)", lambda: run_data_pipeline(overwrite_tracking=overwrite_tracking)))
        steps.append(("2/6 25 fps screen detection & evaluation", run_screen_detector))
    else:
        steps.append(("2/6 Re-evaluate saved 25 fps screen detections (relaxed + strict)", evaluate_saved_detections))

    steps.extend([
        ("3/6 Pure spatial xP ensemble (mediator-free, baseline-benchmarked)", train_xp_model),
        ("4/6 Half-court comparative inference (DR-ATT, OLS-FE, k-NN, GT robustness)", run_causal_matching_and_decomposition),
        ("5/6 Delayed advantage pass-chain dataset (unified 6.0 s window)", lambda: build_delayed_advantage_dataset(save=True)),
        ("6/6 What-If simulator validation & README figure", lambda: (validate_simulator_on_real_possessions(save=True), generate_readme_figure())),
    ])

    for label, fn in steps:
        print(f"\n=== [{label}] ===")
        t0 = time.perf_counter()
        fn()  # type: ignore[operator]
        print(f"=== Completed {label} in {time.perf_counter() - t0:.1f}s ===")

    print(f"\nPipeline completed in {time.perf_counter() - t_total:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Liga ACB screen & shot-quality pipeline.")
    parser.add_argument(
        "--overwrite-tracking",
        action="store_true",
        help="Recompute 25 fps tracking parquet caches even if they already exist.",
    )
    parser.add_argument(
        "--from-processed",
        action="store_true",
        help="Skip raw data parsing and run stages 2-6 from existing data/processed/.",
    )
    args = parser.parse_args()
    run_all(overwrite_tracking=args.overwrite_tracking, skip_data_pipeline=args.from_processed)


if __name__ == "__main__":
    main()
