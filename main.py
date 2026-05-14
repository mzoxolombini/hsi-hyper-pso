"""
Entry point for PSO Hyperspectral Image Classification experiments.

Usage:
    python main.py --method baseline
    python main.py --method ils
    python main.py --method hh
    python main.py --method enhanced
"""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Run PSO-based hyperspectral image classification experiments"
    )
    parser.add_argument(
        "--method",
        choices=["baseline", "ils", "hh", "enhanced"],
        default="enhanced",
        help=(
            "Method to run: "
            "'baseline' = PSO with fuzzy entropy, "
            "'ils' = PSO + Iterated Local Search, "
            "'hh' = PSO + Hyper-Heuristic (Kapur entropy), "
            "'enhanced' = Enhanced PSO + Hyper-Heuristic + Feature Extraction"
        ),
    )
    args = parser.parse_args()

    if args.method == "baseline":
        from src.pso_baseline import main as run
    elif args.method == "ils":
        from src.pso_iterated_local_search import main as run
    elif args.method == "hh":
        from src.pso_hyperheuristic import main as run
    elif args.method == "enhanced":
        from src.pso_hyperheuristic_enhanced_fe import main_enhanced as run

    run()


if __name__ == "__main__":
    main()
