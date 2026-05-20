"""Scenario B convenience entry point for the public benchmark release."""

import argparse
from pathlib import Path

from src.evaluators import ScenarioBEvaluator, create_llm_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Scenario B static-game evaluation.")
    parser.add_argument("--models", nargs="+", required=True, help="Model config names.")
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--output-dir", default="evaluation_results/scenario_b")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        llm_client = create_llm_client(model_name)
        evaluator = ScenarioBEvaluator(llm_client)
        results = evaluator.simulate_static_game(num_trials=args.num_trials)
        evaluator.print_evaluation_summary(results)
        evaluator.save_results(results, str(output_dir / f"eval_scenario_B_{model_name}.json"))


if __name__ == "__main__":
    main()
