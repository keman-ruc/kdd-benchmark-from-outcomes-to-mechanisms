"""Batch runner for Scenario B prompt experiments."""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_single_model(
    model_name: str,
    gt_path: str,
    versions: list[str],
    rounds: int,
    config_file: str,
    output_dir: str,
) -> tuple[str, int]:
    """Run all prompt versions for one model."""
    cmd = [
        sys.executable,
        "d:/benchmark/run_prompt_experiments.py",
        "--model",
        model_name,
        "--versions",
        *versions,
        "--rounds",
        str(rounds),
        "--gt-path",
        gt_path,
        "--config-file",
        config_file,
        "--output-dir",
        output_dir,
    ]

    print(f"\n{'=' * 80}")
    print(f"[START] model: {model_name}")
    print(f"{'=' * 80}")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(cmd, env=env, capture_output=False, text=True)
    return model_name, result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch run Scenario B prompt experiments")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "gpt-5.2",
            "gpt-5.1",
            "gpt-5.1-2025-11-13",
            "gpt-5",
            "deepseek-v3.2",
            "deepseek-v3.1",
            "deepseek-v3-0324",
            "deepseek-r1",
            "qwen-plus",
            "qwen-plus-2025-12-01",
            "qwen3-max-2026-01-23",
            "qwen3-max",
        ],
        help="Model names",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["b.v0", "b.v1", "b.v2", "b.v3", "b.v4", "b.v5"],
        help="Prompt versions",
    )
    parser.add_argument("--rounds", type=int, default=5, help="Rounds per prompt version")
    parser.add_argument(
        "--gt-path",
        type=str,
        default="data/ground_truth/sensitivity_b_n100/scenario_b_rho0.6_v0.6-0.9.json",
        help="Ground truth file path",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default="configs/model_configs.json",
        help="Model config file path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results/prompt_experiments_b",
        help="Output directory for prompt experiment results",
    )

    args = parser.parse_args()

    print(f"\n{'=' * 80}")
    print("Batch prompt experiments")
    print(f"{'=' * 80}")
    print(f"models: {len(args.models)}")
    print(f"versions: {args.versions}")
    print(f"rounds: {args.rounds}")
    print(f"gt_path: {args.gt_path}")
    print(f"output_dir: {args.output_dir}")
    print(f"total: {len(args.models)} x {len(args.versions)} x {args.rounds}")
    print(f"{'=' * 80}\n")

    if not Path(args.gt_path).exists():
        print(f"[ERROR] GT file does not exist: {args.gt_path}")
        return

    results: list[tuple[str, int]] = []
    for i, model_name in enumerate(args.models, 1):
        print(f"\n{'#' * 80}")
        print(f"[{i}/{len(args.models)}] running model: {model_name}")
        print(f"{'#' * 80}\n")

        try:
            name, returncode = run_single_model(
                model_name=model_name,
                gt_path=args.gt_path,
                versions=args.versions,
                rounds=args.rounds,
                config_file=args.config_file,
                output_dir=args.output_dir,
            )
            results.append((name, returncode))
            if returncode == 0:
                print(f"\n[OK] model {name} completed")
            else:
                print(f"\n[FAIL] model {name} failed (exit code={returncode})")
        except Exception as exc:
            print(f"\n[EXCEPTION] model {model_name}: {exc}")
            results.append((model_name, -1))

    print(f"\n{'=' * 80}")
    print("Experiment summary")
    print(f"{'=' * 80}")
    success_count = sum(1 for _, rc in results if rc == 0)
    fail_count = sum(1 for _, rc in results if rc != 0)
    print(f"success: {success_count}/{len(results)}")
    print(f"failed: {fail_count}/{len(results)}")

    if fail_count > 0:
        print("\nfailed models:")
        for name, rc in results:
            if rc != 0:
                print(f"  - {name} (exit code={rc})")

    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
