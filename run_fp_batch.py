"""
批量运行虚拟博弈实验（Fictitious Play）
支持多个模型并行运行
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def run_single_fp(model_name: str, gt_path: str, max_rounds: int = 50, belief_window: int = 10):
    """运行单个模型的虚拟博弈实验"""
    cmd = [
        sys.executable,
        "-m",
        "src.evaluators.evaluate_scenario_b",
        "--mode", "fp",
        "--model", model_name,
        "--max_rounds", str(max_rounds),
        "--belief_window", str(belief_window),
        "--gt-path", gt_path
    ]

    print(f"\n{'='*60}")
    print(f"[启动] 模型：{model_name}")
    print(f"{'='*60}")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(cmd, env=env, capture_output=False, text=True)
    return model_name, result.returncode


def main():
    parser = argparse.ArgumentParser(description="批量运行虚拟博弈实验")
    parser.add_argument("--models", nargs="+",
                        default=["gpt-5.2", "gpt-5.1", "gpt-5.1-2025-11-13", "gpt-5",
                                 "deepseek-v3.2", "deepseek-v3.1", "deepseek-v3-0324", "deepseek-r1",
                                 "qwen-plus", "qwen-plus-2025-12-01", "qwen3-max-2026-01-23", "qwen3-max"],
                        help="模型名称列表")
    parser.add_argument("--gt-path", type=str,
                        default="data/ground_truth/sensitivity_b_n100/scenario_b_rho0.6_v0.6-0.9.json",
                        help="Ground Truth 文件路径")
    parser.add_argument("--max-rounds", type=int, default=50,
                        help="虚拟博弈最大轮数")
    parser.add_argument("--belief-window", type=int, default=10,
                        help="信念窗口大小")
    parser.add_argument("--max-workers", type=int, default=1,
                        help="并行运行的模型数量（默认 1，避免 API 速率限制）")

    args = parser.parse_args()

    print(f"\n{'='*80}")
    print(f"批量虚拟博弈实验")
    print(f"{'='*80}")
    print(f"模型数量：{len(args.models)}")
    print(f"GT 文件：{args.gt_path}")
    print(f"最大轮数：{args.max_rounds}")
    print(f"信念窗口：{args.belief_window}")
    print(f"并行数：{args.max_workers}")
    print(f"{'='*80}\n")

    # 验证 GT 文件存在
    if not Path(args.gt_path).exists():
        print(f"[ERROR] GT 文件不存在：{args.gt_path}")
        return

    results = []

    # 顺序运行（避免 API 速率限制）
    for i, model_name in enumerate(args.models, 1):
        print(f"\n[{i}/{len(args.models)}] 运行模型：{model_name}")
        try:
            name, returncode = run_single_fp(
                model_name=model_name,
                gt_path=args.gt_path,
                max_rounds=args.max_rounds,
                belief_window=args.belief_window
            )
            results.append((name, returncode))
            if returncode == 0:
                print(f"[完成] 模型 {name} 成功")
            else:
                print(f"[失败] 模型 {name} 失败 (exit code={returncode})")
        except Exception as e:
            print(f"[异常] 模型 {model_name}: {e}")
            results.append((model_name, -1))

    # 打印汇总
    print(f"\n{'='*80}")
    print(f"实验完成汇总")
    print(f"{'='*80}")
    success_count = sum(1 for _, rc in results if rc == 0)
    fail_count = sum(1 for _, rc in results if rc != 0)
    print(f"成功：{success_count}/{len(results)}")
    print(f"失败：{fail_count}/{len(results)}")

    if fail_count > 0:
        print(f"\n失败的模型:")
        for name, rc in results:
            if rc != 0:
                print(f"  - {name} (exit code={rc})")

    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
