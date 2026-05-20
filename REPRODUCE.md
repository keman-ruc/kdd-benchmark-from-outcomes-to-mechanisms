# Reproduction Guide

## 1. Generate Ground Truth

```bash
python scripts/generate_sensitivity_b_gt.py --output-dir data/ground_truth/sensitivity_b
```

The solver enumerates feasible sharing sets for small instances and records
supporting prices, platform profit, welfare, total leakage, and mechanism
diagnostics.

## 2. Prompt Ladder

```bash
python run_prompt_batch.py --models gpt-4.1-mini --versions b.v0 b.v1 b.v2 b.v3 b.v4 b.v5 --rounds 5 --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json
```

## 3. Sensitivity Analysis

```bash
python run_sensitivity_b.py --models gpt-4.1-mini --prompt-version b.v4 --num-trials 3
```

## 4. Fictitious Play

```bash
python run_fp_batch.py --models gpt-4.1-mini --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json --max-rounds 50 --belief-window 10
```

## 5. Aggregate and Plot

```bash
python compare_models_sensitivity.py
python plot_sensitivity_b_heatmap.py
python plot_quadrant_analysis.py
```

Exact LLM outputs can vary when providers change model snapshots. The included
summary JSON files preserve the result artifacts used for paper auditing.
