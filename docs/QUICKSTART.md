# Quickstart

This public package is scoped to Scenario B, the inference-driven
privacy-externality data-market benchmark used in the KDD paper.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy configs\model_configs.example.json configs\model_configs.json
```

Edit `configs/model_configs.json` with your own API keys.

## Generate Ground Truth

```bash
python scripts/generate_sensitivity_b_gt.py --output-dir data/ground_truth/sensitivity_b
```

## Run a Small Evaluation

```bash
python run_evaluation.py --models gpt-4.1-mini --num-trials 1
```

## Run the Paper-Style Experiments

Prompt ladder:

```bash
python run_prompt_batch.py --models gpt-4.1-mini --versions b.v0 b.v1 b.v2 b.v3 b.v4 b.v5 --rounds 5 --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json
```

Sensitivity:

```bash
python run_sensitivity_b.py --models gpt-4.1-mini --prompt-version b.v4 --num-trials 3
```

Fictitious play:

```bash
python run_fp_batch.py --models gpt-4.1-mini --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json --max-rounds 50 --belief-window 10
```
