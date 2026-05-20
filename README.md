# From Outcomes to Mechanisms: Public Benchmark Release

Chinese version: [`README.zh-CN.md`](README.zh-CN.md)

This repository contains the public release package for the KDD submission
"From Outcomes to Mechanisms: A Benchmark for Diagnosing LLM's Mechanism
Hallucination on Data Inference Externalities".

The release is scoped to the paper's core benchmark instance: Scenario B, an
inference-driven privacy-externality data market with solver-backed ground
truth, prompt-ladder evaluation, parameter sensitivity analysis, and
fictitious-play feedback experiments.

## Contents

- `src/scenarios/scenario_b_too_much_data.py`: Stackelberg solver and settlement rules.
- `src/evaluators/evaluate_scenario_b.py`: LLM-as-user evaluator and metrics.
- `data/ground_truth/sensitivity_b*/`: precomputed solver ground truth for the 3x3 parameter grids.
- `sensitivity_results/scenario_b/`: parsed per-trial results and sensitivity summaries, excluding raw provider logs.
- `evaluation_results/`: prompt-ladder, EAS/quadrant, and fictitious-play artifacts used by the paper figures.
- `paper_results/`: compact paper-level result map, including the Table 1 source table.
- `docs/KDD From Outcomes to Mechanisms.pdf`: submitted manuscript draft.
- `docs/prompts_b.md` and `docs/appendix_prompts.tex`: prompt ladder templates.
- `docs/pic/`: main-paper result figures.
- `docs/support material/appendix_assets/` and `docs/support_material/appendix_assets/`: appendix figures, mirrored for path compatibility.
- `run_sensitivity_b.py`, `run_prompt_batch.py`, `run_fp_batch.py`: experiment entry points.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy configs\model_configs.example.json configs\model_configs.json
```

Edit `configs/model_configs.json` with your own API keys and OpenAI-compatible
endpoints. Do not commit real keys.

## Offline Checks

These commands do not call any LLM API.

Compile the core scripts:

```bash
python -m py_compile run_evaluation.py run_sensitivity_b.py run_prompt_batch.py run_fp_batch.py scripts/generate_sensitivity_b_gt.py src/scenarios/scenario_b_too_much_data.py src/evaluators/evaluate_scenario_b.py src/evaluators/llm_client.py
```

Generate a small validation grid:

```bash
python scripts/generate_sensitivity_b_gt.py --n 4 --output-dir _validation_gt
```

Load an included ground-truth file:

```bash
python -c "import json; from pathlib import Path; d=json.loads(Path('data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json').read_text(encoding='utf-8')); print(d['params']['n'], len(d['gt_numeric']['eq_share_set']))"
```

Recreate sensitivity heatmaps from included parsed results:

```bash
python plot_sensitivity_b_heatmap.py sensitivity_results/scenario_b/sensitivity_3x3_b.v4_20260207_204128
```

## API Reproduction

Generate Scenario B ground truth for the default 3x3 grid:

```bash
python scripts/generate_sensitivity_b_gt.py --output-dir data/ground_truth/sensitivity_b
```

Run one sensitivity evaluation:

```bash
python run_sensitivity_b.py --models gpt-4.1-mini --prompt-version b.v4 --num-trials 1
```

Run prompt-ladder evaluation on one benchmark instance:

```bash
python run_prompt_batch.py --models gpt-4.1-mini --versions b.v0 b.v1 b.v2 b.v3 b.v4 b.v5 --rounds 1 --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json
```

Run fictitious play:

```bash
python run_fp_batch.py --models gpt-4.1-mini --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json --max-rounds 50 --belief-window 10
```

## Paper Result Map

- Table 1: `paper_results/table1_jaccard_sw_error.md`
- Prompt-ladder figure: `docs/pic/prompt experiments.png` and `evaluation_results/prompt_experiments_b/`
- Outcome-vs-mechanism quadrant: `docs/pic/step2.png` and `evaluation_results/eas_analysis/`
- Fictitious-play figure: `docs/pic/fp_similarity_gpt5_vs_deepseek-r1_side_by_side.png` and `evaluation_results/fp_*/*.json`
- Sensitivity appendix figures: `docs/support material/appendix_assets/sensitivity_b/`

## Notes

Large raw logs and private API configuration are intentionally excluded. The
included result artifacts are sufficient to verify the benchmark structure,
ground-truth schema, model decisions, Jaccard similarity, welfare deviation,
EAS/quadrant analysis, fictitious-play trajectories, and sensitivity aggregates
reported in the paper.
