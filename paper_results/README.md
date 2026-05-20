# Paper Result Artifacts

This directory maps paper-level claims to compact, machine-readable artifacts.

## Table 1

- `table1_jaccard_sw_error.md`: Jaccard similarity and social-welfare relative error table for the 12-model comparison.

## Figure: Prompt Ladder

Source files:

- `../evaluation_results/prompt_experiments_b/b_v*.json`
- `../evaluation_results/prompt_experiments_b/summary_*.json`

Rendered figures are also mirrored under:

- `../docs/pic/prompt experiments.png`
- `../evaluation_results/prompt_experiments_b/*.png`

## Figure: Outcome Alignment vs Mechanism Consistency

Source files:

- `../evaluation_results/eas_analysis/quadrant_analysis_points.json`
- `../evaluation_results/eas_analysis/model_source_audit.csv`
- `../evaluation_results/eas_analysis/eas_analysis_*.json`

Rendered figure:

- `../docs/pic/step2.png`

## Figure: Fictitious Play

Source files:

- `../evaluation_results/fp_gpt-5/eval_20260204_011138.json`
- `../evaluation_results/fp_deepseek-r1/eval_20260205_012648.json`

Rendered figure:

- `../docs/pic/fp_similarity_gpt5_vs_deepseek-r1_side_by_side.png`

## Sensitivity Appendix

The parsed per-trial result JSON files and summaries are in:

- `../sensitivity_results/scenario_b/`

Raw provider request/response logs are intentionally excluded.
