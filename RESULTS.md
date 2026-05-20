# Result Artifact Map

Use these files to connect the public package to the paper results.

- Main one-shot and sensitivity summaries:
  `sensitivity_results/scenario_b/summary_all_results*.json`
- Per-run sensitivity configs and summaries:
  `sensitivity_results/scenario_b/sensitivity_3x3_b.*/experiment_config.json`
  and `summary_all_results.json`
- DeepSeek-family baseline summaries:
  `sensitivity_results/scenario_b/baseline_deepseek_model_summaries/`
- Sensitivity appendix figures:
  `docs/support_material/appendix_assets/sensitivity_b/`
- Fictitious-play appendix figures:
  `docs/support_material/appendix_assets/fp_b/`

Primary metrics:

- Jaccard similarity between LLM and rational equilibrium sharing sets.
- Relative or absolute social-welfare deviation.
- Profit and leakage deviations.
- Directional consistency under parameter perturbations.
- Fictitious-play trajectory similarity and stability.
