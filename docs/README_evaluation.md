# Scenario B Evaluation

The evaluator embeds LLMs as users in the same action space as the rational
solver. Each user chooses whether to share data under a personalized offer.
The evaluator settles the LLM-induced sharing set using the same mechanism
rules and compares it against solver-backed ground truth.

## Main Files

- `src/evaluators/evaluate_scenario_b.py`: evaluator, prompt construction, parsing, metrics, and plotting helpers.
- `src/evaluators/llm_client.py`: OpenAI-compatible API wrapper.
- `run_evaluation.py`: small static-game entry point.
- `run_prompt_batch.py`: prompt-ladder runner.
- `run_sensitivity_b.py`: 3x3 parameter-grid sensitivity runner.
- `run_fp_batch.py`: fictitious-play feedback runner.

## Metrics

- Sharing-set Jaccard similarity.
- Share-rate error.
- Platform-profit deviation.
- Social-welfare deviation.
- Total-leakage deviation.
- Mechanism-direction consistency under parameter perturbations.
- Fictitious-play trajectory stability.

## Configuration

Copy `configs/model_configs.example.json` to `configs/model_configs.json` and
fill in local API credentials. The real key file is intentionally excluded
from this public package.
