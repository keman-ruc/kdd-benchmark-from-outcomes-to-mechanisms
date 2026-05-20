# Scenario B Solver

Scenario B implements the inference-driven privacy externality data market
used as the core benchmark in the paper.

## Mechanism

Users have correlated types. When some users share data, the platform improves
posterior inference not only about those users but also about non-sharers.
This creates privacy leakage externalities and lowers marginal privacy
protection from refusing to share.

The platform posts personalized supporting prices. Users decide whether to
share. The rational baseline solves for the platform-optimal implementable
sharing set and records the prices and welfare decomposition.

## Solver File

```text
src/scenarios/scenario_b_too_much_data.py
```

Important functions:

- `build_covariance`
- `solve_stackelberg_personalized`
- `calculate_outcome`
- `calculate_outcome_with_prices`
- `save_scenario_b_ground_truth`

## Ground Truth Files

```text
data/ground_truth/sensitivity_b/
data/ground_truth/sensitivity_b_n40/
data/ground_truth/sensitivity_b_n100/
```

Each ground-truth file corresponds to one grid point in correlation strength
and privacy-preference interval.
