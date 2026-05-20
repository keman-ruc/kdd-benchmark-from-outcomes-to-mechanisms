"""Scenario B solver utilities for the public benchmark release."""

from .scenario_b_too_much_data import (
    OutcomeForS,
    ScenarioBParams,
    calculate_outcome,
    calculate_outcome_with_prices,
    compute_posterior_covariance,
    generate_instance,
    solve_for_S,
    solve_for_S_with_prices,
    solve_scenario_b,
    solve_stackelberg_personalized,
)

__all__ = [
    "OutcomeForS",
    "ScenarioBParams",
    "calculate_outcome",
    "calculate_outcome_with_prices",
    "compute_posterior_covariance",
    "generate_instance",
    "solve_for_S",
    "solve_for_S_with_prices",
    "solve_scenario_b",
    "solve_stackelberg_personalized",
]
