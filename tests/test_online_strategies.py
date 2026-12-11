"""Confidence interval behavior for algebraic metrics, without an experiment."""

import math

import pytest

from rapidfireai.evals.metrics.online_strategies import (
    NormalApproximationStrategy,
    WilsonApproximationStrategy,
)


@pytest.mark.parametrize(
    ("estimate", "bound"),
    [(math.nextafter(0.0, -1.0), 0.0), (math.nextafter(1.0, 2.0), 1.0)],
)
@pytest.mark.parametrize("use_fpc", [False, True])
def test_wilson_drift_uses_same_boundary_as_exact_estimate(estimate, bound, use_fpc):
    strategy = WilsonApproximationStrategy(use_fpc=use_fpc)
    strategy.total_population_size = 36
    metric = {"value": estimate, "is_algebraic": True, "value_range": (0, 1)}
    result = strategy.add_confidence_interval_info({"precision": metric}, sample_size=36)
    exact = strategy.get_confidence_interval_algebraic(bound, 36, value_range=(0, 1))

    summary = result["precision"]
    assert (summary["value"], summary["lower_bound"], summary["upper_bound"]) == exact


def test_wilson_keeps_a_non_degenerate_interval_for_interior_proportion():
    estimate, lower, upper = WilsonApproximationStrategy().get_confidence_interval_algebraic(
        0.25, 36, value_range=(0, 1)
    )
    assert estimate == 0.25
    assert 0 < lower < estimate < upper < 1


def test_wilson_delegates_nonproportion_to_normal_strategy():
    result = WilsonApproximationStrategy().get_confidence_interval_algebraic(15.0, 36, value_range=(10.0, 20.0))
    expected = NormalApproximationStrategy().get_confidence_interval_algebraic(15.0, 36, value_range=(10.0, 20.0))
    assert result == expected
