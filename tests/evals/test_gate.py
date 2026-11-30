from evals.gate import GateCheck, check_gate
from evals.runner import MetricSummary


def summary(mean: float) -> MetricSummary:
    return MetricSummary(mean=mean, spread=0.0, scored=10)


def test_passes_at_or_above_the_minimum() -> None:
    checks = check_gate({"mrr": summary(0.6), "correctness": summary(0.9)}, {"mrr": 0.6})
    assert checks == [GateCheck("mrr", 0.6, 0.6)]
    assert checks[0].passed
    assert checks[0].describe() == "pass mrr: 0.600 (minimum 0.60)"


def test_fails_below_the_minimum() -> None:
    (check,) = check_gate({"correctness": summary(0.69)}, {"correctness": 0.7})
    assert not check.passed
    assert check.describe() == "FAIL correctness: 0.690 (minimum 0.70)"


def test_fails_when_a_gated_metric_has_no_scores() -> None:
    (check,) = check_gate({}, {"faithfulness": 0.8})
    assert check == GateCheck("faithfulness", 0.8, None)
    assert not check.passed
    assert check.describe() == "FAIL faithfulness: no scores (minimum 0.80)"


def test_zero_minimum_turns_the_check_off() -> None:
    assert check_gate({}, {"precision@k": 0.0}) == []
