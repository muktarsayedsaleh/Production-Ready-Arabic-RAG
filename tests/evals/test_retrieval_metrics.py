from collections.abc import Callable

import pytest

from evals.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank

# Ranked document ids of retrieved chunks; "a" has two chunks.
RANKING = ["x", "a", "y", "a", "b", "z"]
RELEVANT = {"a", "b", "c"}


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, 0 / 3),  # x
        (2, 1 / 3),  # x a
        (4, 1 / 3),  # the second chunk of a doesn't count again
        (5, 2 / 3),  # a and b; c is never retrieved
        (100, 2 / 3),  # k past the end of the ranking
    ],
)
def test_recall_at_k(k: int, expected: float) -> None:
    assert recall_at_k(RANKING, RELEVANT, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, 0 / 1),  # x
        (2, 1 / 2),  # x a
        (4, 2 / 4),  # x a y a: both chunks of a count
        (5, 3 / 5),  # + b
        (10, 3 / 10),  # only 6 retrieved, denominator stays k
    ],
)
def test_precision_at_k(k: int, expected: float) -> None:
    assert precision_at_k(RANKING, RELEVANT, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("ranking", "expected"),
    [
        (["a"], 1.0),
        (RANKING, 1 / 2),
        (["x", "y", "z", "b"], 1 / 4),
        (["x", "y"], 0.0),
        ([], 0.0),
    ],
)
def test_reciprocal_rank(ranking: list[str], expected: float) -> None:
    assert reciprocal_rank(ranking, RELEVANT) == pytest.approx(expected)


def test_perfect_retrieval_scores_one() -> None:
    ranking = ["a", "b", "c"]
    assert recall_at_k(ranking, RELEVANT, 3) == 1.0
    assert precision_at_k(ranking, RELEVANT, 3) == 1.0
    assert reciprocal_rank(ranking, RELEVANT) == 1.0


def test_relevant_ids_as_a_list_with_duplicates() -> None:
    assert recall_at_k(["a"], ["a", "a", "b"], 1) == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    "call",
    [
        lambda: recall_at_k(["a"], set(), 5),
        lambda: precision_at_k(["a"], [], 5),
        lambda: reciprocal_rank(["a"], ()),
    ],
)
def test_cases_without_relevant_documents_are_rejected(call: Callable[[], float]) -> None:
    with pytest.raises(ValueError, match="relevant document"):
        call()


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k: int) -> None:
    with pytest.raises(ValueError, match="k must be"):
        recall_at_k(["a"], RELEVANT, k)
    with pytest.raises(ValueError, match="k must be"):
        precision_at_k(["a"], RELEVANT, k)
