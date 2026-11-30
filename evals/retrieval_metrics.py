"""Retrieval metrics for one case, judged at document level.

Each function takes the ranked document ids of the retrieved chunks, best first, and the
case's relevant document ids (`source_doc_ids`). A document can appear more than once in
the ranking when several of its chunks are retrieved.

- `recall_at_k`: the share of relevant documents with at least one chunk in the top k.
  Duplicate chunks of a document don't count twice.
- `precision_at_k`: the share of the top k chunks that come from a relevant document.
  It is over chunks, not documents, because chunks are what reaches the prompt. The
  denominator is k even when fewer than k chunks were retrieved, as is standard.
- `reciprocal_rank`: 1 / the rank of the first chunk from a relevant document, 0 if none.
  MRR is its mean over cases, computed by the runner.

Cases with no relevant documents (abstentions) have no retrieval score; passing one raises
ValueError so it can't be averaged in as a silent zero.
"""

from collections.abc import Collection, Sequence


def _check(relevant: Collection[str], k: int | None = None) -> None:
    if not relevant:
        raise ValueError("retrieval metrics need at least one relevant document")
    if k is not None and k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def recall_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float:
    _check(relevant, k)
    found = set(retrieved[:k]) & set(relevant)
    return len(found) / len(set(relevant))


def precision_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float:
    _check(relevant, k)
    wanted = set(relevant)
    return sum(doc_id in wanted for doc_id in retrieved[:k]) / k


def reciprocal_rank(retrieved: Sequence[str], relevant: Collection[str]) -> float:
    _check(relevant)
    wanted = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in wanted:
            return 1 / rank
    return 0.0
