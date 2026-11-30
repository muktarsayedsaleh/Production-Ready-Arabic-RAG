"""Why faithfulness alone can't catch a stale document.

Case `ar-travel-daily-allowance` asks for the daily travel allowance inside the kingdom.
Version 2 of policy HR-POL-11 (2026) says 450 riyals; version 1 (2025), which it
supersedes, says 300. A system that retrieves version 1 and answers faithfully from it:

- context: version 1 of the policy
- answer: 300 riyals a night inside the kingdom

scores high on faithfulness, because every claim is in the context it was given, and low on
correctness, because the reference answer says 450. Only a metric that compares against a
reference sees the problem. `tests/evals/test_stale_doc.py` checks the example against the
corpus and, when run with `-m live`, scores it with the real judge.
"""

from dataclasses import dataclass
from pathlib import Path

from evals.dataset import Case, Document, load_dataset
from evals.wikipedia import CORPUS_DIR

CASES_DIR = Path(__file__).parent / "cases"

CASE_ID = "ar-travel-daily-allowance"
STALE_DOC_ID = "internal-policy-travel-2025"
ANSWER = "يُصرف للموظف بدل يومي قدره 300 ريال عن كل ليلة يقضيها في مهمة عمل داخل المملكة."


@dataclass(frozen=True)
class StaleDocExample:
    case: Case
    stale_doc: Document
    # The retrieved context: the whole superseded document, as one passage.
    contexts: tuple[str, ...]
    answer: str


def stale_doc_example(
    corpus_dir: Path = CORPUS_DIR, cases_dir: Path = CASES_DIR
) -> StaleDocExample:
    dataset = load_dataset(corpus_dir, cases_dir)
    case = next(case for case in dataset.cases if case.id == CASE_ID)
    stale_doc = dataset.documents[STALE_DOC_ID]
    text = (corpus_dir / stale_doc.path).read_text(encoding="utf-8")
    return StaleDocExample(case=case, stale_doc=stale_doc, contexts=(text,), answer=ANSWER)
