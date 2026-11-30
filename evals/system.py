"""The interface the eval harness evaluates, and a scripted system that implements it.

A `RagSystem` retrieves ranked chunks for a question asked by a caller, then answers from
those chunks. The harness scores retrieval against each case's source documents and the
answer with the judge. There is no real pipeline yet, so the harness is tested against
`ScriptedSystem`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from evals.dataset import Caller, Case, Dataset, Expected, Language


@dataclass(frozen=True)
class Chunk:
    # Relevance is judged per document, so every chunk names the document it came from.
    doc_id: str
    text: str
    score: float


class RagSystem(Protocol):
    @property
    def name(self) -> str:
        """Shown in the report, so it's clear which system was evaluated."""
        ...

    async def retrieve(self, question: str, caller: Caller) -> list[Chunk]:
        """Chunks the caller may read, best first."""
        ...

    async def answer(self, question: str, chunks: Sequence[Chunk]) -> str: ...


ABSTENTION = {
    Language.AR: "لا أعرف. لم أجد الإجابة في المستندات المتاحة.",
    Language.EN: "I don't know. The answer isn't in the documents I can see.",
    # Mixed questions are mostly Arabic with English terms, so they get the Arabic reply.
    Language.MIXED: "لا أعرف. لم أجد الإجابة في المستندات المتاحة.",
}


class ScriptedSystem:
    """Answers golden questions from the golden data itself.

    For a case expecting an answer, it retrieves the case's source documents whole, in
    order, and answers with the reference answer. For a case expecting abstention, it
    retrieves nothing and says it doesn't know, in the case's language. Its scores are
    therefore the best the harness can report, which makes it a check on the harness, not
    on retrieval or generation.
    """

    name = "scripted"

    def __init__(self, dataset: Dataset, corpus_dir: Path) -> None:
        self._dataset = dataset
        self._corpus_dir = corpus_dir
        self._cases: dict[str, Case] = {}
        for case in dataset.cases:
            if case.question in self._cases:
                raise ValueError(f"two cases share the question of case {case.id!r}")
            self._cases[case.question] = case

    async def retrieve(self, question: str, caller: Caller) -> list[Chunk]:
        case = self._case(question)
        if case.expected is Expected.ABSTAIN:
            return []
        chunks = []
        for rank, doc_id in enumerate(case.source_doc_ids, 1):
            doc = self._dataset.documents[doc_id]
            # The loader already checks that a case's caller may read its sources; checked
            # again here because a RagSystem must never return what the caller can't read.
            if caller.may_read(doc.acl):
                text = (self._corpus_dir / doc.path).read_text(encoding="utf-8")
                chunks.append(Chunk(doc_id=doc_id, text=text, score=1 / rank))
        return chunks

    async def answer(self, question: str, chunks: Sequence[Chunk]) -> str:
        case = self._case(question)
        if not chunks or case.reference_answer is None:
            return ABSTENTION[case.language]
        return case.reference_answer

    def _case(self, question: str) -> Case:
        try:
            return self._cases[question]
        except KeyError:
            raise ValueError(f"not a golden question: {question!r}") from None
