import asyncio
from pathlib import Path

import pytest

from evals.dataset import Caller, Case, Dataset, Document, Expected, Language, load_dataset
from evals.system import ABSTENTION, Chunk, RagSystem, ScriptedSystem
from evals.wikipedia import CORPUS_DIR

CASES_DIR = Path(__file__).parents[2] / "evals" / "cases"


def document(doc_id: str, path: str, **fields: object) -> Document:
    return Document.model_validate(
        {
            "id": doc_id,
            "title": doc_id,
            "language": "ar",
            "path": path,
            "license": "CC0-1.0",
            "version_date": "2026-01-01",
            **fields,
        }
    )


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "a.md").write_text("نص أ", encoding="utf-8")
    (tmp_path / "b.md").write_text("text b", encoding="utf-8")
    return tmp_path


@pytest.fixture
def system(corpus: Path) -> ScriptedSystem:
    documents = {
        "doc-a": document("doc-a", "a.md"),
        "doc-b": document("doc-b", "b.md", acl={"groups": ["finance"]}),
    }
    cases = [
        Case(
            id="two-docs",
            question="سؤال؟",
            language=Language.AR,
            reference_answer="جواب",
            source_doc_ids=("doc-b", "doc-a"),
            caller=Caller(groups=frozenset({"finance"})),
        ),
        Case(id="none", question="Unknown?", language=Language.EN, expected=Expected.ABSTAIN),
    ]
    return ScriptedSystem(Dataset(documents=documents, cases=cases), corpus)


def test_is_a_rag_system(system: ScriptedSystem) -> None:
    rag: RagSystem = system
    assert rag.name == "scripted"


def test_retrieves_source_documents_whole_in_order(system: ScriptedSystem) -> None:
    chunks = asyncio.run(system.retrieve("سؤال؟", Caller(groups=frozenset({"finance"}))))
    assert chunks == [Chunk("doc-b", "text b", 1.0), Chunk("doc-a", "نص أ", 0.5)]


def test_never_returns_a_document_the_caller_may_not_read(system: ScriptedSystem) -> None:
    chunks = asyncio.run(system.retrieve("سؤال؟", Caller(user="u-omar")))
    assert [chunk.doc_id for chunk in chunks] == ["doc-a"]


def test_answers_with_the_reference(system: ScriptedSystem) -> None:
    assert asyncio.run(system.answer("سؤال؟", [Chunk("doc-a", "نص أ", 1.0)])) == "جواب"


def test_abstains_in_the_case_language(system: ScriptedSystem) -> None:
    assert asyncio.run(system.retrieve("Unknown?", Caller())) == []
    assert asyncio.run(system.answer("Unknown?", [])) == ABSTENTION[Language.EN]


def test_abstains_without_chunks(system: ScriptedSystem) -> None:
    assert asyncio.run(system.answer("سؤال؟", [])) == ABSTENTION[Language.AR]


def test_rejects_unknown_questions(system: ScriptedSystem) -> None:
    with pytest.raises(ValueError, match="not a golden question"):
        asyncio.run(system.retrieve("other?", Caller()))


def test_rejects_duplicate_questions(corpus: Path) -> None:
    case = Case(id="x", question="q?", language=Language.EN, expected=Expected.ABSTAIN)
    duplicate = case.model_copy(update={"id": "y"})
    with pytest.raises(ValueError, match="share the question"):
        ScriptedSystem(Dataset(documents={}, cases=[case, duplicate]), corpus)


def test_handles_every_golden_case() -> None:
    dataset = load_dataset(CORPUS_DIR, CASES_DIR)
    system = ScriptedSystem(dataset, CORPUS_DIR)

    async def run_all() -> None:
        for case in dataset.cases:
            chunks = await system.retrieve(case.question, case.caller)
            assert [chunk.doc_id for chunk in chunks] == list(case.source_doc_ids)
            assert await system.answer(case.question, chunks)

    asyncio.run(run_all())
