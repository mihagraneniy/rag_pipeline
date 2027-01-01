"""Полный цикл ответа: порог, ссылки, отказ. Поиск и модель подставные."""

import asyncio
from contextlib import nullcontext

import pytest

from src import cli
from src.api import router as api
from src.api.schemas import AskRequest
from src.core.config import settings
from src.evaluation.demo import demo_report
from src.evaluation.retrieval import evaluate, load_questions
from src.service.rag.loader import iter_document_paths
from src.service.rag.pipeline import RAGPipeline, check_citations, is_refusal
from src.service.rag.prompts import NO_ANSWER
from src.service.rag.schemas import RetrievedChunk


def make_chunk(number: int, score: float = 0.9, text: str = "Цена 100 руб.") -> RetrievedChunk:
    return RetrievedChunk(
        document_id=f"{number}.txt",
        source_name=f"{number}.txt",
        chunk_id=0,
        text=text,
        score=score,
    )


class FakeChunker:
    def count_tokens(self, text: str) -> int:
        return len(text)


class FakeRetriever:
    chunker = FakeChunker()

    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=8, document_id=None, alpha=None):
        return self.chunks[:top_k]


class FakeLLM:
    def __init__(self, answer: str):
        self.answer = answer
        self.calls: list[tuple[str, str | None]] = []
        self.providers = {"local": type("Client", (), {"model": "fake.gguf"})}

    async def close(self):
        pass

    async def generate(self, prompt, system=None, provider=None):
        self.calls.append((prompt, system))
        return {"response": self.answer, "model": "fake", "tokens_used": 7}


@pytest.fixture(autouse=True)
def fixed_settings(monkeypatch):
    monkeypatch.setattr(settings, "min_relevance", 0.8)
    monkeypatch.setattr(settings, "max_context_tokens", 1000)
    monkeypatch.setattr(settings, "llm_provider", "local")


def ask(chunks, answer: str = "Цена 100 руб. [1]"):
    llm = FakeLLM(answer)
    return asyncio.run(RAGPipeline(FakeRetriever(chunks), llm).ask("Какая цена?")), llm


@pytest.mark.parametrize("chunks", [[], [make_chunk(1, score=0.79)]])
def test_weak_context_is_refused_without_llm(chunks) -> None:
    result, llm = ask(chunks)
    assert (result.answer, result.grounded, result.reason) == (NO_ANSWER, False, "weak_context")
    assert result.sources == []
    assert llm.calls == []


def test_threshold_uses_best_chunk_not_first() -> None:
    # Гибридный поиск может поставить первым чанк, найденный по словам
    result, _ = ask([make_chunk(1, score=0.7), make_chunk(2, score=0.9)])
    assert result.grounded


def test_answer_marks_cited_sources() -> None:
    result, llm = ask([make_chunk(1), make_chunk(2)], "Цена 100 руб. [2]")
    assert result.grounded and result.reason is None
    assert [(s.number, s.cited) for s in result.sources] == [(1, False), (2, True)]
    prompt, system = llm.calls[0]
    assert "[2] Документ: 2.txt\nЦена 100 руб." in prompt
    assert NO_ANSWER in system


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (NO_ANSWER, "not_in_documents"),
        (NO_ANSWER.rstrip(".") + " [1]", "not_in_documents"),
        ("", "not_in_documents"),
        ("Цена 100 руб.", "no_citations"),
        # Фрагмент был один, остальные номера модель выдумала
        ("Цена 100 руб. [9]", "invalid_citations"),
        ("Цена 100 руб. [1][9]", "invalid_citations"),
        ("Цена 100 руб. [1, 9]", "invalid_citations"),
        ("Цена 100 руб. [1-9]", "invalid_citations"),
        ("Цена 100 руб. [1]. Срок 5 дней [Фрагмент 9].", "invalid_citations"),
        ("Цена 100 руб. [0]", "invalid_citations"),
    ],
)
def test_answer_without_support_is_not_grounded(answer, reason) -> None:
    result, _ = ask([make_chunk(1)], answer)
    assert (result.answer, result.grounded, result.reason) == (NO_ANSWER, False, reason)
    assert not any(source.cited for source in result.sources)


def test_check_citations() -> None:
    text = "а [1], б [2, 3] и [4][5], в [6–8], пункт 3.1 [x]"
    assert check_citations(text, 8) == ({1, 2, 3, 4, 5, 6, 7, 8}, set())
    assert check_citations(text, 7) == ({1, 2, 3, 4, 5}, {8})
    assert check_citations("[3-1]", 3) == (set(), {1, 3})


def test_citation_of_trimmed_chunk_is_invalid(monkeypatch) -> None:
    # Нашлось два фрагмента, но в контекст модели поместился только первый
    monkeypatch.setattr(settings, "max_context_tokens", 15)
    result, _ = ask([make_chunk(n, text="х" * 10) for n in (1, 2)], "Цена 100 руб. [1][2]")
    assert (result.answer, result.reason) == (NO_ANSWER, "invalid_citations")


def test_refusal() -> None:
    assert not is_refusal("Цена 100 руб. [1]")


def test_context_is_limited(monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_context_tokens", 25)
    result, _ = ask([make_chunk(n, text="х" * 10) for n in range(1, 6)])
    assert len(result.sources) == 2


def test_api_returns_answer_with_sources(monkeypatch) -> None:
    fake = RAGPipeline(FakeRetriever([make_chunk(1)]), FakeLLM("Цена 100 руб. [1]"))
    monkeypatch.setattr(api, "pipeline", fake)
    response = asyncio.run(api.ask_question(AskRequest(query="Какая цена?")))
    assert response.grounded and response.model_used == "fake"
    assert response.sources[0].source_name == "1.txt" and response.sources[0].cited


@pytest.mark.parametrize("answer", ["Цена 100 руб.", "Цена 100 руб. [9]", "Цена 100 руб. [1][9]"])
def test_api_and_cli_hide_unsupported_answer(monkeypatch, capsys, answer) -> None:
    fake = RAGPipeline(FakeRetriever([make_chunk(1)]), FakeLLM(answer))
    monkeypatch.setattr(api, "pipeline", fake)
    response = asyncio.run(api.ask_question(AskRequest(query="Какая цена?")))
    assert (response.answer, response.grounded) == (NO_ANSWER, False)

    monkeypatch.setattr(cli, "open_pipeline", lambda: nullcontext(fake))
    assert cli.cmd_ask("Какая цена?", None, no_context=False) == 0
    printed = capsys.readouterr().out
    assert NO_ANSWER in printed and "100 руб." not in printed


def test_questions_match_knowledge_base_and_docs() -> None:
    questions = load_questions()
    names = {path.name for path in iter_document_paths(settings.knowledge_base_dir)}
    assert {name for q in questions for name in q.documents} <= names
    assert sum(q.expected is not None for q in questions) >= 5
    assert sum(q.expected is None for q in questions) >= 3

    docs = (settings.knowledge_base_dir.parent / "docs/demo_questions.md").read_text("utf-8")
    assert [q.question for q in questions if q.question not in docs] == []


def test_evaluate_counts_recall_and_threshold_errors() -> None:
    questions = load_questions()[:1] + [q for q in load_questions() if q.off_topic][:1]
    name = questions[0].documents[0]
    found = [make_chunk(1), make_chunk(2).model_copy(update={"source_name": name})]
    report = evaluate(FakeRetriever(found), questions, verbose=False)
    assert (report.recall, report.mrr) == (1.0, 0.5)
    assert report.lost == []
    assert report.passed == [questions[1].question]


def test_demo_report_shows_answers_with_and_without_search() -> None:
    async def collect() -> str:
        pipeline = RAGPipeline(FakeRetriever([make_chunk(1)]), FakeLLM("Цена 100 руб. [1]"))
        return "\n".join([part async for part in demo_report(pipeline, load_questions()[:1])])

    report = asyncio.run(collect())
    assert "fake.gguf" in report
    assert "- [1] `1.txt`, чанк 0" in report
    assert "Та же модель без поиска" in report
