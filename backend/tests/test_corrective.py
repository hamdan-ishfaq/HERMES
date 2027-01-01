"""Corrective retrieval: grading, retry limit, refusal and the plain switch."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agents import corrective
from src.agents.graph import build_graph
from src.agents.research import run_retrieval
from src.agents.stream_research import iter_research_events


def _ctx(score, parent="p1", text="passage"):
    return {"context": text, "child_text": text, "score": score,
            "reranker_score": score, "parent_id": parent,
            "metadata": {"source": "doc", "page_num": 1}}


def _state(**extra):
    state = {"query": "When did it open?", "rewritten_query": "When did it open?",
             "search_query": "", "retries": 0, "verdict": "", "tool_trace": [],
             "retrieved_contexts": [], "user_id": "1"}
    state.update(extra)
    return state


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("HERMES_MULTI_QUERY", "0")
    for name in ("HERMES_CORRECTIVE", "HERMES_CRAG_LITE", "HERMES_LLM_GRADER",
                 "HERMES_MAX_RETRIES", "HERMES_GRAPH_RAG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GRADE_SCORE_THRESHOLD", "0")
    monkeypatch.setenv("HERMES_GRADE_LOW", "-2")
    monkeypatch.setenv("HERMES_GRADE_HIGH", "4")


def _names(state):
    return [step["name"] for step in state["tool_trace"]]


def test_good_passages_answer_without_any_llm_call():
    with patch("src.agents.research.hybrid_search", return_value=[_ctx(6.0)]), \
         patch("src.agents.corrective.get_completion") as llm:
        out = run_retrieval(_state())
    assert out["verdict"] == "answer"
    assert out["retries"] == 0
    assert _names(out) == ["hybrid_search", "grade_retrieval"]
    llm.assert_not_called()


def test_weak_passages_refuse_without_retry_by_default():
    search = MagicMock(return_value=[_ctx(-5.0)])
    with patch("src.agents.research.hybrid_search", search), \
         patch("src.agents.corrective.get_completion") as llm:
        out = run_retrieval(_state())
    assert out["verdict"] == "refuse"
    assert search.call_count == 1
    llm.assert_not_called()


def test_weak_then_good_retries_once_and_rescores_against_the_question(monkeypatch):
    monkeypatch.setenv("HERMES_MAX_RETRIES", "1")
    search = MagicMock(side_effect=[[_ctx(-5.0, "p1", "weak")], [_ctx(-1.0, "p2", "new")]])
    rescored = [_ctx(3.0, "p2", "new")]
    with patch("src.agents.research.hybrid_search", search), \
         patch("src.agents.corrective.get_completion", return_value="opening date"), \
         patch("src.agents.research.rerank", return_value=rescored) as rerank:
        out = run_retrieval(_state())
    assert out["verdict"] == "answer"
    assert out["retries"] == 1
    assert rerank.call_args.args[0] == "When did it open?"
    assert search.call_args_list[1].args[0] == "opening date"
    assert [c["context"] for c in out["retrieved_contexts"]] == ["new", "weak"]
    assert "rewrite_query" in _names(out)


@pytest.mark.parametrize("limit, searches", [("0", 1), ("1", 2), ("2", 3), ("9", 3)])
def test_retry_limit(monkeypatch, limit, searches):
    monkeypatch.setenv("HERMES_MAX_RETRIES", limit)
    search = MagicMock(return_value=[_ctx(-5.0)])
    rewrites = iter(["first rewording", "second rewording", "third rewording"])
    with patch("src.agents.research.hybrid_search", search), \
         patch("src.agents.corrective.get_completion", side_effect=lambda *a, **k: next(rewrites)), \
         patch("src.agents.research.rerank", side_effect=lambda q, c, top_k: c):
        out = run_retrieval(_state())
    assert out["verdict"] == "refuse"
    assert search.call_count == searches


@pytest.mark.parametrize("reply", ["When did it open?", "", "ok"])
def test_rewrite_without_new_wording_does_not_search_again(monkeypatch, reply):
    monkeypatch.setenv("HERMES_MAX_RETRIES", "1")
    search = MagicMock(return_value=[_ctx(-5.0)])
    with patch("src.agents.research.hybrid_search", search), \
         patch("src.agents.corrective.get_completion", return_value=reply):
        out = run_retrieval(_state())
    assert out["verdict"] == "refuse"
    assert search.call_count == 1


def test_empty_search_refuses_without_retry(monkeypatch):
    monkeypatch.setenv("HERMES_MAX_RETRIES", "1")
    with patch("src.agents.research.hybrid_search", return_value=[]), \
         patch("src.agents.corrective.get_completion") as llm:
        out = run_retrieval(_state())
    assert out["verdict"] == "refuse"
    llm.assert_not_called()


def test_plain_mode_neither_grades_nor_retries(monkeypatch):
    monkeypatch.setenv("HERMES_CORRECTIVE", "0")
    with patch("src.agents.research.hybrid_search", return_value=[_ctx(-1.5)]), \
         patch("src.agents.corrective.get_completion") as llm:
        out = run_retrieval(_state())
    assert out["verdict"] == "answer"
    assert _names(out) == ["hybrid_search"]
    llm.assert_not_called()


@pytest.mark.parametrize("score, reply, good, grader, calls", [
    (5.0, "no", True, "cross_encoder", 0),
    (-3.0, "yes", False, "cross_encoder", 0),
    (1.0, "Yes.", True, "llm", 1),
    (1.0, "no", False, "llm", 1),
])
def test_llm_grader_only_for_unclear_scores(monkeypatch, score, reply, good, grader, calls):
    monkeypatch.setenv("HERMES_LLM_GRADER", "1")
    with patch("src.agents.corrective.get_completion", return_value=reply) as llm:
        result = corrective.grade("q", [_ctx(score)])
    assert (result.good, result.grader, llm.call_count) == (good, grader, calls)


def test_llm_grader_failure_falls_back_to_the_score(monkeypatch):
    monkeypatch.setenv("HERMES_LLM_GRADER", "1")
    with patch("src.agents.corrective.get_completion", side_effect=RuntimeError):
        result = corrective.grade("q", [_ctx(1.0)])
    assert result.good and result.grader == "cross_encoder"


def _run_graph(search, complete):
    retriever = MagicMock()
    retriever.use_cache = False
    with patch("src.agents.research.hybrid_search", search), \
         patch("src.agents.cache_check.get_retriever", return_value=retriever), \
         patch("src.agents.research.get_retriever", return_value=retriever), \
         patch("src.agents.supervisor.get_completion", return_value="simple"), \
         patch("src.agents.corrective.get_completion", return_value="other words"), \
         patch("src.agents.research.rerank", side_effect=lambda q, c, top_k: c), \
         patch("src.agents.research.get_completion", complete):
        return build_graph().invoke(
            _state(rewritten_query="", messages=[], citations=[], cache_hit=False),
            config={"configurable": {"thread_id": "t"}},
        )


def test_graph_retries_then_refuses_without_generating(monkeypatch):
    monkeypatch.setenv("HERMES_MAX_RETRIES", "1")
    complete = MagicMock()
    search = MagicMock(return_value=[_ctx(-5.0)])
    out = _run_graph(search, complete)
    assert search.call_count == 2
    assert out["final_answer"] == "The documents do not contain the answer to this question."
    assert out["citations"] == []
    assert _names(out) == ["hybrid_search", "grade_retrieval", "rewrite_query",
                           "hybrid_search", "grade_retrieval", "refuse"]
    complete.assert_not_called()


def test_graph_answers_from_good_passages():
    out = _run_graph(MagicMock(return_value=[_ctx(6.0)]), MagicMock(return_value="In 1990."))
    assert out["final_answer"] == "In 1990."
    assert len(out["citations"]) == 1
    json.dumps(out["tool_trace"])  # the API returns the trace as JSON


def test_stream_refusal_carries_the_retry_steps(monkeypatch):
    monkeypatch.setenv("HERMES_MAX_RETRIES", "1")
    retriever = MagicMock()
    retriever.use_cache = False
    with patch("src.agents.cache_check.get_retriever", return_value=retriever), \
         patch("src.agents.stream_research.classify_complexity", return_value="simple"), \
         patch("src.agents.research.hybrid_search", return_value=[_ctx(-5.0)]), \
         patch("src.agents.corrective.get_completion", return_value="other words"), \
         patch("src.agents.research.rerank", side_effect=lambda q, c, top_k: c), \
         patch("src.agents.stream_research.get_completion_stream") as stream:
        events = list(iter_research_events("When did it open?", session_id="s"))
    done = events[-1][1]
    assert done["answer"].startswith("The documents do not contain")
    assert done["citations"] == []
    assert "rewrite_query" in [s["name"] for s in done["tool_trace"]]
    stream.assert_not_called()
