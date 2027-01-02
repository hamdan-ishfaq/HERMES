"""The answer cache: no cross-conversation hits, dropped on upload, entries expire."""

import time
from contextlib import contextmanager
from unittest.mock import patch

from src.agents.graph import run_research
from src.agents.stream_research import iter_research_events
from src.rag.factory import get_retriever
from tests.fakes import offline_stack

CATS = [{"role": "user", "content": "Tell me about cats."},
        {"role": "assistant", "content": "Cats are cats."}]
DOGS = [{"role": "user", "content": "Tell me about dogs."},
        {"role": "assistant", "content": "Dogs are dogs."}]


def _echo(messages, complexity="simple"):
    """Answer with the whole prompt, so a test can see what it was built from."""
    return messages[-1]["content"]


@contextmanager
def _app(complete=_echo):
    with (
        offline_stack(),
        patch("src.agents.supervisor.get_completion", return_value="simple"),
        patch("src.agents.stream_research.classify_complexity", return_value="simple"),
        patch("src.agents.query_rewrite.get_completion", return_value="standalone question"),
        patch("src.rag.query_expand.get_completion", return_value=""),
        patch("src.agents.research.get_completion", complete),
        patch("src.agents.stream_research.get_completion_stream",
              lambda messages, **kw: iter([complete(messages)])),
    ):
        get_retriever().ingest("Animals and their habits.", {"user_id": "1"})
        yield get_retriever()


def _ask(query, messages=None, user_id="1"):
    return run_research(query, messages=messages, user_id=user_id)


def test_same_follow_up_in_another_conversation_is_not_reused():
    with _app():
        _ask("Tell me more", CATS)
        second = _ask("Tell me more", DOGS)
    assert second["cache_hit"] is False
    assert "dogs" in second["final_answer"] and "cats" not in second["final_answer"]


def test_follow_up_is_not_reused_when_streaming():
    with _app():
        list(iter_research_events("Tell me more", messages=CATS, user_id="1"))
        done = list(iter_research_events("Tell me more", messages=DOGS, user_id="1"))[-1][1]
    assert done["cache_hit"] is False and "cats" not in done["answer"]


def test_repeated_opening_question_still_hits():
    with _app():
        _ask("What do animals do?")
        assert _ask("What do animals do?")["cache_hit"] is True


def test_upload_drops_that_users_answers_only():
    with _app() as retriever:
        retriever.ingest("Animals sleep.", {"user_id": "2"})
        _ask("What do animals do?")
        _ask("What do animals do?", user_id="2")
        retriever.ingest("Animals now also swim.", {"user_id": "1"})
        after = _ask("What do animals do?")
        other = _ask("What do animals do?", user_id="2")
    assert after["cache_hit"] is False and "swim" in after["final_answer"]
    assert other["cache_hit"] is True


def test_answer_written_during_an_upload_is_not_served():
    def slow_answer(messages, complexity="simple"):
        if not uploaded:
            uploaded.append(True)
            get_retriever().ingest("Animals now also swim.", {"user_id": "1"})
        return "answer from before the upload"

    uploaded: list = []
    with _app(slow_answer):
        _ask("What do animals do?")
        assert _ask("What do animals do?")["cache_hit"] is False


def test_each_entry_expires_although_the_list_is_renewed():
    with _app() as retriever:
        cache = retriever.cache
        start = time.time()
        cache.set("old question", {"answer": "old"}, user_id="1")
        with patch("time.time", return_value=start + 23 * 3600):
            cache.set("a different newer one", {"answer": "new"}, user_id="1")
        with patch("time.time", return_value=start + 25 * 3600):
            assert cache.get("old question", user_id="1") is None
            assert cache.get("a different newer one", user_id="1")["answer"] == "new"
