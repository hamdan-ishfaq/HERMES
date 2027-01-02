"""The evaluation must not delete or write users' documents or cached answers."""

from unittest.mock import patch

from src.evaluation import ragas_eval
from src.rag.factory import get_retriever
from tests.fakes import offline_stack


class StopBeforeJudge(Exception):
    pass


def _stored(client, collection):
    points, _ = client.scroll(collection_name=collection, limit=100, with_payload=True)
    return sorted((p.payload["user_id"], p.payload["text"]) for p in points)


def test_eval_run_leaves_user_documents_and_cache_alone(tmp_path):
    kb = tmp_path / "kb.md"
    kb.write_text("Evaluation knowledge base text.", encoding="utf-8")
    searched = []

    def fake_research(question, **kwargs):
        searched.append(get_retriever().collection_name)
        return {"final_answer": "a", "retrieved_contexts": []}

    with offline_stack() as (client, redis):
        users = get_retriever()
        users.ingest("A private contract.", {"user_id": "7", "source": "c.pdf"})
        users.cache.set("What is in it?", {"answer": "x"}, user_id="7")
        before_docs = _stored(client, "hermes_docs")
        before_cache = dict(redis.data)

        with (
            patch.object(ragas_eval, "load_kb_urls", return_value=[]),
            patch.object(ragas_eval, "load_kb_files", return_value=[str(kb)]),
            patch.object(ragas_eval, "resolve_kb_file", side_effect=lambda p: p),
            patch.object(ragas_eval, "run_research", side_effect=fake_research),
            patch.object(ragas_eval, "_build_ragas_llm"),
            patch.object(ragas_eval, "OllamaEmbeddings"),
            patch.object(ragas_eval, "LangchainEmbeddingsWrapper"),
            patch.object(ragas_eval, "evaluate", side_effect=StopBeforeJudge),
        ):
            try:
                ragas_eval.run_evaluation(n_questions=2)
            except StopBeforeJudge:
                pass

        assert _stored(client, "hermes_docs") == before_docs
        assert redis.data == before_cache
        assert searched == ["hermes_eval", "hermes_eval"]
        assert _stored(client, "hermes_eval") == [("eval", "Evaluation knowledge base text.")]
        # Requests served during and after the run still use the users' collection.
        assert get_retriever() is users
        assert get_retriever().collection_name == "hermes_docs"


def test_graph_nodes_follow_the_override():
    """The real LangGraph run must reach the evaluation collection, not the users'."""
    from src.agents.graph import run_research
    from src.rag.factory import make_eval_retriever, use_retriever

    with offline_stack():
        get_retriever().ingest("Users only: the code is 1234.", {"user_id": "eval"})
        evaluation = make_eval_retriever()
        evaluation.ingest("Evaluation copy of the text.", {"user_id": "eval"})
        with (
            patch("src.agents.supervisor.get_completion", return_value="simple"),
            patch("src.rag.query_expand.get_completion", return_value="other wording"),
            patch("src.agents.research.get_completion", return_value="answer"),
            use_retriever(evaluation),
        ):
            state = run_research("What is the code?", user_id="eval")

    assert [c["context"] for c in state["citations"]] == ["Evaluation copy of the text."]
