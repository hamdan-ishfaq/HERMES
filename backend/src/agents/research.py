"""
Research agent — retrieves, grades and retries, then drafts an answer.

What this file does:
    Holds the corrective retrieval nodes (retrieve, grade, rewrite_retry,
    refuse) and the generation node, which builds citations, calls an LLM with
    the graded context and optionally caches the result for simple queries.

Where it sits in the HERMES pipeline:
    Central RAG + generation step after the supervisor. For ``simple``
    queries this node is the last step; for ``multi_hop`` / ``synthesis`` it
    passes a draft to ``synthesis_agent``.

What this calls:
    - ``src.rag.factory.get_retriever`` — hybrid search + reranking
    - ``src.rag.query_expand`` — multi-query paraphrase retrieval
    - ``src.rag.context_pack`` — dedup + top-N cap before generation
    - ``src.llm.providers.get_completion`` — draft answer generation
"""

import os

from src.agents.cache_check import may_cache
from src.agents.state import ResearchState, Citation
from src.rag.factory import get_retriever
from src.rag.context_pack import pack_contexts
from src.agents.corrective import (
    corrective_enabled,
    grade,
    max_retries,
    rewrite_query,
    score_of,
)
from src.rag.reranker import rerank
from src.rag.query_expand import expand_queries, merge_contexts_by_parent
from src.llm.providers import get_completion, model_map, resolve_complexity
from src.tools.hybrid_search import hybrid_search
from src.tools.graph_search import graph_search
from src.rag.graph_index import graph_enabled

NO_CONTEXT_MSG = "The documents do not contain the answer to this question."


def _min_rerank_score() -> float:
    return float(os.getenv("MIN_RERANK_SCORE", "0.0"))


_SOFT_EMPTY_FLOOR = -2.0
_RETRIEVAL_TOP_K = 10


def _filter_by_rerank(contexts: list[dict]) -> list[dict]:
    """
    Hard threshold with soft floor: never return empty if top hit >= -2.0.

    In corrective mode the best passage is always kept, because the grader
    (not this filter) decides whether the evidence is good enough.
    """
    threshold = _min_rerank_score()
    filtered = [c for c in contexts if score_of(c) >= threshold]
    if filtered:
        return filtered
    if not contexts:
        return []
    top = max(contexts, key=score_of)
    if corrective_enabled() or score_of(top) >= _SOFT_EMPTY_FLOOR:
        return [top]
    return []


def _retrieve_contexts(
    search_q: str,
    user_id: str | None,
    tool_trace: list[dict],
) -> list[dict]:
    """Run multi-query or single hybrid_search; filter and pack contexts."""
    queries = expand_queries(search_q)
    if len(queries) == 1:
        raw = hybrid_search(search_q, top_k=_RETRIEVAL_TOP_K, user_id=user_id)
        tool_trace.append({
            "name": "hybrid_search",
            "args": {
                "query": search_q,
                "top_k": _RETRIEVAL_TOP_K,
                "user_id": user_id,
            },
            "ok": True,
            "summary": f"{len(raw)} contexts",
        })
        if graph_enabled():
            graph_hits = graph_search(search_q, user_id=user_id)
            if graph_hits:
                tool_trace.append({
                    "name": "graph_search",
                    "args": {"query": search_q, "user_id": user_id},
                    "ok": True,
                    "summary": f"{len(graph_hits)} graph contexts",
                })
                raw = merge_contexts_by_parent([raw, graph_hits])
    else:
        per_query: list[list[dict]] = []
        for q in queries:
            hits = hybrid_search(q, top_k=_RETRIEVAL_TOP_K, user_id=user_id)
            per_query.append(hits)
            tool_trace.append({
                "name": "hybrid_search",
                "args": {
                    "query": q,
                    "top_k": _RETRIEVAL_TOP_K,
                    "user_id": user_id,
                },
                "ok": True,
                "summary": f"{len(hits)} contexts (multi-query)",
            })
        raw = merge_contexts_by_parent(per_query)

    if graph_enabled():
        graph_hits = graph_search(search_q, user_id=user_id)
        if graph_hits:
            tool_trace.append({
                "name": "graph_search",
                "args": {"query": search_q, "user_id": user_id},
                "ok": True,
                "summary": f"{len(graph_hits)} graph contexts",
            })
            raw = merge_contexts_by_parent([raw, graph_hits])

    filtered = _filter_by_rerank(raw)
    return pack_contexts(filtered)


def _rescore(question: str, contexts: list[dict]) -> list[dict]:
    """Score passages found by a rewritten query against the real question."""
    return rerank(question, [dict(c) for c in contexts], top_k=len(contexts))


def _question_of(state: ResearchState) -> str:
    """The standalone question (follow-ups already resolved)."""
    return state.get("rewritten_query") or state["query"]


def _step(name: str, args: dict, summary: str) -> dict:
    return {"name": name, "args": args, "ok": True, "summary": summary}


def retrieve_node(state: ResearchState) -> ResearchState:
    """Search once; on a retry, add the new passages to the earlier ones."""
    question = _question_of(state)
    search_q = state.get("search_query") or question
    tool_trace = list(state.get("tool_trace") or [])
    contexts = _retrieve_contexts(search_q, state.get("user_id"), tool_trace)

    if state.get("retries"):
        # A rewrite can drift, so every new passage must match the real question.
        if contexts:
            contexts = _rescore(question, contexts)
        merged = merge_contexts_by_parent(
            [state.get("retrieved_contexts") or [], contexts]
        )
        contexts = pack_contexts(merged)

    return {**state, "retrieved_contexts": contexts, "tool_trace": tool_trace}


def grade_node(state: ResearchState) -> ResearchState:
    """Set ``verdict`` to answer, retry or refuse."""
    contexts = state.get("retrieved_contexts") or []
    if not corrective_enabled():
        return {**state, "verdict": "answer" if contexts else "refuse"}

    result = grade(_question_of(state), contexts)
    if result.good:
        verdict = "answer"
    elif contexts and state.get("retries", 0) < max_retries():
        verdict = "retry"
    else:
        verdict = "refuse"

    label = "good" if result.good else "weak"
    trace = list(state.get("tool_trace") or [])
    trace.append(
        _step(
            "grade_retrieval",
            {"grader": result.grader, "score": result.score},
            f"{label}: {result.reason}",
        )
    )
    return {**state, "verdict": verdict, "tool_trace": trace}


def rewrite_retry_node(state: ResearchState) -> ResearchState:
    """Reword the search after a weak grade."""
    question = _question_of(state)
    previous = state.get("search_query") or question
    rewritten = rewrite_query(question, previous)
    attempt = state.get("retries", 0) + 1
    trace = list(state.get("tool_trace") or [])

    if rewritten is None:
        trace.append(_step("rewrite_query", {}, "no new wording found, so no retry"))
        return {**state, "verdict": "refuse", "tool_trace": trace}

    trace.append(
        _step(
            "rewrite_query",
            {"query": rewritten},
            f"retry {attempt}/{max_retries()}: searching again for '{rewritten}'",
        )
    )
    return {
        **state,
        "search_query": rewritten,
        "retries": attempt,
        "verdict": "retry",
        "tool_trace": trace,
    }


def refuse_node(state: ResearchState) -> ResearchState:
    """Say plainly that the documents do not hold the answer. No LLM call."""
    trace = list(state.get("tool_trace") or [])
    if corrective_enabled():
        trace.append(_step("refuse", {}, "no good evidence, so no answer is generated"))
    return {
        **state,
        "retrieved_contexts": [],
        "draft_answer": NO_CONTEXT_MSG,
        "final_answer": NO_CONTEXT_MSG,
        "citations": [],
        "tool_trace": trace,
        "next_agent": "END",
        "error": "no_context",
    }


def run_retrieval(state: ResearchState) -> ResearchState:
    """
    The retrieve -> grade -> rewrite loop without LangGraph.

    Used by streaming and MCP; ``graph.py`` wires the same nodes and routes.
    """
    state = grade_node(retrieve_node(state))
    while state["verdict"] == "retry":
        state = rewrite_retry_node(state)
        if state["verdict"] != "retry":
            break
        state = grade_node(retrieve_node(state))
    return state


def research_node(state: ResearchState) -> ResearchState:
    """
    LangGraph node — generate a draft from graded passages.

    Inside the graph the passages are already graded; a direct call runs the
    retrieval loop first.
    """
    if not state.get("verdict"):
        print(f"\n[Research] Retrieving for: {state['query'][:60]}...")
        state = run_retrieval(state)
    if state["verdict"] != "answer":
        return refuse_node(state)

    retriever = get_retriever()
    user_id = state.get("user_id")
    contexts = state["retrieved_contexts"]
    tool_trace = state.get("tool_trace") or []

    citations: list[Citation] = [
        {
            "source": c["metadata"].get("source", "unknown"),
            "title": c["metadata"].get("title"),
            "url": c["metadata"].get("url"),
            "page_num": c["metadata"].get("page_num"),
            "timestamp": c["metadata"].get("timestamp"),
            "context": c["context"],
            "score": c.get("reranker_score", c.get("score", 0)),
        }
        for c in contexts
    ]

    context_str = "\n\n---\n\n".join([
        f"[Source: {c['source']} | Score: {c['score']:.2f}]\n{c['context']}"
        for c in citations
    ])

    history_msgs = state.get("messages", [])
    history_str = ""
    past_msgs = [
        m for m in history_msgs
        if (getattr(m, "content", m.get("content", "") if isinstance(m, dict) else "")
            != state["query"])
    ][-4:]

    if past_msgs:
        history_str = "Previous Conversation:\n"
        for m in past_msgs:
            role = getattr(
                m, "type", m.get("role", "User") if isinstance(m, dict) else "User"
            ).capitalize()
            content = getattr(
                m, "content", m.get("content", "") if isinstance(m, dict) else ""
            )
            history_str += f"{role}: {content}\n"
        history_str += "\n"

    complexity_to_model = {
        "simple": "simple",
        "multi_hop": "complex",
        "synthesis": "complex",
    }
    model_complexity = complexity_to_model.get(state["query_complexity"], "simple")
    resolved = resolve_complexity(model_complexity)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a research assistant. Answer the question using ONLY the "
                "provided context. If the context is empty or irrelevant, say you "
                "found no relevant information. Never invent URLs, titles, or sources "
                "that are not in the context. "
                "Start with a direct one-sentence answer, then add supporting detail. "
                "CRITICAL: Do NOT mention filenames, URLs, page numbers, or relevance "
                "scores in your text response. Do not use brackets like [Source: X] or "
                "citations like [1]. Just write a clean, fluid answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{history_str}Context:\n{context_str}\n\n"
                f"Question: {state['query']}\n\n"
                "Answer in the first sentence directly, then explain:"
            ),
        },
    ]

    draft = get_completion(messages, complexity=resolved)
    model_used = model_map()[resolved]

    print(f"[Research] Generated draft ({len(draft)} chars) using {model_used}")

    next_agent = (
        "synthesis_agent"
        if state["query_complexity"] in ("multi_hop", "synthesis")
        else "END"
    )

    if retriever.use_cache and may_cache(state) and next_agent == "END":
        retriever.cache.set(
            state["query"],
            {"contexts": contexts, "answer": draft, "citations": citations},
            user_id=user_id,
            version=state.get("cache_version"),
        )

    return {
        **state,
        "retrieved_contexts": contexts,
        "citations": citations,
        "draft_answer": draft,
        "final_answer": draft,
        "model_used": model_used,
        "next_agent": next_agent,
        "cache_hit": False,
        "tool_trace": tool_trace,
    }
