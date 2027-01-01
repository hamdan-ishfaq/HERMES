"""
Run plain and corrective RAG over the question set.

    python eval/crag/run_eval.py index
    python eval/crag/run_eval.py retrieve --split tune --arm probe
    python eval/crag/run_eval.py retrieve --split heldout --arm plain
    python eval/crag/run_eval.py generate --arm plain

Needs Ollama with ``nomic-embed-text`` and the model in ``OLLAMA_MODEL_SIMPLE``.
Qdrant runs embedded on disk (``QDRANT_PATH``), so no server is needed.
Every question is one line in ``results/*.jsonl``; a stopped run continues
where it left off. ``--seconds`` ends a run early to free the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))

MODEL = os.environ.setdefault("OLLAMA_MODEL_SIMPLE", "ollama/llama3.2:3b")
os.environ.setdefault("OLLAMA_MODEL_CLASSIFY", MODEL)
os.environ.setdefault("OLLAMA_MODEL_COMPLEX", MODEL)
os.environ.setdefault(
    "QDRANT_PATH", str(Path.home() / ".cache" / "hermes-crag-qdrant")
)
os.environ["HERMES_MULTI_QUERY"] = "0"  # same single query in every arm
os.environ["HERMES_GRAPH_RAG"] = "0"
os.environ["CONTEXT_PACK_TOP_K"] = "3"
os.environ.setdefault("OMP_NUM_THREADS", "8")  # same CPU budget in every arm

# arm -> environment
ARMS = {
    # textbook RAG: the passages reach the LLM whatever their score
    "nofilter": {"HERMES_CORRECTIVE": "0", "MIN_RERANK_SCORE": "-1000"},
    "plain": {"HERMES_CORRECTIVE": "0"},
    "score": {"HERMES_CORRECTIVE": "1", "HERMES_LLM_GRADER": "0",
              "HERMES_MAX_RETRIES": "1"},
    "llm": {"HERMES_CORRECTIVE": "1", "HERMES_LLM_GRADER": "1",
            "HERMES_MAX_RETRIES": "1"},
    # Records the first search's best score, for calibrating thresholds.
    "probe": {"HERMES_CORRECTIVE": "1", "HERMES_LLM_GRADER": "0",
              "HERMES_MAX_RETRIES": "0", "GRADE_SCORE_THRESHOLD": "-1000"},
}
GEN_PER_CATEGORY = 24
GEN_MAX_TOKENS = 100


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def questions(split: str) -> list[dict]:
    items = [q for q in read(HERE / "questions.jsonl") if q["split"] == split]
    random.Random(1).shuffle(items)
    return items


def sample_for_generation() -> list[dict]:
    rng = random.Random(3)
    items = questions("heldout")
    out = []
    for category in sorted({q["category"] for q in items}):
        pool = sorted((q for q in items if q["category"] == category),
                      key=lambda q: q["id"])
        out += rng.sample(pool, GEN_PER_CATEGORY)
    rng.shuffle(out)
    return out


def index() -> None:
    from src.rag.factory import get_retriever

    retriever = get_retriever(use_cache=False)
    done_path = Path(os.environ["QDRANT_PATH"]) / "indexed.txt"
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()
    corpus = read(HERE / "corpus.jsonl")
    with open(done_path, "a") as log:
        for n, doc in enumerate(corpus):
            if doc["id"] in done:
                continue
            retriever.ingest(
                f"{doc['title'].replace('_', ' ')}. {doc['text']}",
                {"source": doc["title"], "doc_id": doc["id"], "user_id": "eval"},
            )
            log.write(doc["id"] + "\n")
            log.flush()
            if n % 100 == 0:
                print(f"indexed {n}/{len(corpus)}", file=sys.stderr, flush=True)
    print("index complete", file=sys.stderr)


def retrieve_one(item: dict):
    """One pass of the app's retrieval loop. Returns (state, record)."""
    from src.agents import corrective
    from src.agents.research import run_retrieval

    calls = {"n": 0}
    original = corrective.get_completion

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    corrective.get_completion = counted
    state = {"query": item["question"], "rewritten_query": item["question"],
             "query_complexity": "simple", "search_query": "", "retries": 0,
             "verdict": "", "tool_trace": [], "retrieved_contexts": [],
             "user_id": "eval", "messages": []}
    try:
        started = time.perf_counter()
        state = run_retrieval(state)
        seconds = time.perf_counter() - started
    finally:
        corrective.get_completion = original

    contexts = state["retrieved_contexts"] if state["verdict"] == "answer" else []
    found = {c["metadata"].get("doc_id") for c in state["retrieved_contexts"]}
    gold = item["gold"]
    grades = [s for s in state["tool_trace"] if s["name"] == "grade_retrieval"]
    record = {
        "id": item["id"], "category": item["category"],
        "answered": state["verdict"] == "answer",
        "recall": len(found & set(gold)) / len(gold) if gold else None,
        "complete": set(gold) <= found if gold else None,
        "n_passages": len(contexts), "retries": state["retries"],
        "llm_calls": calls["n"], "seconds": round(seconds, 3),
        "first_score": grades[0]["args"]["score"] if grades else None,
        "trace": [s["summary"] for s in state["tool_trace"]
                  if s["name"] in ("grade_retrieval", "rewrite_query")],
    }
    return state, record


def generator(cache_path: Path):
    """The app's generation call, capped and repeatable; identical prompts run once."""
    import litellm

    from src.agents import research

    cache = {r["key"]: r for r in read(cache_path)}
    used: dict = {}

    def complete(messages, complexity="simple"):
        key = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        if key not in cache:
            started = time.perf_counter()
            response = litellm.completion(
                model=MODEL, messages=messages, temperature=0, seed=1,
                max_tokens=GEN_MAX_TOKENS,
                api_base=os.getenv("OLLAMA_API_BASE", "http://localhost:11434"),
            )
            cache[key] = {"key": key,
                          "text": response.choices[0].message.content,
                          "seconds": round(time.perf_counter() - started, 3)}
            with open(cache_path, "a") as f:
                f.write(json.dumps(cache[key]) + "\n")
        used.update(cache[key])
        return cache[key]["text"]

    research.get_completion = complete
    return used


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["index", "retrieve", "generate"])
    parser.add_argument("--split", default="heldout", choices=["tune", "heldout"])
    parser.add_argument("--arm", default="plain", choices=sorted(ARMS))
    parser.add_argument("--out", help="results file name, without .jsonl")
    parser.add_argument("--seconds", type=float, default=0)
    args = parser.parse_args()

    os.environ.update(ARMS[args.arm])

    import contextlib
    import io

    if args.step == "index":
        index()
        return

    from src.agents.research import research_node
    from src.rag.factory import get_retriever

    (HERE / "results").mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        get_retriever(use_cache=False).query("warm up", user_id="eval")

    if args.step == "generate":
        items = sample_for_generation()
        name = args.out or f"generate_{args.arm}"
        used = generator(HERE / "results" / "generation_cache.jsonl")
    else:
        items = questions(args.split)
        name = args.out or f"{args.split}_{args.arm}"

    path = HERE / "results" / f"{name}.jsonl"
    done = {r["id"] for r in read(path)}
    todo = [q for q in items if q["id"] not in done]
    started = time.time()
    for n, item in enumerate(todo):
        if args.seconds and time.time() - started > args.seconds:
            break
        with contextlib.redirect_stdout(io.StringIO()):
            state, record = retrieve_one(item)
            if args.step == "generate":
                used.clear()
                answer = research_node(state)["final_answer"]
                record["answer"] = answer
                record["generated"] = record["answered"]
                record["generate_seconds"] = used.get("seconds", 0.0)
                record["llm_calls"] += int(record["answered"])
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if n % 20 == 0:
            print(f"{name}: {len(done) + n + 1}/{len(items)}", file=sys.stderr, flush=True)
    print(f"{name}: {len(read(path))}/{len(items)} done", file=sys.stderr)


if __name__ == "__main__":
    main()
