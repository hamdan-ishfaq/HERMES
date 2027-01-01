"""
Corrective retrieval: decide whether retrieved passages are good enough.

Two graders, cheapest first:

1. The cross-encoder score of the best passage, which the reranker has already
   computed. No extra model call.
2. A small LLM asked yes/no, only for scores that fall between the two
   thresholds (``HERMES_GRADE_LOW`` and ``HERMES_GRADE_HIGH``).

Settings are read on every call so one process can compare plain and
corrective retrieval. The default thresholds were chosen on the tuning split
in ``backend/eval/crag`` for ``ms-marco-MiniLM-L-6-v2``; another reranker has a
different score scale and needs its own calibration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.llm.providers import get_completion

DEFAULT_THRESHOLD = -2.0
DEFAULT_LOW = -3.5
DEFAULT_HIGH = 7.0
DEFAULT_MAX_RETRIES = 0  # one retry rescued 0 of 49 held-out questions (eval/crag)
RETRY_CAP = 2


def corrective_enabled() -> bool:
    """``HERMES_CORRECTIVE=0`` runs plain RAG (``HERMES_CRAG_LITE=0`` still works)."""
    return (
        os.getenv("HERMES_CORRECTIVE", "1") != "0"
        and os.getenv("HERMES_CRAG_LITE", "1") != "0"
    )


def llm_grader_enabled() -> bool:
    return os.getenv("HERMES_LLM_GRADER", "0") != "0"


def max_retries() -> int:
    try:
        value = int(os.getenv("HERMES_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
    except ValueError:
        value = DEFAULT_MAX_RETRIES
    return max(0, min(value, RETRY_CAP))


def score_threshold() -> float:
    return float(os.getenv("GRADE_SCORE_THRESHOLD", str(DEFAULT_THRESHOLD)))


def band() -> tuple[float, float]:
    return (
        float(os.getenv("HERMES_GRADE_LOW", str(DEFAULT_LOW))),
        float(os.getenv("HERMES_GRADE_HIGH", str(DEFAULT_HIGH))),
    )


def score_of(ctx: dict) -> float:
    return float(ctx.get("reranker_score", ctx.get("score", 0)) or 0)


@dataclass
class Grade:
    good: bool
    score: float | None
    grader: str  # "cross_encoder" | "llm" | "empty"
    reason: str


def _llm_says_answerable(question: str, contexts: list[dict]) -> bool:
    snippets = "\n---\n".join(c.get("context", "")[:800] for c in contexts[:3])
    prompt = [
        {
            "role": "system",
            "content": (
                "You check search results. Reply with one word, yes or no. "
                "Say yes only if the passages state the information needed to "
                "answer the question. Passages on the same topic that do not "
                "state the answer get no."
            ),
        },
        {
            "role": "user",
            "content": f"Passages:\n{snippets}\n\nQuestion: {question}\n\nyes or no:",
        },
    ]
    verdict = get_completion(prompt, complexity="classify").strip().lower()
    return verdict.lstrip("\"'*- ").startswith("y")


def grade(question: str, contexts: list[dict]) -> Grade:
    """Grade passages against the standalone question."""
    if not contexts:
        return Grade(False, None, "empty", "the search returned no passages")

    top = max(score_of(c) for c in contexts)
    threshold = score_threshold()

    if llm_grader_enabled():
        low, high = band()
        if top >= high:
            return Grade(True, top, "cross_encoder", f"best score {top:.2f} >= {high:.2f}")
        if top < low:
            return Grade(False, top, "cross_encoder", f"best score {top:.2f} < {low:.2f}")
        try:
            good = _llm_says_answerable(question, contexts)
            answer = "yes" if good else "no"
            return Grade(good, top, "llm", f"score {top:.2f} unclear, LLM grader said {answer}")
        except Exception as e:  # the grader is optional; fall back to the score
            print(f"[Corrective] LLM grader failed ({e}); using the score")

    good = top >= threshold
    sign = ">=" if good else "<"
    return Grade(good, top, "cross_encoder", f"best score {top:.2f} {sign} {threshold:.2f}")


def rewrite_query(question: str, previous: str) -> str | None:
    """Reword a question whose search came back weak. None if no new wording."""
    prompt = [
        {
            "role": "system",
            "content": (
                "A document search for the question below found nothing useful. "
                "Write one different search query for the same information: use "
                "synonyms and name the things that a document stating the answer "
                "would mention. Output only the query on one line."
            ),
        },
        {"role": "user", "content": question},
    ]
    try:
        lines = get_completion(prompt, complexity="classify").strip().splitlines()
    except Exception as e:
        print(f"[Corrective] rewrite failed ({e})")
        return None
    rewritten = lines[0].strip().strip("\"'") if lines else ""
    seen = {question.strip().lower(), previous.strip().lower()}
    if len(rewritten) < 5 or rewritten.lower() in seen:
        return None
    return rewritten
