"""
Turn ``results/*.jsonl`` into tables with 95% intervals.

    python eval/crag/report.py calibrate   # thresholds, from the tuning split only
    python eval/crag/report.py             # results.md
    python eval/crag/report.py idf         # results_idf.md

Rates get Wilson intervals. Differences between arms are paired (same
questions) and get bootstrap intervals.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
ARM_NAMES = {"nofilter": "Plain, no score filter", "plain": "Plain", "score": "Corrective (score)",
             "llm": "Corrective (score + LLM grader)"}
ANSWERABLE = ("direct", "reworded", "multipart")
UNANSWERABLE = ("unanswerable_near", "unanswerable_far")
REFUSAL = re.compile(
    r"no relevant information|(do|does|did) not (contain|mention|provide|state|specify|include)"
    r"|(doesn't|don't|didn't) (contain|mention|provide|state|specify|include)"
    r"|not (mentioned|provided|specified|stated|available|found|included)"
    r"|(cannot|can't|unable to) (answer|find|determine|be determined)"
    r"|no (information|mention)|not enough information|found no",
    re.I,
)


def load(name: str) -> dict[str, dict]:
    path = RESULTS / f"{name}.jsonl"
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def questions() -> dict[str, dict]:
    lines = (HERE / "questions.jsonl").read_text().splitlines()
    return {q["id"]: q for q in map(json.loads, lines)}


def wilson(k: int, n: int) -> str:
    if not n:
        return "-"
    z = 1.96
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low, high = max(0.0, centre - half), min(1.0, centre + half)
    return f"{100 * p:.1f}% ({k}/{n}; {100 * low:.0f}-{100 * high:.0f})"


def paired(a: list[float], b: list[float], scale: float = 100, unit: str = " points") -> str:
    """Mean of b - a with a bootstrap 95% interval."""
    if not a:
        return "-"
    diffs = [y - x for x, y in zip(a, b)]
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
    return (f"{scale * statistics.fmean(diffs):+.1f}{unit} "
            f"({scale * means[124]:+.1f} to {scale * means[4874]:+.1f})")


def normalise(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def outcome(question: dict, record: dict) -> str:
    """correct / wrong / refused for answerable; refused / wrong otherwise."""
    answer = record["answer"]
    refused = not record["generated"] or bool(REFUSAL.search(answer[:300]))
    if not question["answers"]:
        return "refused" if refused else "wrong"
    golds = [normalise(g) for g in question["answers"]]
    text = f" {normalise(answer)} "
    if golds[0] in ("yes", "no"):
        words = text.split()
        if words and words[0] == golds[0]:
            return "correct"
    elif any(f" {g} " in text for g in golds):
        return "correct"
    return "refused" if refused else "wrong"


def calibrate(probe: str = "tune_probe") -> None:
    """Pick thresholds from the first search on the tuning questions."""
    rows = load(probe).values()
    good = [r["first_score"] for r in rows if r["recall"] == 1.0]
    bad = [r["first_score"] for r in rows
           if r["category"] in UNANSWERABLE or r["recall"] == 0.0]
    print(f"tuning questions with full evidence: {len(good)}, without any: {len(bad)}")
    grid = [x / 2 for x in range(-16, 17)]
    print("threshold  evidence-lost  no-evidence-caught")
    for t in grid:
        lost = sum(s < t for s in good) / len(good)
        caught = sum(s < t for s in bad) / len(bad)
        print(f"{t:8.1f}  {100 * lost:12.1f}%  {100 * caught:17.1f}%")
    threshold = max(t for t in grid if sum(s < t for s in good) <= 0.05 * len(good))
    low = max(t for t in grid if sum(s < t for s in good) <= 0.02 * len(good))
    high = next(t for t in grid
                if sum(s >= t for s in bad) <= 0.10 * len(bad))
    print(f"\nGRADE_SCORE_THRESHOLD={threshold}  (loses at most 5% of good evidence)")
    print(f"HERMES_GRADE_LOW={low}  (loses at most 2%)")
    print(f"HERMES_GRADE_HIGH={high}  (at most 10% of no-evidence cases score higher)")


def retrieval_section(split: str, qs: dict) -> list[str]:
    arms = {a: load(f"{split}_{a}") for a in ARM_NAMES}
    arms = {a: rows for a, rows in arms.items() if rows}
    ids = sorted(set.intersection(*(set(r) for r in arms.values())))
    answerable = [i for i in ids if qs[i]["category"] in ANSWERABLE]
    missing = [i for i in ids if qs[i]["category"] in UNANSWERABLE]

    def row(label, ids_, test):
        cells = [wilson(sum(bool(test(r[i])) for i in ids_), len(ids_)) for r in arms.values()]
        return f"| {label} | " + " | ".join(cells) + " |"

    head = "| Measure | " + " | ".join(ARM_NAMES[a] for a in arms) + " |"
    rule = "|---" * (len(arms) + 1) + "|"
    out = [head, rule]
    out.append(row("Retrieval recall: all gold passages found by search", answerable,
                   lambda r: r["complete"]))
    for c in ANSWERABLE:
        out.append(row(f"- {c}", [i for i in answerable if qs[i]["category"] == c],
                       lambda r: r["complete"]))
    out.append(row("All gold passages reached the LLM (found and not refused)", answerable,
                   lambda r: r["complete"] and r["answered"]))
    out.append(row("Wrong refusals (answerable, refused)", answerable,
                   lambda r: not r["answered"]))
    for c in ANSWERABLE:
        out.append(row(f"- {c}", [i for i in answerable if qs[i]["category"] == c],
                       lambda r: not r["answered"]))
    out.append(row("Correct refusals (unanswerable, refused)", missing,
                   lambda r: not r["answered"]))
    for c in UNANSWERABLE:
        out.append(row(f"- {c}", [i for i in missing if qs[i]["category"] == c],
                       lambda r: not r["answered"]))
    out.append(row("Passed to the LLM without full evidence", ids,
                   lambda r: r["answered"] and not r["complete"]))
    out.append(row("Questions retried", ids, lambda r: r["retries"]))
    out.append("| Extra LLM calls per question | " + " | ".join(
        f"{statistics.fmean(r[i]['llm_calls'] for i in ids):.2f}" for r in arms.values()) + " |")
    for label, pick in (("Retrieval seconds, mean", statistics.fmean),
                        ("Retrieval seconds, median", statistics.median),
                        ("Retrieval seconds, 95th percentile",
                         lambda v: sorted(v)[int(0.95 * (len(v) - 1))])):
        out.append(f"| {label} | " + " | ".join(
            f"{pick([r[i]['seconds'] for i in ids]):.2f}" for r in arms.values()) + " |")

    out += ["", "Paired difference from plain (95% bootstrap interval):", ""]
    plain = arms["plain"]
    for arm, rows in arms.items():
        if arm == "plain":
            continue

        def diff(ids_, f):
            return paired([f(plain[i]) for i in ids_], [f(rows[i]) for i in ids_])

        out.append(f"- {ARM_NAMES[arm]}: recall {diff(answerable, lambda r: r['complete'])}; "
                   f"wrong refusals {diff(answerable, lambda r: not r['answered'])}; "
                   f"correct refusals {diff(missing, lambda r: not r['answered'])}; seconds "
                   + paired([plain[i]["seconds"] for i in ids],
                            [rows[i]["seconds"] for i in ids], 1, " s"))
    return out


def generation_section(qs: dict) -> list[str]:
    arms = {a: load(f"generate_{a}") for a in ARM_NAMES}
    arms = {a: rows for a, rows in arms.items() if rows}
    if "plain" not in arms:
        return []
    ids = sorted(set.intersection(*(set(r) for r in arms.values())))
    answerable = [i for i in ids if qs[i]["category"] in ANSWERABLE]
    missing = [i for i in ids if qs[i]["category"] in UNANSWERABLE]
    result = {a: {i: outcome(qs[i], rows[i]) for i in ids} for a, rows in arms.items()}
    out = ["| Measure | " + " | ".join(ARM_NAMES[a] for a in arms) + " |",
           "|---" * (len(arms) + 1) + "|"]
    measures = [
        ("Answerable: correct", answerable, "correct"),
        ("Answerable: wrong answer", answerable, "wrong"),
        ("Answerable: refused", answerable, "refused"),
        ("Unanswerable: refused (correct)", missing, "refused"),
        ("Unanswerable: answered anyway (wrong)", missing, "wrong"),
        ("All questions: wrong answers", ids, "wrong"),
    ]
    for label, ids_, want in measures:
        out.append(f"| {label} | " + " | ".join(
            wilson(sum(result[a][i] == want for i in ids_), len(ids_)) for a in arms) + " |")
    out.append("| End-to-end seconds per question, mean | " + " | ".join(
        f"{statistics.fmean(r[i]['seconds'] + r[i]['generate_seconds'] for i in ids):.1f}"
        for r in arms.values()) + " |")
    out.append("| LLM calls per question | " + " | ".join(
        f"{statistics.fmean(r[i]['llm_calls'] for i in ids):.2f}" for r in arms.values()) + " |")
    out += ["", "Paired difference from plain (95% bootstrap interval):", ""]
    for arm in arms:
        if arm == "plain":
            continue

        def diff(ids_, want):
            return paired([result["plain"][i] == want for i in ids_],
                          [result[arm][i] == want for i in ids_])

        out.append(f"- {ARM_NAMES[arm]}: correct answers {diff(answerable, 'correct')}; "
                   f"wrong answers (all) {diff(ids, 'wrong')}; "
                   f"correct refusals {diff(missing, 'refused')}")
    return out


def idf_section(split: str, arm: str, qs: dict) -> list[str]:
    """Same questions, same arm: without the IDF modifier and with it."""
    before, after = load(f"{split}_{arm}"), load(f"{split}_{arm}_idf")
    if not before or not after:
        return []
    ids = sorted(set(before) & set(after))
    answerable = [i for i in ids if qs[i]["category"] in ANSWERABLE]
    missing = [i for i in ids if qs[i]["category"] in UNANSWERABLE]
    measures = [("All gold passages found by search", answerable, lambda r: r["complete"])]
    measures += [(f"- {c}", [i for i in answerable if qs[i]["category"] == c],
                  lambda r: r["complete"]) for c in ANSWERABLE]
    measures += [
        ("All gold passages reached the LLM", answerable,
         lambda r: r["complete"] and r["answered"]),
        ("Wrong refusals (answerable, refused)", answerable, lambda r: not r["answered"]),
        ("Correct refusals (unanswerable, refused)", missing, lambda r: not r["answered"]),
        ("Passed to the LLM without full evidence", ids,
         lambda r: r["answered"] and not r["complete"]),
    ]
    out = ["", f"### {split}, {ARM_NAMES[arm]}", "",
           "| Measure | Before | With IDF | Paired difference | Questions that changed |",
           "|---|---|---|---|---|"]
    for label, chosen, test in measures:
        a = [bool(test(before[i])) for i in chosen]
        b = [bool(test(after[i])) for i in chosen]
        out.append(
            f"| {label} | {wilson(sum(a), len(a))} | {wilson(sum(b), len(b))} | {paired(a, b)} "
            f"| {sum(y and not x for x, y in zip(a, b))} became true, "
            f"{sum(x and not y for x, y in zip(a, b))} became false |")
    return out


def idf(qs: dict) -> None:
    text = ["# BM25 with IDF: before and after", "",
            "Made by `report.py idf` from `results/`. \"Before\" is the index without the",
            "modifier, queried with the document embedding. \"With IDF\" is a new index with",
            "the modifier, queried with the query embedding. Same questions, reranker and",
            "thresholds. The held-out rows are the result; the tuning rows were used to check",
            "the threshold.", "", "## Held-out split"]
    for arm in ("nofilter", "plain", "score"):
        text += idf_section("heldout", arm, qs)
    text += ["", "## Tuning split"]
    for arm in ("plain", "score"):
        text += idf_section("tune", arm, qs)
    (HERE / "results_idf.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main() -> None:
    if sys.argv[1:] == ["idf"]:
        idf(questions())
        return
    if sys.argv[1:] == ["calibrate", "idf"]:
        calibrate("tune_probe_idf")
        return
    if sys.argv[1:] == ["calibrate"]:
        calibrate()
        return
    qs = questions()
    text = ["# Plain versus corrective RAG", "",
            "Made by `report.py` from `results/`. Method and data: `README.md`.", "",
            "## Held-out split: retrieval and refusal decisions", ""]
    text += retrieval_section("heldout", qs)
    text += ["", "## Held-out sample: generated answers", ""]
    text += generation_section(qs)
    text += ["", "## Tuning split (used to choose the settings; not a test result)", ""]
    text += retrieval_section("tune", qs)
    (HERE / "results.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
