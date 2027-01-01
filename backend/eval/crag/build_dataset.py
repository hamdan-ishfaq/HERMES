"""
Build the plain-vs-corrective question set from two public data sets.

    python eval/crag/build_dataset.py SQUAD_DEV.json HOTPOT_VALIDATION.parquet

Writes ``corpus.jsonl`` and ``questions.jsonl`` next to this file. The choice
of questions is seeded, so the same input files give the same output.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
SEED = 7
# questions per split: direct, reworded, multipart, unanswerable near / far
SIZES = {
    "tune": {"direct": 35, "reworded": 35, "multipart": 25, "near": 35, "far": 20},
    "heldout": {"direct": 70, "reworded": 70, "multipart": 50, "near": 70, "far": 40},
}
ARTICLES = {"tune": 10, "heldout": 14}  # indexed SQuAD articles per split
STOP = set(
    "a an the of in on at to for is are was were be did do does what which who whom "
    "when where why how many much and or by with from as that this it its".split()
)


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def overlap(question: str, paragraph: str) -> float:
    q = words(question)
    return len(q & words(paragraph)) / len(q) if q else 0.0


def main(squad_path: str, hotpot_path: str) -> None:
    import pyarrow.parquet as pq

    rng = random.Random(SEED)
    articles = json.loads(Path(squad_path).read_text())["data"]
    rng.shuffle(articles)
    n_tune, n_held = ARTICLES["tune"], ARTICLES["heldout"]
    indexed = {
        "tune": articles[:n_tune],
        "heldout": articles[n_tune : n_tune + n_held],
    }
    # Articles that are never indexed give questions with nothing to find.
    rest = articles[n_tune + n_held :]
    outside = {"tune": rest[::2], "heldout": rest[1::2]}

    corpus: dict[str, dict] = {}
    questions: list[dict] = []

    def add(split, category, qid, question, answers, gold):
        questions.append(
            {"id": qid, "split": split, "category": category,
             "question": question.strip(), "answers": answers, "gold": gold}
        )

    for split, group in indexed.items():
        answerable, impossible = [], []
        for article in group:
            for i, para in enumerate(article["paragraphs"]):
                doc_id = f"squad:{article['title']}:{i}"
                corpus[doc_id] = {"id": doc_id, "title": article["title"],
                                  "text": para["context"]}
                for qa in para["qas"]:
                    if qa["is_impossible"]:
                        impossible.append((qa, doc_id))
                    else:
                        answerable.append(
                            (overlap(qa["question"], para["context"]), qa, doc_id)
                        )
        answerable.sort(key=lambda x: (x[0], x[1]["id"]))
        third = len(answerable) // 3
        for category, pool in (
            ("reworded", answerable[:third]),   # shares few words with its passage
            ("direct", answerable[-third:]),    # close to the passage wording
        ):
            for _, qa, doc_id in rng.sample(pool, SIZES[split][category]):
                texts = sorted({a["text"] for a in qa["answers"]})
                add(split, category, qa["id"], qa["question"], texts, [doc_id])
        for qa, doc_id in rng.sample(impossible, SIZES[split]["near"]):
            add(split, "unanswerable_near", qa["id"], qa["question"], [], [])

        far = [qa for a in outside[split] for p in a["paragraphs"]
               for qa in p["qas"] if not qa["is_impossible"]]
        for qa in rng.sample(far, SIZES[split]["far"]):
            add(split, "unanswerable_far", qa["id"], qa["question"], [], [])

    rows = pq.read_table(hotpot_path).to_pylist()
    rng.shuffle(rows)
    cursor = 0
    for split in SIZES:
        for row in rows[cursor : cursor + SIZES[split]["multipart"]]:
            gold = []
            supporting = set(row["supporting_facts"]["title"])
            ctx = row["context"]
            for title, sentences in zip(ctx["title"], ctx["sentences"]):
                doc_id = f"hotpot:{title}"
                corpus[doc_id] = {"id": doc_id, "title": title,
                                  "text": "".join(sentences).strip()}
                if title in supporting:
                    gold.append(doc_id)
            add(split, "multipart", row["id"], row["question"], [row["answer"]], gold)
        cursor += SIZES[split]["multipart"]

    for name, items in (("corpus", corpus.values()), ("questions", questions)):
        with open(HERE / f"{name}.jsonl", "w") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{len(corpus)} passages, {len(questions)} questions")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
