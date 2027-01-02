"""
Where does keyword search rank the gold passages, before and after IDF?

    python eval/crag/sparse_check.py --old OLD_INDEX --new NEW_INDEX

OLD_INDEX was built without the IDF modifier and is queried as before (with the
document embedding). NEW_INDEX has the modifier and uses the query embedding.
Both are embedded Qdrant folders made by ``run_eval.py index``; pass a copy if
the original must stay untouched. No reranker and no model server for the
"keyword" rows; the "fused" rows also need Ollama for the dense vector.
Nothing is tuned on this.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Fusion, FusionQuery, Prefetch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from report import paired, wilson  # noqa: E402
from src.rag.embeddings import dense_embed, sparse_embed, sparse_query_embed  # noqa: E402

KS = (3, 10, 50)  # 50 is the candidate pool the app hands to the reranker


def ranked(client, dense, sparse, fused: bool) -> list[str]:
    if fused:
        response = client.query_points(
            "hermes_docs",
            prefetch=[Prefetch(query=dense, using="dense", limit=50),
                      Prefetch(query=sparse, using="sparse", limit=50)],
            query=FusionQuery(fusion=Fusion.RRF), limit=50, with_payload=True)
    else:
        response = client.query_points(
            "hermes_docs", query=sparse, using="sparse", limit=50, with_payload=True)
    # one entry per passage: a passage has several chunks
    return list(dict.fromkeys(p.payload["doc_id"] for p in response.points))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    args = parser.parse_args()
    arms = {
        "before": (QdrantClient(path=args.old), lambda q: sparse_embed([q])[0]),
        "after": (QdrantClient(path=args.new), sparse_query_embed),
    }
    items = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines()]
    items = [q for q in items if q["gold"]]
    dense = dict(zip((q["id"] for q in items), dense_embed([q["question"] for q in items])))

    rows = []
    for item in items:
        row = {"id": item["id"], "split": item["split"], "category": item["category"]}
        for name, (client, embed) in arms.items():
            sparse = embed(item["question"])
            for kind in ("keyword", "fused"):
                found = ranked(client, dense[item["id"]], sparse, kind == "fused")
                for k in KS:
                    row[f"{name}_{kind}_{k}"] = set(item["gold"]) <= set(found[:k])
        rows.append(row)
    (HERE / "results" / "sparse_check.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))

    for split in ("tune", "heldout"):
        for category in ("all", "direct", "reworded", "multipart"):
            chosen = [r for r in rows if r["split"] == split
                      and category in ("all", r["category"])]
            for kind in ("keyword", "fused"):
                for k in KS:
                    before = [r[f"before_{kind}_{k}"] for r in chosen]
                    after = [r[f"after_{kind}_{k}"] for r in chosen]
                    gained = sum(a and not b for b, a in zip(before, after))
                    lost = sum(b and not a for b, a in zip(before, after))
                    print(f"{split} {category} {kind}@{k}: "
                          f"{wilson(sum(before), len(chosen))} -> {wilson(sum(after), len(chosen))}; "
                          f"{paired(before, after)}; gained {gained}, lost {lost}")


if __name__ == "__main__":
    main()
