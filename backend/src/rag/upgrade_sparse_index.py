"""
Turn on the IDF modifier for collections created before it was set.

    cd backend && uv run python -m src.rag.upgrade_sparse_index

Only the collection setting changes. The stored vectors stay as they are,
because Qdrant works out IDF when a query runs. Safe to run more than once.
With ``QDRANT_PATH`` (embedded Qdrant), stop the API first.
"""

import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from src.rag.retriever import COLLECTION_NAME, has_idf, sparse_params

COLLECTIONS = (COLLECTION_NAME, "hermes_eval")


def upgrade(client: QdrantClient, name: str) -> str:
    if not client.collection_exists(name):
        return "not there"
    if has_idf(client.get_collection(name)):
        return "already has IDF"
    client.update_collection(name, sparse_vectors_config={"sparse": sparse_params()})
    if not has_idf(client.get_collection(name)):
        raise RuntimeError(f"Qdrant did not apply the IDF modifier to '{name}'")
    return "IDF turned on"


def main() -> None:
    load_dotenv()
    path = os.getenv("QDRANT_PATH")
    client = (
        QdrantClient(path=path)
        if path
        else QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
    )
    for name in COLLECTIONS:
        print(f"{name}: {upgrade(client, name)}")
    client.close()


if __name__ == "__main__":
    main()
