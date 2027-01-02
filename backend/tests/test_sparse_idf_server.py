"""The upgrade against a real Qdrant server. CI runs this with a Qdrant service."""

import os
import time
import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector, SparseVectorParams

from src.rag.upgrade_sparse_index import upgrade

pytestmark = pytest.mark.integration

COMMON, RARE = 1, 2


def _connect() -> QdrantClient:
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    for _ in range(30):
        try:
            client.get_collections()
            break
        except Exception:
            time.sleep(1)
    return client


def test_server_applies_idf_to_an_existing_collection():
    client = _connect()
    name = f"idf-test-{uuid.uuid4().hex}"
    client.create_collection(
        name, vectors_config={}, sparse_vectors_config={"sparse": SparseVectorParams()}
    )
    try:
        # Point 0 repeats the common term; only point 4 holds the rare one.
        vectors = [([COMMON], [2.0])] + [([COMMON], [1.0])] * 3 + [([RARE], [1.0])]
        client.upsert(
            name,
            points=[
                PointStruct(id=i, vector={"sparse": SparseVector(indices=ix, values=v)})
                for i, (ix, v) in enumerate(vectors)
            ],
            wait=True,
        )

        def best():
            query = SparseVector(indices=[COMMON, RARE], values=[1.0, 1.0])
            return client.query_points(name, query=query, using="sparse", limit=1).points[0].id

        assert best() == 0
        assert upgrade(client, name) == "IDF turned on"
        assert client.count(name).count == 5
        assert best() == 4
    finally:
        client.delete_collection(name)
