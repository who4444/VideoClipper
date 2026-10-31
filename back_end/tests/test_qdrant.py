from types import SimpleNamespace

import numpy as np

from database.qdrant import QdrantDB


class _CollectionInfo:
    points_count = 523
    status = "green"


class _FakeClient:
    def __init__(self):
        self.filters = []
        self.deletes = []
        self.query_results = {
            "text_documents": [
                SimpleNamespace(id=1, score=0.1, payload={"doc_id": "low"}),
                SimpleNamespace(id=2, score=0.2, payload={"doc_id": "high"}),
            ],
            "frame_embeddings": [
                SimpleNamespace(id=3, score=0.15, payload={"doc_id": "frame"}),
            ],
        }

    def get_collection(self, name):
        assert name == "text_documents"
        return _CollectionInfo()

    def query_points(self, collection_name, query, limit, query_filter=None):
        self.filters.append(query_filter)
        return SimpleNamespace(points=self.query_results[collection_name])

    def delete(self, collection_name, points_selector):
        self.deletes.append((collection_name, points_selector))
        return SimpleNamespace(operation_id=1)


class _SearchClient(_FakeClient):
    def get_collection(self, name):
        return _CollectionInfo()


def test_get_collection_info_uses_collection_name_and_optional_counts():
    db = object.__new__(QdrantDB)
    db.client = _FakeClient()
    db.document_collection = "text_documents"
    db.frame_collection = "frame_embeddings"

    info = db.get_collection_info("document")

    assert info is not None
    assert info["name"] == "text_documents"
    assert info["points_count"] == 523
    assert info["vectors_count"] == 0
    assert info["status"] == "green"


def test_search_preserves_raw_cosine_scores_instead_of_forcing_top_score_to_one():
    db = object.__new__(QdrantDB)
    db.client = _SearchClient()
    db.document_collection = "text_documents"
    db.frame_collection = "frame_embeddings"

    results = db.search_both_collections(
        text_query_vector=np.array([1.0, 0.0]),
        frame_query_vector=np.array([1.0, 0.0]),
        limit=10,
    )

    scores = {result["payload"]["doc_id"]: result["score"] for result in results}
    assert scores == {"high": 0.2, "frame": 0.15, "low": 0.1}
    assert results[0]["raw_score"] == 0.2


def test_search_can_be_scoped_to_one_content_id():
    db = object.__new__(QdrantDB)
    db.client = _SearchClient()
    db.document_collection = "text_documents"
    db.frame_collection = "frame_embeddings"

    db.search_both_collections(
        text_query_vector=np.array([1.0, 0.0]),
        frame_query_vector=np.array([1.0, 0.0]),
        limit=10,
        content_id="content-123",
    )

    assert len(db.client.filters) == 2
    for query_filter in db.client.filters:
        condition = query_filter.must[0]
        assert condition.key == "content_id"
        assert condition.match.value == "content-123"



def test_delete_content_vectors_uses_content_filter_for_both_collections():
    db = object.__new__(QdrantDB)
    db.client = _SearchClient()
    db.document_collection = "text_documents"
    db.frame_collection = "frame_embeddings"

    db.delete_content_vectors("content-123")

    assert [name for name, _ in db.client.deletes] == [
        "text_documents",
        "frame_embeddings",
    ]
    for _, selector in db.client.deletes:
        condition = selector.filter.must[0]
        assert condition.key == "content_id"
        assert condition.match.value == "content-123"
