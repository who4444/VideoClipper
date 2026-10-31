import services.rag.qdrant_rag_pipeline as rag_module


def _pipeline_without_models():
    pipeline = object.__new__(rag_module.QdrantRAGPipeline)
    pipeline.reranker_top_k = 3
    pipeline.hybrid_retriever = None
    pipeline.text_collection = "text_documents"
    pipeline.frame_collection = "frame_embeddings"
    pipeline.embedding_dim = 1024
    pipeline.frame_embedding_dim = 768
    return pipeline


class _FakeTextDB:
    def __init__(self):
        self.deleted = []

    def delete_content_vectors(self, content_id):
        self.deleted.append(content_id)
        return 2


class _FakeHybrid:
    def __init__(self):
        self.removed = []

    def remove_content(self, content_id):
        self.removed.append(content_id)
        return 4


def test_delete_content_removes_vectors_and_bm25_documents():
    pipeline = _pipeline_without_models()
    pipeline.text_db = _FakeTextDB()
    pipeline.hybrid_retriever = _FakeHybrid()

    result = pipeline.delete_content("content-123")

    assert result == {
        "content_id": "content-123",
        "vector_collections": 2,
        "bm25_documents": 4,
    }
    assert pipeline.text_db.deleted == ["content-123"]
    assert pipeline.hybrid_retriever.removed == ["content-123"]


def test_rerank_keeps_one_relevant_visual_candidate(monkeypatch):
    pipeline = _pipeline_without_models()
    pipeline.reranker_top_k = 2
    candidates = [
        {"text": "text candidate", "dense_score": 0.8},
        {"text": "", "dense_score": 0.5, "metadata": {"modality": "visual"}},
    ]

    def reranker_returning_first(*args, **kwargs):
        return [0]

    monkeypatch.setattr(rag_module, "reranker", reranker_returning_first)

    result = pipeline._rerank_results("question", candidates)

    assert len(result) == 2
    assert result[-1]["metadata"]["modality"] == "visual"


def test_rerank_falls_back_to_hybrid_order_when_reranker_unavailable(monkeypatch):
    pipeline = _pipeline_without_models()
    candidates = [{"text": f"document {i}", "doc_id": f"id_{i}"} for i in range(5)]

    def failing_reranker(*args, **kwargs):
        raise RuntimeError("reranker model unavailable")

    monkeypatch.setattr(rag_module, "reranker", failing_reranker)

    result = pipeline._rerank_results("question", candidates)

    assert result == candidates[:3]
