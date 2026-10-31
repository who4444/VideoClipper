"""Tests for BM25 index — dirty-flag batching, incremental add, persistence."""
import os
import tempfile
import pytest
from services.rag.bm25_index import BM25Index


class TestBM25Index:
    def test_build_and_retrieve(self):
        idx = BM25Index()
        docs = ["apple banana cherry", "dog cat mouse", "python java rust"]
        ids = ["doc_0", "doc_1", "doc_2"]
        idx.build_index(docs, ids)

        result_ids, scores = idx.retrieve("banana apple", top_k=3)
        assert result_ids[0] == "doc_0"
        assert len(result_ids) == 3
        assert all(s >= 0 for s in scores)

    def test_empty_index_returns_empty(self):
        idx = BM25Index()
        ids, scores = idx.retrieve("query")
        assert ids == []
        assert scores == []

    def test_incremental_add_buffers_not_rebuilds(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["doc zero"], ["id_0"])

        # Add 3 docs — should NOT trigger rebuild (threshold=10)
        idx.add_documents(
            ["doc one", "doc two", "doc three"],
            ["id_1", "id_2", "id_3"]
        )
        assert idx.pending_count == 3
        assert idx._dirty is True
        # Committed docs unchanged (only 1)
        assert len(idx.documents) == 1

    def test_retrieve_flushes_pending(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["initial document"], ["id_0"])
        idx.add_documents(["new document here"], ["id_1"])

        assert idx.pending_count == 1
        # Retrieval triggers flush
        result_ids, _ = idx.retrieve("new document", top_k=5)
        assert idx.pending_count == 0
        assert idx._dirty is False
        assert len(idx.documents) == 2
        assert "id_1" in result_ids

    def test_threshold_triggers_flush(self):
        idx = BM25Index(batch_threshold=2)
        idx.build_index(["doc a"], ["id_a"])
        idx.add_documents(["doc b"], ["id_b"])
        assert idx.pending_count == 1  # below threshold
        idx.add_documents(["doc c", "doc d"], ["id_c", "id_d"])
        assert idx.pending_count == 0  # threshold crossed, flushed
        assert len(idx.documents) == 4

    def test_deduplicate_existing_ids(self):
        idx = BM25Index()
        idx.build_index(["original"], ["id_0"])
        idx.add_documents(["duplicate"], ["id_0"])  # same ID
        assert idx.pending_count == 0
        assert len(idx.documents) == 1

    def test_deduplicate_across_pending(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["doc a"], ["id_a"])
        idx.add_documents(["doc b"], ["id_b"])
        idx.add_documents(["doc b again"], ["id_b"])  # duplicate in pending
        assert idx.pending_count == 1  # only id_b once

    def test_get_document_from_pending(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["committed doc"], ["id_0"])
        idx.add_documents(["pending doc"], ["id_1"])
        # Pending doc should be findable
        result = idx.get_document("id_1")
        assert result is not None
        assert result["text"] == "pending doc"

    def test_get_document_not_found(self):
        idx = BM25Index()
        idx.build_index(["doc"], ["id_0"])
        assert idx.get_document("nonexistent") is None

    def test_is_ready_false_when_empty(self):
        idx = BM25Index()
        assert idx.is_ready is False

    def test_is_ready_true_with_pending_only(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["doc"], ["id_0"])
        idx.add_documents(["pending"], ["id_1"])
        assert idx.is_ready is True

    def test_index_size_includes_pending(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["first document", "second document"], ["id_a", "id_b"])
        idx.add_documents(["third doc", "fourth doc", "fifth doc"], ["id_c", "id_d", "id_e"])
        assert idx.index_size == 5

    def test_flush_explicit(self):
        idx = BM25Index(batch_threshold=10)
        idx.build_index(["base"], ["id_0"])
        idx.add_documents(["new1", "new2"], ["id_1", "id_2"])
        assert idx.pending_count == 2
        idx.flush()
        assert idx.pending_count == 0
        assert len(idx.documents) == 3

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bm25.pkl")

            # Build and save — use 3+ docs so BM25 IDF is non-zero
            idx1 = BM25Index(persist_path=path)
            idx1.build_index(
                ["zebra zebra zebra zebra zebra", "alpha beta gamma", "delta epsilon"],
                ["doc_0", "doc_1", "doc_2"],
                [{"type": "a"}, {"type": "b"}, {"type": "c"}]
            )

            # Load into new instance
            idx2 = BM25Index(persist_path=path)
            assert idx2.index_size == 3
            ids, scores = idx2.retrieve("zebra", top_k=2)
            # doc_0 has "zebra" 5 times, doc_1/2 have zero
            assert ids[0] == "doc_0"
            assert scores[0] > 0
            assert idx2.get_document("doc_1")["metadata"] == {"type": "b"}

    def test_save_flushes_pending_first(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bm25.pkl")
            idx = BM25Index(persist_path=path, batch_threshold=10)
            idx.build_index(["base"], ["id_0"])
            idx.add_documents(["pending doc"], ["id_1"])
            idx.save_to_disk()

            idx2 = BM25Index(persist_path=path)
            assert idx2.index_size == 2  # pending was flushed
            assert idx2.pending_count == 0

    def test_retrieve_persists_pending_documents(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bm25.pkl")
            idx = BM25Index(persist_path=path, batch_threshold=10)
            idx.build_index(["base document"], ["id_0"])
            idx.add_documents(["new document"], ["id_1"])

            idx.retrieve("new document", top_k=2)

            idx2 = BM25Index(persist_path=path)
            assert idx2.index_size == 2
            assert idx2.get_document("id_1") is not None

    def test_tokenize_filters_short_tokens(self):
        tokens = BM25Index._tokenize("a b c at be car")
        # "a", "b", "c" are length 1, filtered out
        assert "a" not in tokens
        assert "b" not in tokens
        assert "at" in tokens
        assert "be" in tokens
        assert "car" in tokens

    def test_mismatched_lengths_raises(self):
        idx = BM25Index()
        with pytest.raises(ValueError):
            idx.build_index(["a", "b"], ["only_one_id"])

    def test_retrieve_can_be_scoped_to_one_content_id(self):
        idx = BM25Index()
        idx.build_index(
            ["alpha common", "beta common"],
            ["id_a", "id_b"],
            [{"content_id": "content-a"}, {"content_id": "content-b"}],
        )

        ids, _ = idx.retrieve("common", top_k=5, content_id="content-a")

        assert ids == ["id_a"]

    def test_remove_by_content_id_removes_only_that_content(self):
        idx = BM25Index()
        idx.build_index(
            ["alpha common", "beta common"],
            ["id_a", "id_b"],
            [{"content_id": "content-a"}, {"content_id": "content-b"}],
        )

        removed = idx.remove_by_content_id("content-a")

        assert removed == 1
        assert idx.index_size == 1
        assert idx.get_document("id_a") is None
        assert idx.get_document("id_b") is not None
