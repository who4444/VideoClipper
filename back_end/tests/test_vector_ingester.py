import numpy as np

from ingestion.vector_ingester import VectorIngester


class _RecordingQdrant:
    def __init__(self):
        self.calls = []

    def upsert(self, ids, vectors, payloads, collection_type="document"):
        self.calls.append(
            {
                "ids": ids,
                "vectors": vectors,
                "payloads": payloads,
                "collection_type": collection_type,
            }
        )
        return True


def _ingester():
    ingester = object.__new__(VectorIngester)
    ingester.db = _RecordingQdrant()
    return ingester


def test_document_payloads_include_content_id_and_doc_name():
    ingester = _ingester()

    ingester.push_document_embeddings(
        doc_id="report.pdf",
        text_chunks=["document text"],
        embeddings=np.array([[0.1, 0.2]]),
        content_id="content-123",
    )

    payload = ingester.db.calls[0]["payloads"][0]
    assert payload["content_id"] == "content-123"
    assert payload["doc_name"] == "report.pdf"


def test_frame_payloads_include_content_id_and_real_video_id():
    ingester = _ingester()

    ingester.push_frame_embeddings(
        frame_paths=["/tmp/random/random_frame_00001.jpg"],
        embeddings=np.array([[0.1, 0.2]]),
        content_id="content-123",
        video_id="demo-video",
    )

    payload = ingester.db.calls[0]["payloads"][0]
    assert payload["content_id"] == "content-123"
    assert payload["video_id"] == "demo-video"


def test_document_ids_are_scoped_by_content_id():
    ingester = _ingester()

    ingester.push_document_embeddings(
        doc_id="report.pdf",
        text_chunks=["same text"],
        embeddings=np.array([[0.1, 0.2]]),
        content_id="content-a",
    )
    ingester.push_document_embeddings(
        doc_id="report.pdf",
        text_chunks=["same text"],
        embeddings=np.array([[0.1, 0.2]]),
        content_id="content-b",
    )

    first_id = ingester.db.calls[0]["payloads"][0]["doc_id"]
    second_id = ingester.db.calls[1]["payloads"][0]["doc_id"]
    assert first_id != second_id


def test_frame_ids_are_stable_for_retries_of_same_content():
    ingester = _ingester()

    ingester.push_frame_embeddings(
        frame_paths=["/tmp/run-1/video_frame_00001.jpg"],
        embeddings=np.array([[0.1, 0.2]]),
        content_id="content-123",
        video_id="demo-video",
    )
    ingester.push_frame_embeddings(
        frame_paths=["/tmp/run-2/video_frame_00001.jpg"],
        embeddings=np.array([[0.1, 0.2]]),
        content_id="content-123",
        video_id="demo-video",
    )

    first_id = ingester.db.calls[0]["payloads"][0]["doc_id"]
    second_id = ingester.db.calls[1]["payloads"][0]["doc_id"]
    assert first_id == second_id
