from services.rag.context_builder import build_rag_context
from services.rag.qdrant_rag_pipeline import QdrantRAGPipeline


def _pipeline():
    return object.__new__(QdrantRAGPipeline)


def test_frame_source_does_not_leak_temporary_file_paths():
    result = {
        "doc_id": "doc_frame",
        "text": "",
        "metadata": {
            "modality": "visual",
            "frame_path": "/tmp/secret/frame_00001.jpg",
            "frame_filename": "frame_00001.jpg",
            "video_id": "demo-video",
            "frame_num": 1,
            "timestamp": 1.0,
        },
    }

    source = _pipeline().format_sources([result])[0]
    context = build_rag_context([result])

    assert "frame_path" not in source["metadata"]
    assert "/tmp/secret" not in str(source)
    assert "/tmp/secret" not in context


def test_bm25_transcript_source_without_modality_is_still_a_transcript():
    result = {
        "doc_id": "doc_transcript",
        "text": "spoken words",
        "metadata": {
            "type": "transcript",
            "video_id": "demo-video",
            "start_time": 1.0,
            "end_time": 3.0,
        },
    }

    source = _pipeline().format_sources([result])[0]

    assert source["type"] == "Transcript"
    assert source["time"] == "0:01 - 0:03"


def test_document_source_uses_doc_name_or_doc_id():
    result = {
        "doc_id": "doc_abc123",
        "text": "document excerpt",
        "metadata": {
            "modality": "text",
            "type": "document",
            "doc_name": "report.pdf",
        },
    }

    source = _pipeline().format_sources([result])[0]

    assert source["source"] == "report.pdf"
    assert source["source"] != "Unknown Document"
