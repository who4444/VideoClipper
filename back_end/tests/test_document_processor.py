import pytest

from ingestion.processing.document_processing.document_processor import DocumentProcessor


def test_rejects_unsupported_document_extension(tmp_path):
    path = tmp_path / "legacy.doc"
    path.write_text("not a supported format", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document extension"):
        DocumentProcessor().file_router(str(path))
