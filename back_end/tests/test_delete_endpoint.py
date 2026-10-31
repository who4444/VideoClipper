from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.routes as routes
from api import app


class _ContentDB:
    def __init__(self):
        self.deleted = []

    def get_content_by_id(self, content_id):
        return {
            "content_id": content_id,
            "storage_path": "uploads/video.mp4",
        }

    def delete_content(self, content_id):
        self.deleted.append(content_id)
        return True


class _RagPipeline:
    def __init__(self):
        self.deleted = []

    def delete_content(self, content_id):
        self.deleted.append(content_id)
        return {"content_id": content_id, "vector_collections": 2, "bm25_documents": 3}


class _Storage:
    def __init__(self):
        self.removed = []

    def from_(self, bucket):
        return self

    def remove(self, paths):
        self.removed.extend(paths)


class _Supabase:
    def __init__(self):
        self.storage = _Storage()


def test_delete_removes_database_row_vectors_and_storage(monkeypatch):
    content_db = _ContentDB()
    rag_pipeline = _RagPipeline()
    supabase = _Supabase()

    monkeypatch.setattr(routes, "content_db", content_db)
    monkeypatch.setattr(
        routes, "_chatbot", SimpleNamespace(rag_pipeline=rag_pipeline)
    )
    monkeypatch.setattr(routes, "supabase", supabase)

    client = TestClient(app)
    response = client.delete("/content/content-1")

    assert response.status_code == 200
    assert content_db.deleted == ["content-1"]
    assert rag_pipeline.deleted == ["content-1"]
    assert supabase.storage.removed == ["uploads/video.mp4"]
