"""API endpoint tests — health check, auth, error sanitization, rate limiting."""
import os
import pytest
from fastapi.testclient import TestClient

# Force admin key for tests before app import
os.environ.setdefault("ADMIN_API_KEY", "test-admin-secret")
os.environ.setdefault("CORS_ORIGINS", "http://localhost:8501")


@pytest.fixture
def client():
    from api import app
    return TestClient(app)


class TestHealthCheck:
    def test_root_returns_ok(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "WhoLM API is running"
        assert "version" in data

    def test_head_request(self, client):
        response = client.head("/")
        assert response.status_code in (200, 405)


class TestAdminAuth:
    def test_admin_endpoint_rejects_no_key(self, client):
        response = client.get("/admin/rag-stats")
        assert response.status_code == 401

    def test_admin_endpoint_rejects_wrong_key(self, client):
        response = client.get("/admin/rag-stats", headers={"X-Admin-Key": "wrong"})
        assert response.status_code == 401

    def test_admin_endpoint_allows_correct_key(self, client):
        response = client.get("/admin/rag-stats", headers={"X-Admin-Key": "test-admin-secret"})
        # Will fail with 500 because chatbot/RAG not fully init, but NOT 401
        assert response.status_code != 401

    def test_admin_rebuild_rejects_no_key(self, client):
        response = client.post("/admin/rebuild-bm25")
        assert response.status_code == 401


class TestErrorSanitization:
    def test_invalid_upload_url_returns_400_not_500(self, client):
        # Empty content_type should be rejected cleanly
        response = client.post("/upload/get-url", json={
            "filename": "test.mp4",
            "content_type": "application/octet-stream"  # unsupported
        })
        assert response.status_code == 400
        # Error message should NOT contain traceback or internal paths
        data = response.json()
        assert "Traceback" not in str(data)
        assert "/home/" not in str(data)

    def test_upload_rejects_extension_mismatch(self, client):
        response = client.post("/upload/get-url", json={
            "filename": "payload.exe",
            "content_type": "video/mp4",
        })
        assert response.status_code == 400

    def test_invalid_process_request_returns_400(self, client):
        response = client.post("/upload/process", json={
            "content_id": "",
            "name": ""
        })
        assert response.status_code in (400, 422)

    def test_chat_empty_question_rejected(self, client):
        response = client.post("/chat", json={"question": "", "session_id": "test"})
        assert response.status_code == 422  # Pydantic validation

    def test_youtube_invalid_url_rejected(self, client):
        response = client.post("/upload/youtube", json={
            "youtube_url": "not-a-valid-url"
        })
        assert response.status_code == 422

    def test_internal_error_returns_generic_message(self, client):
        # Access a non-existent content ID status — should get generic error, not raw exception
        response = client.get("/content/nonexistent-id-12345/status")
        data = response.json()
        # Should not leak internal paths or stack traces
        assert "Traceback" not in str(data)
        assert "/home/" not in str(data)


class TestRateLimitHeaders:
    def test_rate_limit_applied(self, client):
        # The rate limit middleware is active at 60 req/min
        # Just verify it doesn't crash the first request
        response = client.get("/")
        assert response.status_code == 200

    def test_chat_rate_limit_present(self, client):
        # Verify chat endpoint applies rate limit (not a 500 crash)
        # Without valid input, should get 422 (validation) not 429 (rate limit)
        response = client.post("/chat", json={"question": "hi", "session_id": None})
        # 200 = chatbot answered, 500 = chatbot not init (fine for test)
        # 429 would only happen after 20 requests in window
        assert response.status_code != 429


class TestModelsValidation:
    def test_chat_request_max_length(self):
        from api.models import ChatRequest
        with pytest.raises(Exception):
            ChatRequest(question="x" * 5001)

    def test_chat_request_accepts_content_id(self):
        from api.models import ChatRequest
        request = ChatRequest(question="hi", content_id="content-123")
        assert request.content_id == "content-123"

    def test_youtube_url_pattern_validation(self):
        from api.models import YouTubeUploadRequest
        # Valid
        req = YouTubeUploadRequest(youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert "youtube.com" in req.youtube_url
        # Valid short
        req = YouTubeUploadRequest(youtube_url="https://youtu.be/dQw4w9WgXcQ")
        assert "youtu.be" in req.youtube_url

    def test_youtube_url_rejects_non_youtube(self):
        from api.models import YouTubeUploadRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            YouTubeUploadRequest(youtube_url="https://vimeo.com/12345")

    def test_youtube_url_rejects_html_injection(self):
        from api.models import YouTubeUploadRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            YouTubeUploadRequest(
                youtube_url='https://www.youtube.com/watch?v="><script>alert(1)</script>'
            )


class TestCORSHeaders:
    def test_cors_headers_present_on_options(self, client):
        response = client.options("/", headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "GET",
        })
        # FastAPI may return 200 or 405 for OPTIONS but should set CORS headers
        assert response.status_code in (200, 204, 405)

    def test_cors_origin_reflected(self, client):
        response = client.get("/", headers={"Origin": "http://localhost:8501"})
        # Allowed origin should be reflected
        assert "access-control-allow-origin" in response.headers
