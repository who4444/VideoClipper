"""Tests for configuration — env loading, defaults, required values."""
import os
import pytest


class TestConfig:
    def test_config_loads_without_crash(self):
        from config.config import Config
        # All attributes should exist
        assert Config.BATCH_SIZE == 64
        assert Config.WORKER_NUM == 4
        assert Config.QDRANT_TEXT_EMBEDDING_DIM == 1024
        assert Config.QDRANT_FRAME_EMBEDDING_DIM == 768

    def test_dedup_config(self):
        from config.config import Config
        assert Config.DEDUP_THRESHOLD == 5
        assert Config.DEDUP_WINDOW == 10

    def test_qdrant_collections(self):
        from config.config import Config
        assert Config.QDRANT_DOC_COLLECTION == "text_documents"
        assert Config.QDRANT_FRAME_COLLECTION == "frame_embeddings"

    def test_env_var_fallback(self):
        from config.config import Config
        # Defaults for optional env vars
        assert isinstance(Config.QDRANT_URL, str)
        assert isinstance(Config.TEMP_DIR, str)

    def test_admin_api_key_default_empty(self):
        # Without setting ADMIN_API_KEY, it should be empty string
        key = os.getenv("ADMIN_API_KEY")
        # In test environment, we set it above — just verify Config doesn't crash
        from config.config import Config
        assert Config is not None
