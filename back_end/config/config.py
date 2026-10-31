import os
from dotenv import load_dotenv
load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:

    # Processing:
    BATCH_SIZE = 64
    WORKER_NUM = 4
    DEDUP_THRESHOLD = 5  # Hamming distance threshold for duplicate detection
    DEDUP_WINDOW = 10   # Number of recent hashes to compare against
    DISABLE_AUDIO_TRANSCRIPTION: bool = _env_bool("DISABLE_AUDIO_TRANSCRIPTION", False)
    DISABLE_FRAME_EXTRACTION: bool = _env_bool("DISABLE_FRAME_EXTRACTION", False)

    # Paths
    TEMP_DIR: str = "tmp"

    # CLIP configs
    CLIP_MODEL_NAME = 'ViT-B-16-SigLIP-512'
    CLIP_PRETRAINED = 'webli'

    # Qdrant configs
    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_DOC_COLLECTION: str = "text_documents"  
    QDRANT_FRAME_COLLECTION: str = "frame_embeddings"  
    QDRANT_TEXT_EMBEDDING_DIM: int = 1024  
    QDRANT_FRAME_EMBEDDING_DIM: int = 768
    
    # Supabase configuration
    SUPABASE_URL = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
    SUPABASE_BUCKET_NAME = os.getenv("SUPABASE_BUCKET_NAME", "video-qa-bucket")

    # DeepSeek configuration
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    # PostgreSQL configuration
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
    POSTGRES_DB = os.getenv("POSTGRES_DB", "")
    POSTGRES_USER = os.getenv("POSTGRES_USER", "")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")

    # RAG configuration
    RAG_BM25_WEIGHT: float = float(os.getenv("RAG_BM25_WEIGHT", "0.5"))
    RAG_DENSE_WEIGHT: float = float(os.getenv("RAG_DENSE_WEIGHT", "0.5"))
    RAG_RERANKER_TOP_K: int = int(os.getenv("RAG_RERANKER_TOP_K", "3"))
    RAG_RETRIEVER_TOP_K: int = int(os.getenv("RAG_RETRIEVER_TOP_K", "10"))
    RAG_MIN_FRAME_SCORE: float = float(os.getenv("RAG_MIN_FRAME_SCORE", "0.15"))

    # Other configurations
    VIDEO_KEYFRAME_FPS: float = 1.0  # Extract 1 frame per second
    MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES", str(1024 ** 3)))
    MAX_VIDEO_DURATION_SECONDS: int = int(
        os.getenv("MAX_VIDEO_DURATION_SECONDS", "7200")
    )
    PROCESSING_TIMEOUT_SECONDS: int = int(
        os.getenv("PROCESSING_TIMEOUT_SECONDS", "900")
    )
    STUCK_TASK_MINUTES: int = int(os.getenv("STUCK_TASK_MINUTES", "120"))
    STORE_MEMORY_EMBEDDINGS: bool = _env_bool("STORE_MEMORY_EMBEDDINGS", False)
