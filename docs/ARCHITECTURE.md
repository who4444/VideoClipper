# WhoLM — Architecture & Module Documentation

> Multimodal Video & Document Q&A System with Hybrid RAG

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Directory Structure](#3-directory-structure)
4. [Module Deep-Dive](#4-module-deep-dive)
   - [4.1 API Layer (`api/`)](#41-api-layer-api)
   - [4.2 Database Layer (`database/`)](#42-database-layer-database)
   - [4.3 Ingestion Pipeline (`ingestion/`)](#43-ingestion-pipeline-ingestion)
   - [4.4 Services Layer (`services/`)](#44-services-layer-services)
   - [4.5 Evaluation Framework (`evaluation/`)](#45-evaluation-framework-evaluation)
   - [4.6 Configuration (`config/`)](#46-configuration-config)
   - [4.7 Tests (`tests/`)](#47-tests-tests)
5. [Data Models](#5-data-models)
   - [5.1 PostgreSQL Schema](#51-postgresql-schema)
   - [5.2 Qdrant Collections](#52-qdrant-collections)
   - [5.3 Pydantic API Models](#53-pydantic-api-models)
6. [API Reference](#6-api-reference)
7. [Processing Pipelines](#7-processing-pipelines)
   - [7.1 Video Processing Flow](#71-video-processing-flow)
   - [7.2 Document Processing Flow](#72-document-processing-flow)
   - [7.3 RAG Query Flow](#73-rag-query-flow)
8. [RAG Pipeline Details](#8-rag-pipeline-details)
9. [Deployment](#9-deployment)
10. [Configuration Reference](#10-configuration-reference)
11. [Evaluation System](#11-evaluation-system)
12. [Rate Limiting](#12-rate-limiting)
13. [Security](#13-security)
14. [Known Issues](#14-known-issues)

---

## 1. Project Overview

WhoLM is a multimodal Retrieval-Augmented Generation (RAG) system that enables question-answering over videos and documents. It combines dense vector embeddings, sparse BM25 keyword retrieval, cross-encoder reranking, and DeepSeek as the answer-generation LLM.

**Tech stack:**

| Layer | Technology |
|-------|------------|
| API Framework | FastAPI (Python) |
| Vector Database | Qdrant v1.12.5 |
| Relational Database | PostgreSQL 15 + pgvector |
| LLM | DeepSeek (OpenAI-compatible API) |
| Text Embeddings | BGE-M3 (1024-dim) |
| Vision Embeddings | CLIP ViT-B-16-SigLIP (768-dim) |
| Audio Transcription | Whisper large-v3 (via stable-ts) |
| Reranker | BGE-Reranker-v2-M3 (cross-encoder) |
| Sparse Retrieval | BM25Okapi (via rank-bm25) |
| Frontend | Streamlit |
| Containerization | Docker Compose |
| File Storage | Supabase |

**Core capabilities:**
- Video QA with timestamp-cited answers (YouTube + uploads)
- Document QA (PDF, DOCX, TXT)
- Hybrid retrieval: BM25 + dense embeddings fused with configurable weights
- Cross-encoder reranking for result refinement
- Multi-turn conversations with persistent session memory
- LLM-as-judge evaluation framework (retrieval + generation metrics)

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        FRONTEND (Streamlit)                   │
│                        Port 8501                              │
└──────────────────────────┬───────────────────────────────────┘
                           │ HTTP
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                     BACKEND (FastAPI)                         │
│                        Port 8000                              │
│                                                               │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────────────┐    │
│  │  Routes  │  │ Rate Limiter │  │  Background Tasks    │    │
│  │ (13 ep)  │  │ (middleware) │  │  (video/doc process) │    │
│  └────┬─────┘  └──────────────┘  └──────────┬───────────┘    │
│       │                                      │                │
│       ▼                                      ▼                │
│  ┌──────────────────────────────────────────────────────┐    │
│  │                   WhoLM Chatbot                       │    │
│  │  ┌──────────┐  ┌──────────────┐  ┌───────────────┐  │    │
│  │  │  Memory  │  │ RAG Pipeline │  │ DeepSeek Client│  │    │
│  │  └────┬─────┘  └──────┬───────┘  └───────────────┘  │    │
│  └───────┼───────────────┼─────────────────────────────┘    │
│          │               │                                   │
└──────────┼───────────────┼───────────────────────────────────┘
           │               │
    ┌──────▼──────┐  ┌─────▼──────────────────────────┐
    │  PostgreSQL │  │         Qdrant                  │
    │  + pgvector │  │  ┌──────────┐ ┌─────────────┐  │
    │             │  │  │  text_   │ │   frame_     │  │
    │  messages   │  │  │documents │ │ embeddings   │  │
    │  contexts   │  │  └──────────┘ └─────────────┘  │
    │  uploads    │  │  ┌──────────┐ ┌─────────────┐  │
    └─────────────┘  │  │conversat-│ │  context    │  │
                     │  │  ions    │ │  contexts   │  │
                     │  └──────────┘ └─────────────┘  │
                     └────────────────────────────────┘
```

**Data flow summary:**

1. **Ingestion**: User uploads file or provides YouTube URL → Background task downloads → Audio transcribed (Whisper) + frames extracted (FFmpeg) + text chunked → Embeddings generated (BGE-M3 + CLIP) → Stored in Qdrant + BM25 index
2. **Query**: User sends question → Query encoded (BGE-M3 + CLIP text) → Dense search in Qdrant (text + frame collections) → BM25 keyword search → Score clipping + weighted fusion → Cross-encoder rerank (top-3) → Context built → DeepSeek generates answer with citations
3. **Memory**: Messages stored in PostgreSQL with optional pgvector embeddings → Short-term cache (deque, 50 per session) → Context persisted for multi-turn conversations

---

## 3. Directory Structure

```
VideoQAAI/
├── README.md
├── bugs.txt
├── assets/                              # Demo media files
├── qdrant_storage/                      # Qdrant persistent data
├── docs/
│   └── ARCHITECTURE.md                  # This document
├── back_end/
│   ├── main.py                          # Entry point
│   ├── requirements.txt                 # Python dependencies
│   ├── Dockerfile                       # Backend container
│   ├── docker-compose.yml               # Full stack orchestration
│   ├── .env / .env.example              # Environment config
│   ├── api/
│   │   ├── __init__.py                  # FastAPI app factory
│   │   ├── routes.py                    # 13 API endpoints
│   │   ├── models.py                    # Pydantic request/response
│   │   └── rate_limiter.py              # Sliding-window middleware
│   ├── config/
│   │   └── config.py                    # All config constants
│   ├── database/
│   │   ├── postgres.py                  # PostgreSQL + pgvector
│   │   └── qdrant.py                    # Qdrant client wrapper
│   ├── ingestion/
│   │   ├── processing_functions.py      # Video/doc orchestrator
│   │   ├── vector_ingester.py           # Embedding → Qdrant pusher
│   │   ├── embeddings/
│   │   │   ├── text_encoder.py          # BGE-M3 encoder
│   │   │   └── frame_encoder.py         # CLIP encoder + DataLoader
│   │   └── processing/
│   │       ├── video_processing/
│   │       │   ├── audio_processor.py   # Whisper transcription
│   │       │   └── frame_processor.py   # FFmpeg extraction + dedup
│   │       └── document_processing/
│   │           └── document_processor.py # PDF/DOCX/TXT parser
│   ├── services/
│   │   ├── chatbot/
│   │   │   ├── chatbot_with_memory.py   # WhoLM main class
│   │   │   ├── gemini_client.py         # DeepSeek LLM wrapper
│   │   │   ├── memory.py                # ConversationMemory
│   │   │   └── prompts/
│   │   │       ├── video_prompts.py     # Video RAG system prompt
│   │   │       └── document_prompts.py  # Document RAG prompt
│   │   ├── rag/
│   │   │   ├── qdrant_rag_pipeline.py   # Query orchestration
│   │   │   ├── hybrid_retriever.py      # BM25 + dense fusion
│   │   │   ├── bm25_index.py            # BM25 with persistence
│   │   │   ├── context_builder.py       # Result → text formatting
│   │   │   └── reranker.py              # Cross-encoder rerank
│   ├── evaluation/
│   │   ├── run_evaluation.py            # CLI evaluation runner
│   │   ├── retrieval_metrics.py         # P@K, R@K, MRR, NDCG
│   │   ├── generation_metrics.py        # Faithfulness + relevance
│   │   └── eval_dataset.json            # Evaluation question set
│   └── tests/
│       ├── test_api.py                  # 12 API tests
│       ├── test_bm25_index.py           # 17 BM25 tests
│       ├── test_config.py               # 6 config tests
│       └── test_rate_limiter.py         # 6 rate limiter tests
└── front_end/
    ├── app.py                           # Streamlit main UI
    ├── video_player.py                  # HTML video component
    ├── requirements.txt
    ├── Dockerfile
    └── run.sh
```

---

## 4. Module Deep-Dive

### 4.1 API Layer (`api/`)

#### `api/__init__.py` — App Factory

Exports the FastAPI `app` instance built by `create_app()`:

```python
def create_app() -> FastAPI:
    app = FastAPI(title="WhoLM API", version="1.0.0")
    app.add_middleware(CORSMiddleware, ...)       # Configurable origins
    app.add_middleware(RateLimitMiddleware, ...)   # 60 req/min global
    app.include_router(router)
    return app
```

- CORS origins from `CORS_ORIGINS` env (default: `http://localhost:8501`)
- Global rate limit middleware applies before any route handler
- Lazy singleton pattern for heavy resources (WhoLM chatbot, PostgresDB)

#### `api/routes.py` — 13 Endpoints

See [Section 6 — API Reference](#6-api-reference) for full endpoint details.

Key design decisions:
- **Lazy init**: Models (CLIP, BGE, Whisper, DeepSeek) load on first request, not at import time, via `_get_chatbot()` singleton.
- **Background tasks**: Video/document processing runs in FastAPI `BackgroundTasks`, not blocking request/response.
- **Error sanitization**: `_internal_error()` logs full traceback internally, returns generic message to client.
- **Admin gating**: `X-Admin-Key` header required for admin endpoints; empty env var disables them with HTTP 501.
- **Content state machine**: `pending_upload` → `downloading` → `processing` → `completed` | `failed`. Stuck tasks (processing > 30 min) auto-recovered to `failed` on startup.

#### `api/models.py` — Pydantic Schemas

| Model | Purpose |
|-------|---------|
| `ChatRequest` | Question (1-5000 chars) + optional `session_id` |
| `ChatResponse` | Answer, sources, context_used, session_id, error |
| `UploadResponse` | Success status, message, content_id |
| `SupabaseUploadRequest` | Filename + content_type for presigned URL |
| `ProcessRequest` | content_id + name for processing trigger |
| `YouTubeUploadRequest` | youtube_url with regex validation |

#### `api/rate_limiter.py` — Two-Tier Rate Limiting

```
Tier 1 (Global Middleware):  60 req/min per client IP
Tier 2 (Chat Endpoint):      20 req/min per client IP
```

- Sliding window algorithm: stores timestamps per IP, evicts entries older than window
- Uses `time.monotonic()` for clock accuracy
- Single-process only — not distributed (no Redis dependency)
- `chat_limiter` decorator called explicitly in `/chat` handler

---

### 4.2 Database Layer (`database/`)

#### `database/postgres.py` — `PostgresDB`

Threaded connection pool (1-5 connections) with psycopg2. Three tables:

**Schema:**

```
messages
  id              SERIAL PRIMARY KEY
  message_id      VARCHAR UNIQUE
  session_id      VARCHAR
  role            VARCHAR          -- 'user' | 'assistant' | 'system'
  content         TEXT
  timestamp       TIMESTAMP
  metadata        JSONB
  embedding       VECTOR(1024)     -- stored for future semantic search
  created_at      TIMESTAMP

conversation_contexts
  id              SERIAL PRIMARY KEY
  session_id      VARCHAR UNIQUE
  user_id         VARCHAR
  topic           TEXT
  last_activity   TIMESTAMP
  preferences     JSONB
  custom_data     JSONB
  embedding       VECTOR(1024)
  created_at      TIMESTAMP
  updated_at      TIMESTAMP

content_uploads
  id              SERIAL PRIMARY KEY
  content_id      VARCHAR UNIQUE
  name            TEXT
  content_type    VARCHAR          -- 'video' | 'document' | 'youtube_video'
  storage_path    VARCHAR
  youtube_url     TEXT
  status          VARCHAR          -- 'pending_upload' | 'downloading' | 'processing' | 'completed' | 'failed'
  error           TEXT
  processing_result JSONB
  retry_count     INTEGER DEFAULT 0
  upload_time     TIMESTAMP
  updated_at      TIMESTAMP
```

Key methods:
- `recover_stuck_tasks(stuck_minutes)` — marks tasks stuck in `processing`/`downloading` > N minutes as `failed`
- `increment_retry_count(content_id)` — atomic retry counter
- `cleanup_old_sessions(days)` — removes expired sessions
- Safe migration: adds `retry_count` column if missing via `ALTER TABLE IF NOT EXISTS` check

#### `database/qdrant.py` — `QdrantDB`

Wraps `qdrant_client.QdrantClient`. Two content collections:

| Collection | Vector Dim | Distance | Sparse Vectors | Purpose |
|------------|-----------|----------|----------------|---------|
| `text_documents` | 1024 (BGE-M3) | Cosine | Yes (BM25) | Transcript chunks + document text chunks |
| `frame_embeddings` | 768 (CLIP) | Cosine | No | Video frame embeddings |

Key features:
- `search_both_collections()` — cross-modal search: encodes query with both BGE-M3 (text) and CLIP text encoder (frames), searches both collections, clips cosine scores to [0, 1] without forcing the top hit to 1.0
- `search_with_filter()` — client-side metadata filtering
- Batch search, point retrieval by ID, deletion, collection clearing
- Auto-creates collections on first use if they don't exist

---

### 4.3 Ingestion Pipeline (`ingestion/`)

#### `ingestion/processing_functions.py` — Processing Orchestrator

Two main entry points:

```
process_video_upload(file_path, video_name, content_id, rag_pipeline)
process_document_upload(file_path, doc_name, content_id, rag_pipeline)
```

Both return `{"success": True/False, ...}` and use a thread-safe `_processing_status` dict for status polling via `get_processing_status(content_id)`.

**Video processing steps (sequential):**
1. Extract audio → Whisper transcription with paragraph grouping
2. Extract keyframes at 1 fps via FFmpeg → perceptual hash dedup
4. Encode transcript chunks with BGE-M3 → push to Qdrant `text_documents`
5. Encode frames with CLIP → push to Qdrant `frame_embeddings`
6. Add transcript chunks to BM25 index

**Document processing steps:**
1. Parse PDF (PyMuPDF) / DOCX (python-docx) / TXT
2. Chunk via `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`
3. Encode chunks with BGE-M3 → push to Qdrant `text_documents`
4. Add chunks to BM25 index

#### `ingestion/vector_ingester.py` — `VectorIngester`

Pushes embeddings to Qdrant. Key methods:

- `push_video_transcript(chunks, embeddings, video_id)` — rich metadata: `{modality: "text", type: "transcript", video_id, text, start_time, end_time, chunk_index, doc_id}`
- `push_document_embeddings(chunks, embeddings, doc_id)` — metadata: `{modality: "text", type: "document", text, chunk_index, doc_id}`
- `push_frame_embeddings(frame_paths, embeddings, video_id)` — metadata: `{modality: "visual", frame_path, video_id, frame_num, timestamp, doc_id}`
- MD5-based point ID generation from content hash
- Batched upserts via Qdrant's `upsert_points`

#### `ingestion/embeddings/text_encoder.py`

```python
model = AutoModel.from_pretrained("BAAI/bge-m3")
def encode_texts(texts: List[str]) -> np.ndarray  # (N, 1024)
```
Returns L2-normalized dense vectors. Uses mean pooling over last hidden state. Runs on GPU if available.

#### `ingestion/embeddings/frame_encoder.py` — CLIP Encoder

Model: `ViT-B-16-SigLIP-512` pretrained on `webli` (via open-clip-torch).

- `FrameDataset`: Custom torch Dataset that reads frames, applies CLIP transforms, extracts metadata from filename pattern
- `FrameEncoder.process_single_video()`: Creates DataLoader with batch_size=64, workers=4, encodes all frames, returns `(video_id, frame_paths, frame_nums, timestamps, embeddings)`
- Custom collate function for batching

#### `ingestion/processing/video_processing/audio_processor.py`

Uses `stable-ts` with `faster-whisper` backend (large-v3 model):
- `transcribe_audio(audio_path)` → word-level timestamp segments
- `group_into_paragraphs(segments, min_chars=600)` — merges short segments into coherent chunks suitable for RAG retrieval

#### `ingestion/processing/video_processing/frame_processor.py`

- `extract_frames(video_path, fps=1.0)` — runs `ffmpeg -vf fps=1` to extract 1 frame per second
- `remove_dupes(frame_paths, threshold=5, window=10)` — perceptual hash (phash) deduplication with sliding window: compares each frame against the last `window` unique frames, discards near-duplicates within Hamming distance `threshold`

#### `ingestion/processing/document_processing/document_processor.py`

| Format | Parser | Notes |
|--------|--------|-------|
| PDF | PyMuPDF (`fitz`) | Extracts text page-by-page |
| DOCX | `python-docx` | Extracts paragraph text |
| TXT | Built-in `open()` | Reads raw text |

Chunking via langchain's `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.

---

### 4.4 Services Layer (`services/`)

#### `services/chatbot/chatbot_with_memory.py` — `WhoLM` Main Class

The central orchestrator. Initialized once as singleton.

```
__init__(qdrant_url, short_term_limit=50, max_session_age_days=30)
├── self.memory = ConversationMemory(...)
├── self.rag_pipeline = QdrantRAGPipeline(...)
└── self.system_prompts = {video, document, general}

chat(session_id, user_input, content_type="general")
├── Ensure session exists
├── Add user message to memory
├── Get last 6 messages as conversation history
├── Enhance query: history + current question
├── Query RAG pipeline → get relevant chunks + frames
├── Build context from RAG results
├── Generate response via DeepSeek (with system prompt + context)
├── Add assistant response to memory
└── Return {answer, sources, context_used, session_id}
```

Other methods: `start_conversation`, `get_conversation_history`, `update_context`, `end_session`, `cleanup_old_sessions`.

#### `services/chatbot/gemini_client.py`

Uses an OpenAI-compatible DeepSeek client with configurable `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL`. Handles prompt formatting with system+context+query structure and response parsing.

#### `services/chatbot/memory.py` — `ConversationMemory`

Two-tier memory architecture:

```
Short-term: in-RAM collections.deque (50 messages per session, FIFO eviction)
Long-term:  PostgreSQL messages table for durable history and restart recovery
```

Dataclasses:
```python
@dataclass
class Message:
    message_id: str
    session_id: str
    role: str          # "user" | "assistant" | "system"
    content: str
    timestamp: datetime
    metadata: Dict
    embedding: Optional[np.ndarray]

@dataclass
class ConversationContext:
    session_id: str
    user_id: Optional[str]
    topic: Optional[str]
    last_activity: datetime
    preferences: Dict
    custom_data: Dict
```

Key methods:
- `start_session(session_id, user_id)` — creates new context entry
- `add_message(session_id, role, content)` — pushes to short-term deque + persists to Postgres with embedding
- `get_recent_messages(session_id, limit)` — from short-term deque
- `get_session_history(session_id)` — full history from Postgres
- `search_similar_messages(session_id, query, limit)` — pgvector cosine similarity
- `update_context(session_id, updates)` — merges into JSONB preferences
- `cleanup_old_sessions(days)` — removes stale entries from Postgres
- `export_conversation(session_id, filepath)` — JSON serialization

#### `services/rag/qdrant_rag_pipeline.py` — Core RAG Engine

Orchestrates the full query→retrieval→rerank pipeline. See [Section 8](#8-rag-pipeline-details) for detailed flow.

#### `services/rag/hybrid_retriever.py` — Score Fusion

Weighted combination of BM25 (lexical) and dense (semantic) retrieval results.

```
CombinedScore = BM25_weight * norm_BM25_score + Dense_weight * norm_Dense_score
```

- Both score sets independently min-max normalized to [0, 1] before fusion
- Configurable weights (default: 0.5/0.5)
- Supports BM25-only and dense-only fallback modes
- BM25 index auto-persisted to disk, auto-loaded on init

#### `services/rag/bm25_index.py` — BM25 with Persistence

Index built on `rank_bm25.BM25Okapi` with key optimizations:

- **Dirty-flag batching**: Incremental adds buffered in pending list. Full rebuild only when pending count ≥ `batch_threshold` (50) or when retrieve() is called. Avoids O(n) rebuild per single document add.
- **Pickle persistence**: Index serialized to `bm25_data/bm25_index.pkl`. Auto-loads on startup if file exists.
- **Deduplication**: Checks both committed and pending sets before adding duplicate doc_ids.
- **Tokenizer**: Lowercase + punctuation removal + single-char token filter.

Properties:
```python
bm25_ready: bool     # Index has documents and is queryable
bm25_doc_count: int  # Total committed + pending documents
```

#### `services/rag/reranker.py`

Cross-encoder reranker: `BAAI/bge-reranker-v2-m3` via `FlagEmbedding.FlagReranker`.

- Lazy-loaded singleton — loads on first call
- Auto-detects CUDA vs CPU
- `reranker(query, texts, top_k)` → re-ranks candidate texts by relevance, returns top-k text strings

#### `services/rag/context_builder.py`

Builds formatted context string from RAG results for LLM prompt injection:

- Routes by modality (`text` vs `visual`)
- Formats transcript timestamps as `MM:SS`
- Extracts citation IDs
- `include_score` flag for debugging

#### Visual citations

Frame captioning is not currently implemented. Frames are retrieved with CLIP and cited by video name, frame number, and timestamp. Raw temporary file paths are not returned to clients.

---

### 4.5 Evaluation Framework (`evaluation/`)

See [Section 11 — Evaluation System](#11-evaluation-system) for full details.

---

### 4.6 Configuration (`config/`)

See [Section 10 — Configuration Reference](#10-configuration-reference) for all parameters.

---

### 4.7 Tests (`tests/`)

| File | Tests | Coverage |
|------|-------|----------|
| `test_api.py` | 12 | Health check, admin auth (401/501), error sanitization, CORS headers, rate limit responses, Pydantic model validation |
| `test_bm25_index.py` | 17 | Build, retrieve, empty index, dirty flag/batching, dedup on add, persistence roundtrip, tokenization edge cases, metadata retrieval |
| `test_config.py` | 6 | Default values, RAG weight normalization logic, dedup parameters, collection names, env fallback behavior |
| `test_rate_limiter.py` | 6 | Within-limit pass, over-limit block (429), independent client tracking, window expiration, request count reset |

---

## 5. Data Models

### 5.1 PostgreSQL Schema

```
messages
├── id                   SERIAL PRIMARY KEY
├── message_id           VARCHAR UNIQUE NOT NULL
├── session_id           VARCHAR NOT NULL
├── role                 VARCHAR NOT NULL           -- 'user' | 'assistant' | 'system'
├── content              TEXT NOT NULL
├── timestamp            TIMESTAMP WITH TIME ZONE
├── metadata             JSONB
├── embedding            VECTOR(1024)              -- BGE-M3 embedding
└── created_at           TIMESTAMP WITH TIME ZONE

Indexes:
  - idx_messages_session ON (session_id, timestamp)
  - idx_messages_embedding ON embedding USING ivfflat

conversation_contexts
├── id                   SERIAL PRIMARY KEY
├── session_id           VARCHAR UNIQUE NOT NULL
├── user_id              VARCHAR
├── topic                TEXT
├── last_activity        TIMESTAMP
├── preferences          JSONB
├── custom_data          JSONB
├── embedding            VECTOR(1024)
├── created_at           TIMESTAMP
└── updated_at           TIMESTAMP

content_uploads
├── id                   SERIAL PRIMARY KEY
├── content_id           VARCHAR UNIQUE NOT NULL
├── name                 TEXT
├── content_type         VARCHAR       -- 'video' | 'document' | 'youtube_video'
├── storage_path         VARCHAR
├── youtube_url          TEXT
├── status               VARCHAR       -- state machine (see below)
├── error                TEXT
├── processing_result    JSONB
├── retry_count          INTEGER DEFAULT 0
├── upload_time          TIMESTAMP
└── updated_at           TIMESTAMP
```

**Content upload state machine:**

```
pending_upload → downloading → processing → completed
                                          → failed
failed + retry → processing (max 3 retries)
processing/downloading + stuck > 30 min → failed (auto-recovery on startup)
```

### 5.2 Qdrant Collections

**`text_documents`** (1024-dim Cosine + sparse vectors):
```json
// Transcript chunk
{
  "modality": "text",
  "type": "transcript",
  "video_id": "<uuid>",
  "text": "chunk text...",
  "start_time": 12.5,
  "end_time": 45.2,
  "chunk_index": 3,
  "doc_id": "<md5_hash>"
}

// Document chunk
{
  "modality": "text",
  "type": "document",
  "text": "chunk text...",
  "chunk_index": 1,
  "doc_id": "<md5_hash>"
}
```

**`frame_embeddings`** (768-dim Cosine):
```json
{
  "modality": "visual",
  "frame_path": "/tmp/frames/frame_0042.jpg",
  "video_id": "<uuid>",
  "frame_num": 42,
  "timestamp": 42.0,
  "doc_id": "<md5_hash>"
}
```

Chat messages and session contexts are stored in PostgreSQL, not Qdrant.

### 5.3 Pydantic API Models

```python
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=5000)
    session_id: Optional[str] = Field(default=None, max_length=255)

class ChatResponse(BaseModel):
    success: bool
    answer: Optional[str] = None
    sources: List[Dict] = []
    context_used: Optional[str] = None
    session_id: Optional[str] = None
    error: Optional[str] = None

class UploadResponse(BaseModel):
    success: bool
    message: str
    content_id: Optional[str] = None
    error: Optional[str] = None

class SupabaseUploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=500)
    content_type: str = Field(..., max_length=255)

class ProcessRequest(BaseModel):
    content_id: str = Field(..., max_length=255)
    name: str = Field(..., min_length=1, max_length=500)

class YouTubeUploadRequest(BaseModel):
    youtube_url: str = Field(
        ...,
        min_length=10,
        max_length=500,
        pattern=r"^https?://(www\.)?(youtube\.com|youtu\.be)/.+"
    )
```

---

## 6. API Reference

### Core Endpoints

| # | Method | Path | Auth | Description |
|---|--------|------|------|-------------|
| 1 | `GET` | `/` | None | Health check. Returns `{message, version}` |
| 2 | `POST` | `/chat` | Rate limit (20/min) | Main Q&A endpoint. Body: `{question, session_id?}` → `{success, answer, sources, context_used, session_id}` |
| 3 | `GET` | `/chat/history/{session_id}` | None | Full conversation history for session |
| 4 | `GET` | `/sessions` | None | List all active sessions with metadata |

### Upload Endpoints

| # | Method | Path | Auth | Description |
|---|--------|------|------|-------------|
| 5 | `POST` | `/upload/get-url` | None | Generate Supabase presigned upload URL. Body: `{filename, content_type}` → `{upload_url, storage_path, content_id, expires_in}` |
| 6 | `POST` | `/upload/process` | None | Trigger processing of uploaded file. Body: `{content_id, name}` |
| 7 | `POST` | `/upload/youtube` | None | Download + process YouTube video. Body: `{youtube_url}` |

### Content Management

| # | Method | Path | Auth | Description |
|---|--------|------|------|-------------|
| 8 | `GET` | `/content` | None | List all uploaded content with status |
| 9 | `GET` | `/content/{content_id}/status` | None | Get processing status for content |
| 10 | `DELETE` | `/content/{content_id}` | None | Delete content from Postgres |
| 11 | `POST` | `/content/{content_id}/retry` | None | Retry failed/stuck processing (max 3 attempts) |

### Admin Endpoints

| # | Method | Path | Auth | Description |
|---|--------|------|------|-------------|
| 12 | `POST` | `/admin/rebuild-bm25` | `X-Admin-Key` header | Rebuild BM25 index from Qdrant text_documents |
| 13 | `GET` | `/admin/rag-stats` | `X-Admin-Key` header | RAG pipeline statistics (doc counts, BM25 size, weights) |

**Admin auth behavior:**
- `ADMIN_API_KEY` env var empty → admin endpoints return HTTP 501 (disabled)
- `ADMIN_API_KEY` set but `X-Admin-Key` header missing/wrong → HTTP 401
- `ADMIN_API_KEY` set and `X-Admin-Key` matches → normal response

**Error responses:**
- 400: Invalid request (unsupported file type, invalid YouTube URL, bad status transition)
- 401: Unauthorized (bad admin key)
- 404: Resource not found (content not found, session not found)
- 429: Rate limit exceeded
- 500: Internal error (error message sanitized, full traceback logged)
- 501: Admin API not configured
- 503: Database not available

**Source format returned by `/chat`:**
```json
{
  "sources": [
    {
      "type": "Transcript",
      "source": "video_uuid",
      "time": "1:23 - 2:45",
      "content": "transcript excerpt...",
      "metadata": {...}
    },
    {
      "type": "Frame",
      "source": "video_uuid (Frame 42)",
      "time": "0:42",
      "frame_num": 42,
      "metadata": {...}
    },
    {
      "type": "Document",
      "source": "doc_uuid",
      "content": "document excerpt...",
      "metadata": {...}
    }
  ]
}
```

---

## 7. Processing Pipelines

### 7.1 Video Processing Flow

```
Upload/YouTube URL
    │
    ▼
┌─────────────────────────────────────────────────────┐
│ 1. Download                                         │
│    Supabase: download to temp file                   │
│    YouTube: yt-dlp -f best[height<=720]             │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│ 2. Audio Processing                                 │
│    - Extract audio track from video                  │
│    - Transcribe with Whisper large-v3 (stable-ts)   │
│    - Group segments into paragraphs (≥600 chars)    │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│ 3. Frame Processing                                 │
│    - Extract frames at 1 fps (ffmpeg -vf fps=1)    │
│    - Deduplicate with perceptual hash (phash)       │
│    - Encode frames with CLIP ViT-B-16-SigLIP       │
└──────────────────────┬──────────────────────────────┘
                       │
           ┌───────────┴───────────┐
           ▼                       ▼
┌──────────────────┐    ┌──────────────────────┐
│ 4a. Text Indexing │    │ 4b. Frame Indexing    │
│                    │    │                       │
│ Encode transcript  │    │ Push CLIP embeddings  │
│ chunks with BGE-M3 │    │ to Qdrant             │
│ (1024-dim)         │    │ frame_embeddings      │
│                    │    │ collection            │
│ Push to Qdrant     │    │                       │
│ text_documents     │    └──────────────────────┘
│ collection         │
│                    │
│ Add to BM25 index  │
└──────────────────┘
                       │
                       ▼
                 Status: "completed"
```

**Time estimates:** ~2-5 minutes for a 10-minute video depending on GPU availability.

### 7.2 Document Processing Flow

```
Upload (PDF/DOCX/TXT)
    │
    ▼
┌─────────────────────────────────────────────────────┐
│ 1. Download from Supabase to temp file              │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│ 2. Parse & Chunk                                    │
│    PDF:  PyMuPDF (fitz) page-by-page                │
│    DOCX: python-docx paragraphs                     │
│    TXT:  raw read                                   │
│    → RecursiveCharacterTextSplitter                  │
│      chunk_size=1000, chunk_overlap=200             │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│ 3. Index                                            │
│    - Encode chunks with BGE-M3 (1024-dim)           │
│    - Push to Qdrant text_documents collection       │
│    - Add to BM25 index                              │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
                 Status: "completed"
```

### 7.3 RAG Query Flow

See [Section 8 — RAG Pipeline Details](#8-rag-pipeline-details).

---

## 8. RAG Pipeline Details

```
User Question: "What did the speaker say about neural networks?"
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ STEP 1: Query Encoding                               │
│                                                      │
│ Text encoder:  BGE-M3 → 1024-dim dense vector        │
│ Frame encoder: CLIP text encoder → 768-dim vector    │
└──────────────────────┬───────────────────────────────┘
                       │
           ┌───────────┴───────────┐
           ▼                       ▼
┌──────────────────┐    ┌──────────────────────┐
│ STEP 2a: Dense    │    │ STEP 2b: BM25         │
│ Retrieval         │    │ Retrieval             │
│                   │    │                       │
│ Qdrant search in: │    │ BM25Okapi over        │
│ - text_documents  │    │ text_documents        │
│ - frame_embeddings│    │ Tokenize → get_scores │
│                   │    │                       │
│ Per-collection    │    │ Return top 20          │
│ score normalization│   │ doc_ids + scores      │
│                   │    │                       │
│ Return top 10     │    │ Clip scores to [0,1]  │
│ each collection   │    │ scores to [0,1]       │
└────────┬──────────┘    └──────────┬───────────┘
         │                          │
         └──────────┬───────────────┘
                    ▼
┌──────────────────────────────────────────────────────┐
│ STEP 3: Hybrid Fusion                                │
│                                                      │
│ candidate_map{doc_id} = {                            │
│     dense_score: normalized [0,1],                   │
│     bm25_score:  normalized [0,1]                    │
│ }                                                    │
│                                                      │
│ final_score = 0.5 * dense + 0.5 * bm25               │
│                                                      │
│ Sort by final_score, take top 10                     │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│ STEP 4: Cross-Encoder Reranking                      │
│                                                      │
│ BGE-Reranker-v2-M3 scores (query, candidate_i)       │
│ → pairwise relevance scoring                         │
│ → Select top 3                                       │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│ STEP 5: Context Building                             │
│                                                      │
│ Format top-3 results as structured context:           │
│ [ID: abc123] [Transcript, 1:23-2:45] "text..."       │
│ [ID: def456] [Frame, 0:42] (Video: demo)         │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│ STEP 6: LLM Generation (DeepSeek)            │
│                                                      │
│ System prompt: "Answer only using provided context.  │
│                Cite sources with [ID].                │
│                Say 'I don't know' if not in context." │
│                                                      │
│ Input: sys_prompt + context + conversation_history   │
│        + user_question                               │
│                                                      │
│ Output: answer with citations + formatted sources    │
└──────────────────────────────────────────────────────┘
```

**Hybrid weight tuning:** `RAG_BM25_WEIGHT` and `RAG_DENSE_WEIGHT` in config.py control the fusion ratio. Both default to 0.5. Weights are automatically normalized so they sum to 1.0.

**Fallback behavior:**
- BM25 index empty → dense-only mode
- No Qdrant results + no BM25 results → "No relevant content found"
- Reranker unavailable → top-3 by hybrid score directly

**Collection-specific normalization:**
Dense scores are normalized per collection (text vs frame) before fusion to prevent one modality from dominating due to different score distributions.

---

## 9. Deployment

### Docker Compose (Recommended)

4 services on `wholm_network` bridge:

```
┌─────────────────────────────────────────────────────┐
│ Service: db                                         │
│ Image:   pgvector/pgvector:pg15                     │
│ Port:    5432                                       │
│ Volume:  db_data:/var/lib/postgresql/data           │
│ Health:  pg_isready                                 │
├─────────────────────────────────────────────────────┤
│ Service: qdrant                                     │
│ Image:   qdrant/qdrant:v1.12.5                      │
│ Port:    6333                                       │
│ Volume:  qdrant_data:/qdrant/storage                │
│ Health:  curl /healthz                              │
├─────────────────────────────────────────────────────┤
│ Service: backend                                    │
│ Build:   ./Dockerfile (Python 3.12-slim)            │
│ Port:    8000                                       │
│ Env:     POSTGRES_HOST=db, QDRANT_URL=http://...    │
│ Volume:  bm25_data:/app/bm25_data                   │
│ Depends: db (healthy) + qdrant (healthy)            │
│ Health:  HTTP GET /                                 │
├─────────────────────────────────────────────────────┤
│ Service: frontend                                   │
│ Build:   ../front_end/Dockerfile                    │
│ Port:    8501                                       │
│ Env:     BACKEND_URL=http://backend:8000            │
│ Depends: backend                                    │
└─────────────────────────────────────────────────────┘
```

Named volumes: `db_data`, `qdrant_data`, `bm25_data`.

### Startup Sequence

```bash
cd back_end
docker-compose up --build
```

1. `db` starts → health check passes
2. `qdrant` starts → health check passes
3. `backend` builds, waits for db + qdrant healthy, starts uvicorn
4. On startup: backend recovers stuck tasks (> 30 min in processing/downloading → failed)
5. `frontend` starts Streamlit on port 8501

### Manual Run

```bash
# Terminal 1 - Backend
cd back_end
uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2 - Frontend
cd front_end
streamlit run app.py
```

### Backend Dockerfile

- Base: `python:3.12-slim`
- System deps: `ffmpeg`, `git`
- Non-root user: `appuser`
- Layer caching: requirements.txt copied first
- CMD: `uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1`

---

## 10. Configuration Reference

All config in `back_end/config/config.py` via `Config` class. Environment variables loaded from `.env` via python-dotenv.

### Processing

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BATCH_SIZE` | 64 | Frames per batch for CLIP encoding |
| `WORKER_NUM` | 4 | DataLoader workers for frame encoding |
| `DEDUP_THRESHOLD` | 5 | Hamming distance threshold for frame dedup |
| `DEDUP_WINDOW` | 10 | Sliding window size for frame dedup |
| `VIDEO_KEYFRAME_FPS` | 1.0 | Frames extracted per second |

### CLIP (Vision Embeddings)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_IMAGE_SIZE` | (512, 512) | Input resize for CLIP |
| `CLIP_VECTOR_DIM` | 768 | Output embedding dimension |
| `CLIP_MODEL_NAME` | `ViT-B-16-SigLIP-512` | open-clip model |
| `CLIP_PRETRAINED` | `webli` | Pretrained weights |

### Qdrant

| Parameter | Default | Env Override |
|-----------|---------|-------------|
| `QDRANT_URL` | `http://localhost:6333` | `QDRANT_URL` |
| `QDRANT_DOC_COLLECTION` | `text_documents` | — |
| `QDRANT_FRAME_COLLECTION` | `frame_embeddings` | — |
| `QDRANT_TEXT_EMBEDDING_DIM` | 1024 | — |
| `QDRANT_FRAME_EMBEDDING_DIM` | 768 | — |

### RAG

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RAG_BM25_WEIGHT` | 0.5 | BM25 weight in hybrid fusion |
| `RAG_DENSE_WEIGHT` | 0.5 | Dense embedding weight in hybrid fusion |
| `RAG_RERANKER_TOP_K` | 3 | Results after cross-encoder reranking |
| `RAG_RETRIEVER_TOP_K` | 10 | Candidates before reranking |
| `RAG_MIN_FRAME_SCORE` | 0.15 | Minimum dense score for a visual candidate |

### DeepSeek

| Parameter | Default | Env Override |
|-----------|---------|-------------|
| `DEEPSEEK_API_KEY` | `""` | `DEEPSEEK_API_KEY` |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | `DEEPSEEK_MODEL` |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | `DEEPSEEK_BASE_URL` |

### Supabase

| Parameter | Default | Env Override |
|-----------|---------|-------------|
| `SUPABASE_URL` | `""` | `SUPABASE_URL` |
| `SUPABASE_KEY` | `""` | `SUPABASE_KEY` |
| `SUPABASE_BUCKET_NAME` | `video-qa-bucket` | `SUPABASE_BUCKET_NAME` |

### PostgreSQL

| Parameter | Default | Env Override |
|-----------|---------|-------------|
| `POSTGRES_HOST` | `localhost` | `POSTGRES_HOST` |
| `POSTGRES_PORT` | 5432 | `POSTGRES_PORT` |
| `POSTGRES_DB` | `""` | `POSTGRES_DB` |
| `POSTGRES_USER` | `""` | `POSTGRES_USER` |
| `POSTGRES_PASSWORD` | `""` | `POSTGRES_PASSWORD` |

### Other

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TEMP_DIR` | `tmp` | Temporary file directory |
| `ADMIN_API_KEY` (env) | `""` | Enable admin endpoints if set |
| `CORS_ORIGINS` (env) | `http://localhost:8501,...` | Allowed CORS origins |
| `MAX_UPLOAD_BYTES` | 1 GiB | Per-file upload limit |
| `MAX_VIDEO_DURATION_SECONDS` | 7200 | YouTube duration filter |
| `PROCESSING_TIMEOUT_SECONDS` | 900 | ffmpeg/yt-dlp timeout |
| `STUCK_TASK_MINUTES` | 120 | Stuck-task recovery threshold |
| `STORE_MEMORY_EMBEDDINGS` | false | Encode/store pgvector message embeddings |

---

## 11. Evaluation System

### Overview

CLI-based evaluation framework for measuring both retrieval quality and generation quality. Located in `evaluation/`.

### Dataset Format (`eval_dataset.json`)

```json
[
  {
    "question": "What is the main topic discussed in the video?",
    "relevant_doc_ids": ["id1", "id2"],
    "expected_answer": "The video discusses..."
  }
]
```

### CLI Runner (`run_evaluation.py`)

```
python -m evaluation.run_evaluation [mode] [options]

Modes:
  retrieval   — Only compute retrieval metrics (P@K, R@K, MRR, NDCG)
  generation  — Only compute generation metrics (faithfulness, relevance)
  full        — Both retrieval and generation (default)

Options:
  --compare   — Run both dense-only and hybrid, compare results
  --dry-run   — Validate dataset loading without running evaluation
  --output    — Path for results JSON file
  --k-values  — Comma-separated K values (default: 3,5,10)
```

### Retrieval Metrics (`retrieval_metrics.py`)

`RetrievalEvaluator` class with configurable K values:

| Metric | Formula | Range |
|--------|---------|-------|
| **Precision@K** | \|retrieved ∩ relevant\| / K | [0, 1] |
| **Recall@K** | \|retrieved ∩ relevant\| / \|relevant\| | [0, 1] |
| **NDCG@K** | DCG / IDCG (binary relevance) | [0, 1] |
| **Hit Rate@K** | 1 if any relevant doc in top-K, else 0 | {0, 1} |
| **MRR** | 1 / rank_of_first_relevant | [0, 1] |

Usage:
```python
evaluator = RetrievalEvaluator(k_values=[3, 5, 10])
for query_data in eval_dataset:
    retrieved = rag_pipeline.query(query_data["question"])
    retrieved_ids = [r["doc_id"] for r in retrieved]
    evaluator.add_result(retrieved_ids, set(query_data["relevant_doc_ids"]))
metrics = evaluator.compute_metrics()
print(evaluator.summary_table())
```

### Generation Metrics (`generation_metrics.py`)

`GenerationEvaluator` using LLM-as-judge:

| Metric | Judge Prompt | Scale |
|--------|-------------|-------|
| **Faithfulness** | "Is the answer fully grounded in the provided context? Check for hallucinations." | 1-5 |
| **Answer Relevance** | "Does the answer directly address the question?" | 1-5 |

Judge output format:
```
SCORE: 4
VERDICT: The answer is mostly grounded in the context...
REASONING: ...
```

Falls back to token-overlap heuristics if LLM judge is unavailable.

---

## 12. Rate Limiting

### Architecture

```
Request → RateLimitMiddleware (global, 60 req/min/IP) → Route handler
                                                           │
                                         /chat handler → chat_limiter (20 req/min/IP)
```

### Implementation

- Sliding window: stores `List[float]` of timestamps per IP
- Eviction: entries older than `window_seconds` pruned on each check
- Clock: `time.monotonic()` for accuracy
- Response: HTTP 429 with `Retry-After` header when exceeded
- Scope: single-process in-memory (not suitable for multi-worker without shared store)

### Limits

| Scope | Requests | Window |
|-------|----------|--------|
| All endpoints | 60 | 60 seconds |
| `/chat` only | 20 | 60 seconds |

---

## 13. Security

- **API keys**: `.env` contains secrets and is ignored now, but an API key was committed in early history. Rotate all credentials and purge history before publishing the repository.
- **Error sanitization**: Internal tracebacks logged via `logger.error()`, clients receive generic "Internal server error" messages.
- **Admin protection**: `X-Admin-Key` header required on `/admin/*` endpoints. Empty `ADMIN_API_KEY` env disables admin endpoints entirely (HTTP 501).
- **CORS**: Configurable via `CORS_ORIGINS` env var (comma-separated). Defaults to `http://localhost:8501,http://localhost:3000`.
- **Non-root container**: Backend Dockerfile creates `appuser` (non-root).
- **Input validation**: Pydantic models enforce field lengths, regex patterns (YouTube URLs), content type allowlists.
- **Rate limiting**: Prevents brute force and abuse (see Section 12).
- **Content type validation**: Only allowlisted MIME types accepted for upload.

---

## 14. Known Issues

From `bugs.txt`:

1. `create_signed_upload_url(path, option)` — signature issue with Supabase signed URL generation
2. `content["id"]` key should be `content["content_id"]` — key mismatch in response handling
3. `signed_url["signedUrl"]` — response field name inconsistency
4. `temp_path` in `processing_functions` — temporary file cleanup edge cases
5. `chatbot.memory` — initialization/import ordering issue

### Limitations

- **Single-worker design**: Rate limiter and BM25 index are in-process. Multi-worker deployment requires Redis-backed rate limiter and shared BM25 storage.
- **No authentication**: No user auth system. Session IDs are client-generated UUIDs.
- **Video length**: Long videos (> 1 hour) may cause memory pressure during frame extraction and Whisper transcription.
- **Model loading**: All models (CLIP, BGE, Whisper, Reranker) load into GPU memory. ~8-12 GB VRAM recommended.
- **BM25 on frames**: BM25 only indexes text content (transcripts + documents), not visual frame captions.
- **Evaluation dataset**: `eval_dataset.json` contains template questions without populated ground-truth `relevant_doc_ids`.

---

## Dependency Graph

```
main.py
  └── api/__init__.py (FastAPI app)
        └── api/routes.py
              ├── api/models.py (Pydantic)
              ├── api/rate_limiter.py
              ├── services/chatbot/chatbot_with_memory.py (WhoLM)
              │     ├── services/chatbot/memory.py
              │     │     ├── database/postgres.py
              │     │     └── database/qdrant.py
              │     ├── services/chatbot/gemini_client.py
              │     ├── services/chatbot/prompts/*
              │     ├── services/rag/qdrant_rag_pipeline.py
              │     │     ├── database/qdrant.py
              │     │     ├── services/rag/hybrid_retriever.py
              │     │     │     └── services/rag/bm25_index.py
              │     │     ├── services/rag/reranker.py
              │     │     ├── services/rag/context_builder.py
              │     │     └── ingestion/embeddings/text_encoder.py
              │     └── services/rag/context_builder.py
              ├── ingestion/processing_functions.py
              │     ├── ingestion/vector_ingester.py
              │     │     ├── ingestion/embeddings/text_encoder.py
              │     │     └── ingestion/embeddings/frame_encoder.py
              │     ├── ingestion/processing/video_processing/*
              │     └── ingestion/processing/document_processing/*
              └── database/postgres.py
```

---

## Key Design Decisions

1. **Lazy initialization**: Heavy ML models loaded on first API call, not at import time. Keeps startup fast and allows health checks before models are ready.

2. **Hybrid retrieval with raw cosine scores**: Text and frame dense scores are clipped to [0, 1] rather than per-collection min-max normalized, so an irrelevant top hit is not automatically promoted to 1.0.

3. **Dirty-flag BM25 batching**: Incremental document adds are buffered. Full BM25 index rebuild only triggered when pending count crosses threshold (50) or a query arrives. Avoids O(n) rebuild per single document add.

4. **Cross-modal query encoding**: User query encoded with both BGE-M3 (for text search) and CLIP text encoder (for frame search). This enables finding relevant frames even when the query doesn't explicitly mention visual content.

5. **Dual memory system**: Short-term RAM cache (deque) for fast recent-message access + PostgreSQL for durable history and restart recovery.

6. **Content state machine with recovery**: Stuck tasks (> 30 min in transient states) are marked failed on startup and become retryable.

7. **LLM-as-judge with heuristic fallback**: Generation evaluation uses DeepSeek as judge, but falls back to token-overlap metrics if the LLM is unavailable.

8. **Admin endpoints with opt-in security**: Disabled by default (empty API key → HTTP 501). Must explicitly set `ADMIN_API_KEY` to enable.

9. **Frame metadata citations**: Frames are stored with CLIP embeddings and timestamp metadata. Captioning is not implemented, so visual evidence is cited by time rather than described textually.

10. **Single `QdrantDB` for both collections**: Despite different vector dimensions, one client class manages both `text_documents` and `frame_embeddings` collections through separate method parameters.

---

*Documentation generated 2026-05-04. Last updated for commit `f8f6c7e` on branch `main`.*
