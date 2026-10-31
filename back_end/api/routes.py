import os
import hmac
import re
import uuid
import logging
from pathlib import Path
import tempfile
import shutil
from supabase import create_client, Client

from fastapi import APIRouter, Request, HTTPException, BackgroundTasks, Header, Depends

from .models import ChatRequest, ChatResponse, UploadResponse, YouTubeUploadRequest, SupabaseUploadRequest, ProcessRequest
from .rate_limiter import check_chat_rate_limit
from services.chatbot.chatbot_with_memory import WhoLM
from ingestion.processing_functions import process_video_upload, process_document_upload
from ingestion.validation import build_ytdlp_command, validate_upload_size
from database.postgres import PostgresDB
from database.qdrant import QdrantDB
from services.rag.bm25_index import BM25Index
from services.rag.hybrid_retriever import DEFAULT_BM25_PERSIST_PATH
from config.config import Config

logger = logging.getLogger(__name__)

router = APIRouter()

_chatbot = None


def _get_chatbot() -> WhoLM:
    """Lazy-init the WhoLM chatbot singleton. Models load on first request, not at import."""
    global _chatbot
    if _chatbot is None:
        logger.info("Initializing WhoLM chatbot (first request)...")
        _chatbot = WhoLM(qdrant_url=Config.QDRANT_URL)
        logger.info("WhoLM chatbot initialized")
    return _chatbot


# Initialize Supabase client
supabase: Client = create_client(Config.SUPABASE_URL, Config.SUPABASE_KEY)

# Initialize Postgres for persistent content tracking
try:
    content_db = PostgresDB()
    logger.info("PostgresDB initialized for content tracking")
    # Recover tasks stuck in transient states from previous crash/restart
    stuck_count = content_db.recover_stuck_tasks(stuck_minutes=Config.STUCK_TASK_MINUTES)
    if stuck_count > 0:
        logger.info(f"Recovered {stuck_count} stuck task(s) from previous run")
except Exception as e:
    logger.warning(f"PostgresDB not available, content tracking will be limited: {e}")
    content_db = None

# Admin API key from env — empty means admin endpoints are disabled
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")


def _verify_admin(admin_key: str = Header(None, alias="X-Admin-Key")):
    """Verify admin API key. Raises 401 if key is configured but missing/wrong."""
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=501, detail="Admin API not configured")
    if not admin_key or not hmac.compare_digest(admin_key, ADMIN_API_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _internal_error(e: Exception, message: str = "Internal server error"):
    """Log full error, return generic message to client."""
    logger.exception(f"{message}: {str(e)}")
    raise HTTPException(status_code=500, detail=message)


@router.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "WhoLM API is running", "version": "1.0.0"}


@router.post("/upload/get-url")
async def get_upload_url(request: SupabaseUploadRequest):
    """Generate presigned URL for Supabase upload"""
    try:
        allowed_video_types = {"video/mp4", "video/avi", "video/quicktime", "video/x-msvideo", "video/webm"}
        allowed_doc_types = {
            "application/pdf",
            "text/plain",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }
        allowed_video_extensions = {".mp4", ".avi", ".mov", ".webm"}
        allowed_doc_extensions = {".pdf", ".txt", ".docx"}

        if request.content_type in allowed_video_types:
            content_type = "video"
            allowed_extensions = allowed_video_extensions
        elif request.content_type in allowed_doc_types:
            content_type = "document"
            allowed_extensions = allowed_doc_extensions
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported content type: {request.content_type}"
            )

        ext = Path(request.filename).suffix.lower()
        if not ext:
            raise HTTPException(status_code=400, detail="File extension missing")
        if ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"File extension '{ext}' does not match content type",
            )

        object_key = f"uploads/{uuid.uuid4()}{ext}"
        content_id = str(uuid.uuid4())

        signed_url = supabase.storage.from_(Config.SUPABASE_BUCKET_NAME).create_signed_upload_url(
            object_key
        )

        if content_db:
            content_db.insert_content(
                content_id=content_id,
                name=request.filename,
                content_type=content_type,
                storage_path=object_key,
                status="pending_upload"
            )

        upload_url = signed_url.get("signed_url") or signed_url.get("signedUrl")
        if not upload_url:
            raise HTTPException(status_code=500, detail="Upload URL missing from storage provider")

        return {
            "upload_url": upload_url,
            "storage_path": object_key,
            "content_id": content_id,
            "expires_in": 900
        }

    except HTTPException:
        raise
    except Exception as e:
        _internal_error(e, "Failed to generate upload URL")


@router.post("/upload/process", response_model=UploadResponse)
async def process_uploaded_file(request: ProcessRequest, background_tasks: BackgroundTasks):
    """Process a file that has been uploaded to Supabase"""
    try:
        upload_metadata = None
        if content_db:
            upload_metadata = content_db.get_content_by_id(request.content_id)

        if not upload_metadata:
            raise HTTPException(status_code=404, detail="Upload not found")

        if content_db:
            content_db.update_content_status(request.content_id, "processing")

        upload_type = upload_metadata.get("content_type", "")
        storage_path = upload_metadata.get("storage_path", "")
        bot = _get_chatbot()
        if upload_type == "video":
            background_tasks.add_task(process_supabase_video_background, request.content_id, storage_path, request.name, bot.rag_pipeline)
        else:
            background_tasks.add_task(process_supabase_document_background, request.content_id, storage_path, request.name, bot.rag_pipeline)

        return UploadResponse(
            success=True,
            message=f"File '{request.name}' processing started.",
            content_id=request.content_id
        )

    except HTTPException:
        raise
    except Exception as e:
        _internal_error(e, "Failed to start file processing")


@router.post("/upload/youtube", response_model=UploadResponse)
async def upload_youtube_video(
    background_tasks: BackgroundTasks,
    request: YouTubeUploadRequest
):
    """Upload and process a YouTube video"""
    try:
        youtube_url = request.youtube_url
        content_id = str(uuid.uuid4())

        match = re.search(r'(?:v=|youtu\.be/|embed/)([A-Za-z0-9_-]{11})', youtube_url)
        video_id = match.group(1) if match else "unknown"
        video_display_name = f"YouTube Video ({video_id})"
        if content_db:
            content_db.insert_content(
                content_id=content_id,
                name=video_display_name,
                content_type="youtube_video",
                youtube_url=youtube_url,
                status="processing"
            )

        bot = _get_chatbot()
        background_tasks.add_task(process_youtube_video_background, content_id, youtube_url, bot.rag_pipeline)

        return UploadResponse(
            success=True,
            message=f"YouTube video processing started. This may take several minutes.",
            content_id=content_id
        )

    except HTTPException:
        raise
    except Exception as e:
        _internal_error(e, "Failed to start YouTube processing")


@router.post("/chat", response_model=ChatResponse)
async def chat(chat_request: ChatRequest, request: Request):
    """Handle chat questions"""
    check_chat_rate_limit(request)
    try:
        import asyncio

        session_id = chat_request.session_id or str(uuid.uuid4())

        bot = _get_chatbot()
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: bot.chat(
                session_id=session_id,
                user_input=chat_request.question,
                content_id=chat_request.content_id,
            ),
        )

        return ChatResponse(
            success=True,
            answer=response.get("answer", "No answer provided"),
            sources=response.get("sources", []),
            context_used=response.get("context_used"),
            session_id=session_id
        )

    except Exception as e:
        logger.error(f"Error in chat: {str(e)}")
        return ChatResponse(
            success=False,
            error="An error occurred processing your question. Please try again."
        )


@router.get("/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    """Get conversation history for a session"""
    try:
        messages = _get_chatbot().memory.get_recent_messages(session_id, limit=50)
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat(),
                "metadata": msg.metadata,
            }
            for msg in messages
        ]
    except Exception as e:
        _internal_error(e, "Failed to retrieve chat history")


@router.get("/sessions")
async def get_sessions():
    """Get all active sessions"""
    try:
        bot = _get_chatbot()
        sessions = list(bot.memory.active_contexts.keys())

        session_info = []
        for session_id in sessions:
            context = bot.memory.get_context(session_id)
            if context:
                recent_messages = bot.memory.get_recent_messages(session_id, limit=1)
                session_info.append({
                    "session_id": session_id,
                    "user_id": context.user_id,
                    "topic": context.topic,
                    "last_activity": context.last_activity.isoformat() if context.last_activity else None,
                    "recent_message": recent_messages[0].content if recent_messages else None
                })

        return session_info
    except Exception as e:
        _internal_error(e, "Failed to retrieve sessions")


@router.get("/content")
async def get_uploaded_content():
    """Get list of uploaded content from database"""
    try:
        if content_db:
            rows = content_db.get_all_content()
            result = []
            for row in rows:
                result.append({
                    "id": row["content_id"],
                    "content_id": row["content_id"],
                    "name": row["name"],
                    "type": row["content_type"],
                    "youtube_url": row.get("youtube_url"),
                    "upload_time": row["upload_time"].isoformat() if row.get("upload_time") else None,
                    "status": row["status"],
                    "error": row.get("error"),
                    "retry_count": row.get("retry_count", 0),
                })
            return result
        return []
    except Exception as e:
        _internal_error(e, "Failed to retrieve content list")


def _delete_content_vectors(content_id: str) -> dict:
    if _chatbot is not None:
        return _chatbot.rag_pipeline.delete_content(content_id)

    qdrant = QdrantDB(url=Config.QDRANT_URL)
    vector_collections = qdrant.delete_content_vectors(content_id)
    bm25 = BM25Index(persist_path=DEFAULT_BM25_PERSIST_PATH)
    bm25_documents = bm25.remove_by_content_id(content_id)
    return {
        "content_id": content_id,
        "vector_collections": vector_collections,
        "bm25_documents": bm25_documents,
    }


@router.delete("/content/{content_id}")
async def delete_content(content_id: str):
    """Delete uploaded content, its vectors, and its stored file."""
    try:
        if not content_db:
            raise HTTPException(status_code=503, detail="Database not available")

        record = content_db.get_content_by_id(content_id)
        if not record:
            raise HTTPException(status_code=404, detail="Content not found")

        details = _delete_content_vectors(content_id)

        storage_path = record.get("storage_path")
        if storage_path:
            try:
                supabase.storage.from_(Config.SUPABASE_BUCKET_NAME).remove([storage_path])
            except Exception as e:
                logger.warning(f"Failed to remove storage object {storage_path}: {e}")

        deleted = content_db.delete_content(content_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Content not found")

        return {
            "success": True,
            "message": "Content deleted successfully",
            "details": details,
        }

    except HTTPException:
        raise
    except Exception as e:
        _internal_error(e, "Failed to delete content")


@router.get("/content/{content_id}/status")
async def get_content_status(content_id: str):
    """Get processing status for uploaded content from database"""
    try:
        if content_db:
            record = content_db.get_content_by_id(content_id)
            if record:
                return {"status": record["status"], "error": record.get("error")}
        from ingestion.processing_functions import get_processing_status
        status = get_processing_status(content_id)
        return status
    except Exception as e:
        _internal_error(e, "Failed to retrieve content status")


@router.post("/content/{content_id}/retry")
async def retry_content_processing(content_id: str, background_tasks: BackgroundTasks):
    """Retry processing for a failed or stuck content upload."""
    try:
        if not content_db:
            raise HTTPException(status_code=503, detail="Database not available")

        record = content_db.get_content_by_id(content_id)
        if not record:
            raise HTTPException(status_code=404, detail="Content not found")

        status = record.get("status", "")
        if status not in ("failed", "processing", "downloading"):
            raise HTTPException(status_code=400, detail=f"Cannot retry content with status '{status}'")

        MAX_RETRIES = 3
        retry_count = record.get("retry_count", 0)
        if retry_count >= MAX_RETRIES:
            raise HTTPException(status_code=400, detail=f"Max retries ({MAX_RETRIES}) exceeded")

        # Mark as processing and increment retry count
        content_db.update_content_status(content_id, "processing")
        content_db.increment_retry_count(content_id)

        content_type = record.get("content_type", "")
        storage_path = record.get("storage_path", "")
        name = record.get("name", "unknown")
        bot = _get_chatbot()

        if content_type == "youtube_video":
            youtube_url = record.get("youtube_url", "")
            if not youtube_url:
                raise HTTPException(status_code=400, detail="YouTube URL missing from record")
            background_tasks.add_task(process_youtube_video_background, content_id, youtube_url, bot.rag_pipeline)
        elif content_type == "video":
            background_tasks.add_task(process_supabase_video_background, content_id, storage_path, name, bot.rag_pipeline)
        else:
            background_tasks.add_task(process_supabase_document_background, content_id, storage_path, name, bot.rag_pipeline)

        logger.info(f"Retrying processing for {content_id} (attempt {retry_count + 1})")
        return {"success": True, "message": f"Retrying processing (attempt {retry_count + 1}/{MAX_RETRIES})",
                "content_id": content_id}

    except HTTPException:
        raise
    except Exception as e:
        _internal_error(e, "Failed to retry processing")


@router.post("/admin/rebuild-bm25")
async def rebuild_bm25_index(_: None = Depends(_verify_admin)):
    """Rebuild the BM25 index from existing Qdrant data."""
    try:
        result = _get_chatbot().rag_pipeline.rebuild_bm25_from_qdrant()
        if result.get("success"):
            return {
                "success": True,
                "message": f"BM25 index rebuilt with {result['documents_indexed']} documents",
                "details": result
            }
        else:
            raise HTTPException(status_code=500, detail="BM25 rebuild failed")
    except HTTPException:
        raise
    except Exception as e:
        _internal_error(e, "Failed to rebuild BM25 index")


@router.get("/admin/rag-stats")
async def get_rag_stats(_: None = Depends(_verify_admin)):
    """Get RAG pipeline statistics including BM25 index status."""
    try:
        return _get_chatbot().rag_pipeline.get_stats()
    except Exception as e:
        _internal_error(e, "Failed to retrieve RAG stats")


# Helper to update content status in database
def _update_content_db_status(content_id: str, status: str, error: str = None, result: dict = None):
    """Update content status in Postgres. Silently skips if DB unavailable."""
    if content_db:
        try:
            content_db.update_content_status(content_id, status, error=error, processing_result=result)
        except Exception as e:
            logger.warning(f"Failed to update content status in DB: {e}")


# Background processing functions
def process_supabase_video_background(content_id: str, storage_path: str, video_name: str,
                                       rag_pipeline=None):
    """Process video from Supabase in background"""
    temp_path = None
    try:
        logger.info(f"Starting background processing for Supabase video: {video_name}")
        _update_content_db_status(content_id, "downloading")

        temp_file = tempfile.NamedTemporaryFile(suffix=Path(storage_path).suffix, delete=False)
        temp_path = temp_file.name
        temp_file.close()

        response = supabase.storage.from_(Config.SUPABASE_BUCKET_NAME).download(storage_path)
        validate_upload_size(len(response), Config.MAX_UPLOAD_BYTES)
        with open(temp_path, 'wb') as f:
            f.write(response)

        _update_content_db_status(content_id, "processing")

        result = process_video_upload(temp_path, video_name, content_id, rag_pipeline=rag_pipeline)

        if result.get("success"):
            _update_content_db_status(content_id, "completed", result=result)
        else:
            _update_content_db_status(content_id, "failed", error=result.get("error", "Unknown error"))

        logger.info(f"Completed background processing for Supabase video: {video_name}")

    except Exception as e:
        logger.error(f"Error in background video processing: {str(e)}")
        _update_content_db_status(content_id, "failed", error=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def process_supabase_document_background(content_id: str, storage_path: str, doc_name: str,
                                          rag_pipeline=None):
    """Process document from Supabase in background"""
    temp_path = None
    try:
        logger.info(f"Starting background processing for Supabase document: {doc_name}")
        _update_content_db_status(content_id, "downloading")

        tmp_dir = Config.TEMP_DIR
        os.makedirs(tmp_dir, exist_ok=True)
        temp_path = os.path.join(tmp_dir, f"{uuid.uuid4()}{Path(storage_path).suffix}")

        response = supabase.storage.from_(Config.SUPABASE_BUCKET_NAME).download(storage_path)
        validate_upload_size(len(response), Config.MAX_UPLOAD_BYTES)
        with open(temp_path, 'wb') as f:
            f.write(response)

        _update_content_db_status(content_id, "processing")

        result = process_document_upload(temp_path, doc_name, content_id, rag_pipeline=rag_pipeline)

        if result.get("success"):
            _update_content_db_status(content_id, "completed", result=result)
        else:
            _update_content_db_status(content_id, "failed", error=result.get("error", "Unknown error"))

        logger.info(f"Completed background processing for Supabase document: {doc_name}")

    except Exception as e:
        logger.error(f"Error in background Supabase document processing: {str(e)}")
        _update_content_db_status(content_id, "failed", error=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def process_youtube_video_background(content_id: str, youtube_url: str, rag_pipeline=None):
    """Process YouTube video in background"""
    temp_dir = None
    video_id = None
    try:
        logger.info(f"Starting background processing for YouTube video: {youtube_url}")
        _update_content_db_status(content_id, "downloading")

        import subprocess

        video_id_match = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11}).*', youtube_url)
        if not video_id_match:
            raise ValueError("Invalid YouTube URL")

        video_id = video_id_match.group(1)
        video_name = f"youtube_{video_id}"

        temp_dir = tempfile.mkdtemp()
        video_path = os.path.join(temp_dir, f"{video_name}.mp4")

        cmd = build_ytdlp_command(
            youtube_url,
            video_path,
            max_bytes=Config.MAX_UPLOAD_BYTES,
            max_duration_seconds=Config.MAX_VIDEO_DURATION_SECONDS,
        )
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=Config.PROCESSING_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            raise Exception(f"Failed to download video: {result.stderr}")

        validate_upload_size(os.path.getsize(video_path), Config.MAX_UPLOAD_BYTES)
        _update_content_db_status(content_id, "processing")

        result = process_video_upload(video_path, video_name, content_id, rag_pipeline=rag_pipeline)

        if result.get("success"):
            _update_content_db_status(content_id, "completed", result=result)
        else:
            _update_content_db_status(content_id, "failed", error=result.get("error", "Unknown error"))

        logger.info(f"Completed background processing for YouTube video: {video_id}")

    except Exception as e:
        logger.error(f"Error in background YouTube video processing: {str(e)}")
        _update_content_db_status(content_id, "failed", error=str(e))
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
