from typing import List, Dict, Any
from logging import getLogger

logger = getLogger(__name__)


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    total_seconds = int(seconds)
    minutes = total_seconds // 60
    secs = total_seconds % 60
    return f"{minutes:02d}:{secs:02d}"


def build_rag_context(results: List[Dict[str, Any]], include_score: bool = True) -> str:
    """
    Build a formatted context string from RAG pipeline results.

    Args:
        results: List of result dicts from rag_pipeline.query()
        include_score: Whether to include retrieval scores

    Returns:
        Formatted context string for chatbot prompt
    """
    if not results:
        logger.warning("No RAG results provided")
        return ""

    context_parts = []
    for i, result in enumerate(results, start=1):
        try:
            metadata = result.get("metadata") or {}
            modality = metadata.get("modality", "text").lower()
            text = (result.get("text") or "").strip()

            if modality == "visual":
                frame_num = metadata.get("frame_num", 0)
                timestamp = _format_timestamp(metadata.get("timestamp", 0))
                video_id = metadata.get("video_id", "unknown")
                header = f"[Frame {frame_num} @ {timestamp}] (Video: {video_id})"
                content = (
                    f"Visual frame {frame_num} at {timestamp} from video {video_id}."
                )
            else:
                video_id = metadata.get("video_id")
                if video_id is not None:  # transcript
                    start = _format_timestamp(metadata.get("start_time", 0))
                    end = _format_timestamp(metadata.get("end_time", 0))
                    header = f"[{start} - {end}] (Video: {video_id})"
                else:
                    doc_id = metadata.get("doc_id", result.get("doc_id", "unknown"))
                    header = f"[{i}] {doc_id} (Chunk {metadata.get('chunk_index', 0)})"
                content = text

            if include_score and result.get("score") is not None:
                header += f" (Score: {result['score']:.3f})"

            if content:
                context_parts.append(f"{header}:\n{content}")

        except Exception as e:
            logger.error(f"Error formatting result {i}: {str(e)}")
            continue

    return "\n\n---\n\n".join(context_parts)
