from typing import List, Optional


def validate_upload_size(size_bytes: int, max_bytes: Optional[int] = None) -> None:
    if max_bytes and size_bytes > max_bytes:
        raise ValueError(
            f"Upload is too large: {size_bytes} bytes exceeds the {max_bytes} byte limit"
        )


def require_successful_ingest(result: dict) -> None:
    failed = int(result.get("failed_batches", 0) or 0)
    if failed:
        raise RuntimeError(
            f"Vector ingestion failed for {failed} batch(es): "
            f"{result.get('errors', [])}"
        )


def build_ytdlp_command(
    url: str,
    output_path: str,
    max_bytes: Optional[int] = None,
    max_duration_seconds: Optional[int] = None,
) -> List[str]:
    command = [
        "yt-dlp",
        "-f",
        "best[height<=720]",
        "-o",
        output_path,
    ]
    if max_bytes:
        command.extend(["--max-filesize", str(int(max_bytes))])
    if max_duration_seconds:
        command.extend(["--match-filter", f"duration <= {int(max_duration_seconds)}"])
    command.append(url)
    return command
