import pytest

from ingestion.validation import (
    build_ytdlp_command,
    require_successful_ingest,
    validate_upload_size,
)


def test_validate_upload_size_rejects_oversized_payload():
    with pytest.raises(ValueError, match="too large"):
        validate_upload_size(101, max_bytes=100)

    validate_upload_size(100, max_bytes=100)


def test_build_ytdlp_command_sets_size_and_duration_limits():
    command = build_ytdlp_command(
        "https://youtu.be/example",
        "/tmp/video.mp4",
        max_bytes=1024,
        max_duration_seconds=60,
    )

    assert command[0] == "yt-dlp"
    assert "--max-filesize" in command
    assert command[command.index("--max-filesize") + 1] == "1024"
    assert "--match-filter" in command
    assert command[command.index("--match-filter") + 1] == "duration <= 60"
    assert "https://youtu.be/example" in command


def test_require_successful_ingest_rejects_failed_batches():
    with pytest.raises(RuntimeError, match="failed"):
        require_successful_ingest({"successful_batches": 0, "failed_batches": 2})

    require_successful_ingest({"successful_batches": 2, "failed_batches": 0})
