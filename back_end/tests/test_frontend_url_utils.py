import sys
from pathlib import Path

FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "front_end"
sys.path.insert(0, str(FRONTEND_ROOT))

from url_utils import extract_youtube_id


def test_extracts_valid_youtube_ids():
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"


def test_rejects_youtube_ids_with_html_or_javascript():
    assert extract_youtube_id(
        'https://www.youtube.com/watch?v="><script>alert(1)</script>'
    ) is None
    assert extract_youtube_id("javascript:alert(1)") is None
