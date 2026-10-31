from pathlib import Path
from types import SimpleNamespace

import numpy as np

import ingestion.embeddings.frame_encoder as frame_encoder_module
from ingestion.embeddings.frame_encoder import FrameEncoder


class _FakeFeatures:
    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _FakeClipModel:
    def encode_image(self, tensors):
        return _FakeFeatures([[3.0, 4.0]])


def test_processed_frame_paths_match_returned_embeddings(monkeypatch, tmp_path):
    first = tmp_path / "video_frame_00001.jpg"
    second = tmp_path / "video_frame_00002.jpg"
    first.touch()
    second.touch()

    encoder = object.__new__(FrameEncoder)
    encoder.config = SimpleNamespace(BATCH_SIZE=1, WORKER_NUM=0)
    encoder.device = "cpu"
    encoder.clip_model = _FakeClipModel()
    encoder.preprocess = None

    class _FakeTensor:
        def half(self):
            return self

        def to(self, *args, **kwargs):
            return self

    batch = (
        _FakeTensor(),
        [{"file_path": str(second), "video_id": "video", "frame_num": 2, "timestamp": 2.0}],
    )
    monkeypatch.setattr(frame_encoder_module, "DataLoader", lambda *a, **k: [batch])

    embeddings, paths = encoder.process_single_video_with_paths([str(first), str(second)])

    assert paths == [str(second)]
    assert len(embeddings) == 1
    assert np.allclose(embeddings[0], [0.6, 0.8])
