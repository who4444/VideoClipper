import ingestion.embeddings.text_encoder as text_encoder_module
import ingestion.processing.video_processing.audio_processor as audio_module


def test_whisper_uses_int8_on_cpu(monkeypatch):
    captured = {}

    def fake_loader(*args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(audio_module.stable_whisper, "load_faster_whisper", fake_loader)

    audio_module.AudioProcessor(device="cpu")

    assert captured["compute_type"] == "int8"


def test_bge_does_not_use_fp16_on_cpu(monkeypatch):
    captured = {}
    text_encoder_module.model = None

    class FakeModel:
        def __init__(self, name, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(text_encoder_module, "BGEM3FlagModel", FakeModel)
    monkeypatch.setattr(text_encoder_module.torch.cuda, "is_available", lambda: False)

    try:
        text_encoder_module.get_model()
        assert captured["use_fp16"] is False
    finally:
        text_encoder_module.model = None
