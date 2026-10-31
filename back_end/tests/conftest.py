import os
import sys
import types
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("ADMIN_API_KEY", "test-admin-secret")
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-supabase-key")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "1")
os.environ.setdefault("POSTGRES_DB", "test")
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("QDRANT_URL", "http://127.0.0.1:1")


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeCuda:
    @staticmethod
    def is_available():
        return False


class _FakeTensor:
    def half(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self


def _install_stub(name, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _install_heavy_dependency_stubs():
    torch = _install_stub(
        "torch",
        cuda=_FakeCuda(),
        no_grad=lambda: _NoGrad(),
        stack=lambda values: values,
        Tensor=_FakeTensor,
        float16="float16",
        float32="float32",
    )
    torch_utils = _install_stub("torch.utils")
    torch_data = _install_stub(
        "torch.utils.data",
        Dataset=object,
        DataLoader=lambda *args, **kwargs: [],
    )
    torch_utils.data = torch_data

    _install_stub("open_clip", get_tokenizer=lambda *a, **k: None,
                  create_model_and_transforms=lambda *a, **k: (None, None, None))
    _install_stub("FlagEmbedding", BGEM3FlagModel=object, FlagReranker=object)
    _install_stub("stable_whisper", load_faster_whisper=lambda *a, **k: None)
    _install_stub("fitz", open=lambda *a, **k: None)
    _install_stub("docx", Document=lambda *a, **k: None)
    class _FakeTextSplitter:
        def __init__(self, *args, **kwargs):
            pass

        def split_text(self, text):
            return [text]

    _install_stub(
        "langchain_text_splitters",
        RecursiveCharacterTextSplitter=_FakeTextSplitter,
    )


_install_heavy_dependency_stubs()


@pytest.fixture
def backend_root():
    return BACKEND_ROOT
