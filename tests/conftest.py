"""Shared test doubles (no network, no API keys, no model downloads)."""
import hashlib
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: E402, F401
import pytest  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import RAG  # noqa: E402


class FakeEmbeddings(Embeddings):
    """Deterministic hashing bag-of-words embeddings for offline FAISS tests."""

    def __init__(self, dim=64):
        self.dim = dim

    def _embed(self, text):
        vec = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class FakeChunk:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Scripted fake chat model supporting both .invoke() and .stream()."""

    def __init__(self, stream_fn=None, invoke_fn=None):
        self._stream_fn = stream_fn
        self._invoke_fn = invoke_fn
        self.calls = []

    def invoke(self, prompt, **kwargs):
        self.calls.append(("invoke", prompt, kwargs))
        if self._invoke_fn:
            res = self._invoke_fn(prompt, **kwargs)
            return res if hasattr(res, "content") else SimpleNamespace(content=res)
        text = "".join(
            c.content if hasattr(c, "content") else str(c)
            for c in self.stream(prompt, **kwargs)
        )
        return SimpleNamespace(content=text)

    def stream(self, prompt, **kwargs):
        self.calls.append(("stream", prompt, kwargs))
        if self._stream_fn:
            for piece in self._stream_fn(prompt, **kwargs):
                yield piece if hasattr(piece, "content") else FakeChunk(piece)
        else:
            yield FakeChunk("ok")


@pytest.fixture(autouse=True)
def reset_rag_state(monkeypatch):
    """Ensure LLM cache / dead-model tracking never leaks between tests."""
    monkeypatch.setattr(RAG, "_dead_models", set())
    monkeypatch.setattr(RAG, "_llms", {})
    monkeypatch.setattr(RAG, "_embeddings", None)
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1", "m2"])
    monkeypatch.setattr(RAG, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(RAG, "MAX_CONTEXT_CHARS", 0)
    monkeypatch.setattr(RAG, "MAX_VECTOR_DISTANCE", 0.0)
    try:
        from streamlit.components.v2.component_manager import BidiComponentManager

        monkeypatch.setattr(
            BidiComponentManager, "discover_and_register_components", lambda self, *a, **kw: None
        )
    except ImportError:
        pass
