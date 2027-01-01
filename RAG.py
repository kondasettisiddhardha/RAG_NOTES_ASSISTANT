"""Notes Assistant - core engine.

* load_file()        reads PDF / DOCX / PPTX / TXT / MD into page-like pieces
* KnowledgeBase      one saved vector index per chat; files can be added/removed
* Searcher           4 retrieval modes: sim, mmr, hybrid, rerank (+ neighbour chunks)
* answer / summarize / make_quiz   LLM tasks with page-level citations

Configuration is loaded from environment variables (see .env.example):
    LLM_PROVIDER, GROQ_API_KEY / GEMINI_API_KEY, GROQ_MODELS / LLM_MODELS,
    EMBED_PROVIDER, LOCAL_EMBED_MODEL, RETRIEVAL_MODE, CHUNK_SIZE,
    CHUNK_OVERLAP, MAX_CONTEXT_CHARS, MAX_VECTOR_DISTANCE, EXPAND_NEIGHBORS,
    EMBED_TOKENS_PER_MIN, NOTES_DATA_DIR, PDF_PATH.
"""

import importlib.util
import itertools
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import tomllib
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

_SECRET_PATTERNS = re.compile(r"(?:gsk_[A-Za-z0-9]+|AIza[0-9A-Za-z_-]+|sk-[A-Za-z0-9_-]+|Bearer\s+\S+)")


def _redact_secrets(msg):
    return _SECRET_PATTERNS.sub("[REDACTED]", str(msg))


class _SecretRedactingFilter(logging.Filter):
    """Ensure API keys and bearer tokens never appear in emitted log messages."""

    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = _redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: _redact_secrets(v) if isinstance(v, str) else v for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(_redact_secrets(a) if isinstance(a, str) else a for a in record.args)
        return True


def install_secret_filter(target_logger):
    if not any(isinstance(f, _SecretRedactingFilter) for f in target_logger.filters):
        target_logger.addFilter(_SecretRedactingFilter())


logger = logging.getLogger(__name__)
install_secret_filter(logger)


def _load_version():
    pyproject = Path(__file__).resolve().parent / "pyproject.toml"
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        return data.get("project", {}).get("version", "0.0.0")
    except (OSError, tomllib.TOMLDecodeError):
        return "0.0.0"


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
VERSION = _load_version()
PDF_PATH = os.environ.get("PDF_PATH", "BREVORA_COMPLETE_PROJECT_GUIDE.pdf")  # used by eval
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 150))
DEFAULT_MODE = os.environ.get("RETRIEVAL_MODE", "rerank")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()  # gemini | groq
if LLM_PROVIDER == "groq":
    _models = os.environ.get("GROQ_MODELS", "openai/gpt-oss-120b,llama-3.3-70b-versatile")
else:
    _models = os.environ.get("LLM_MODELS", os.environ.get("LLM_MODEL", "gemini-3.8-flash"))
LLM_MODELS = [m.strip() for m in _models.split(",") if m.strip()]
LLM_MODEL = LLM_MODELS[0]

# Groq has no embedding models: with Groq we embed locally (free, no rate limit).
EMBED_PROVIDER = os.environ.get(
    "EMBED_PROVIDER", "local" if LLM_PROVIDER == "groq" else "gemini"
).lower()  # local | gemini
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
LOCAL_EMBED_MODEL = os.environ.get("LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_ID = f"gemini:{EMBED_MODEL}" if EMBED_PROVIDER == "gemini" else f"local:{LOCAL_EMBED_MODEL}"
QUERY_PREFIX = os.environ.get(
    "QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)  # bge models
# Groq's free tier allows few tokens per minute, so cap the context sent per question.
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", 9000 if LLM_PROVIDER == "groq" else 0))
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
TOP_K = int(os.environ.get("TOP_K", 6))
EXPAND_NEIGHBORS = os.environ.get("EXPAND_NEIGHBORS", "1") == "1"
EXPAND_TOP_N = int(os.environ.get("EXPAND_TOP_N", 3))
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", 16))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 25))
# Free tier allows ~30,000 embedding tokens per minute; stay safely below it.
EMBED_TOKENS_PER_MIN = int(os.environ.get("EMBED_TOKENS_PER_MIN", 22000))
# Calibrated FAISS L2^2 distance cutoffs (lower = closer, 0 disables).
# Only add entries backed by actual measurement on that exact embedding model.
# Measured with local:BAAI/bge-small-en-v1.5 on BREVORA_COMPLETE_PROJECT_GUIDE.pdf:
# answerables 0.406-0.788 (n=26) vs. out-of-domain irrelevant queries 1.072-1.096 (n=3).
_CALIBRATED_MAX_VECTOR_DISTANCE = {
    "local:BAAI/bge-small-en-v1.5": 0.95,
}


def resolve_max_vector_distance(embed_id=EMBED_ID, raw_value=None):
    """Return the effective FAISS L2^2 relevance cutoff for embed_id.

    - If MAX_VECTOR_DISTANCE is explicitly set (non-empty), honor it (0 disables).
    - Otherwise, use a calibrated default only when one exists for embed_id;
      for uncalibrated providers/models (e.g. Gemini), return 0.0 (disabled).
    """
    if raw_value is None:
        raw_value = os.environ.get("MAX_VECTOR_DISTANCE", "")
    raw_str = str(raw_value).strip()
    if raw_str:
        val = float(raw_str)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"MAX_VECTOR_DISTANCE must be finite and >= 0 (0 disables), got {val}")
        return val
    return _CALIBRATED_MAX_VECTOR_DISTANCE.get(embed_id, 0.0)


MAX_VECTOR_DISTANCE = resolve_max_vector_distance(EMBED_ID)
NOT_FOUND_TEXT = "Not found in your documents."

MODES = ("sim", "mmr", "hybrid", "rerank")
SUPPORTED_TYPES = ["pdf", "docx", "pptx", "txt", "md"]

_embeddings = None


class LocalEmbeddings(Embeddings):
    """Sentence-transformers model running on your own computer."""

    def __init__(self, model_name=LOCAL_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.prefix = QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts):
        vecs = self.model.encode(
            list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return vecs.tolist()

    def embed_query(self, text):
        return self.model.encode(self.prefix + text, normalize_embeddings=True).tolist()


def validate_config(require_llm=True, require_embed=True):
    """Fail fast with a clear message when a required provider API key is missing."""
    missing = []
    if require_llm and LLM_PROVIDER == "groq" and not os.environ.get("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    if (
        (require_llm and LLM_PROVIDER == "gemini") or (require_embed and EMBED_PROVIDER == "gemini")
    ) and not os.environ.get("GEMINI_API_KEY"):
        missing.append("GEMINI_API_KEY")
    if missing:
        keys = ", ".join(missing)
        raise RuntimeError(
            f"Missing required environment variable(s): {keys}. Copy .env.example to .env and set them."
        )


def make_embeddings():
    if EMBED_PROVIDER == "local":
        return LocalEmbeddings()
    validate_config(require_llm=False, require_embed=True)
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = make_embeddings()
    return _embeddings


class _LazyEmbeddings(Embeddings):
    """Defers instantiating the real embedding model until the first embed call."""

    def embed_documents(self, texts):
        return get_embeddings().embed_documents(texts)

    def embed_query(self, text):
        return get_embeddings().embed_query(text)

    def __call__(self, text):
        return self.embed_query(text)


# ----------------------------------------------------------------------------
# Reading files
# ----------------------------------------------------------------------------
def _pseudo_pages(text, size=3000):
    """Split plain text into ~page-sized pieces at paragraph boundaries."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pages, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > size:
            pages.append(cur)
            cur = ""
        cur += ("\n\n" if cur else "") + p
    if cur:
        pages.append(cur)
    return pages


def _doc(text, name, index, label):
    return Document(page_content=text, metadata={"source": name, "page": index, "label": label})


def validate_upload(name, size_bytes, data_head=None):
    """Reject unsupported extensions, oversized uploads, and non-PDF files disguised as .pdf."""
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type: .{ext}")
    if MAX_UPLOAD_MB > 0 and size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"'{name}' exceeds the {MAX_UPLOAD_MB} MB upload size limit.")
    if ext == "pdf" and data_head is not None and not data_head.startswith(b"%PDF-"):
        raise ValueError(f"Invalid PDF file '{name}': missing %PDF- header.")


def load_file(path):
    """Return a list of Documents (one per page / slide / part) with a citation label."""
    path = Path(path)
    ext, name = path.suffix.lower().lstrip("."), path.name
    docs = []

    if ext == "pdf":
        with path.open("rb") as fh:
            head = fh.read(5)
        validate_upload(name, path.stat().st_size, head)
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                raise ValueError(
                    f"'{name}' is encrypted or password-protected. Please unlock it and try again."
                )
            for i, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append(_doc(text, name, i, f"p.{i + 1}"))
        except ValueError:
            raise
        except (PdfReadError, OSError, KeyError, TypeError) as e:
            logger.warning("Failed to parse PDF %s (%s)", name, type(e).__name__)
            raise ValueError(f"Could not read '{name}': the PDF appears corrupted or malformed.") from e
    elif ext == "pptx":
        from pptx import Presentation

        for i, slide in enumerate(Presentation(str(path)).slides):
            parts = [
                s.text_frame.text for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip()
            ]
            if parts:
                docs.append(_doc("\n".join(parts), name, i, f"slide {i + 1}"))
    elif ext == "docx":
        from docx import Document as DocxDocument

        d = DocxDocument(str(path))
        lines = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                lines.append(" | ".join(c.text.strip() for c in row.cells))
        for i, page in enumerate(_pseudo_pages("\n\n".join(lines))):
            docs.append(_doc(page, name, i, f"part {i + 1}"))
    elif ext in ("txt", "md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, page in enumerate(_pseudo_pages(text)):
            docs.append(_doc(page, name, i, f"part {i + 1}"))
    else:
        raise ValueError(f"Unsupported file type: .{ext}")

    if not docs:
        raise ValueError(f"No readable text found in {name} (is it a scanned PDF?).")
    return docs


def loc(doc):
    """Citation label such as 'p.12' or 'slide 3' (old indexes: page number + 1)."""
    return doc.metadata.get("label") or f"p.{doc.metadata.get('page', 0) + 1}"


def src(doc):
    return os.path.basename(doc.metadata.get("source", "unknown"))


def _key(doc):
    return (src(doc), doc.metadata.get("page"), doc.page_content)


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


_TOC_LINE = re.compile(
    r"(?:\.\s?){3,}\s*\d{1,4}\s*$"  # dot leaders ..... 12
    r"|^\s*(?:chapter|section|\d+(?:\.\d+)*)\b.{3,80}\s\d{1,3}\s*$",  # '1.2 Hardware Interface 12'
    re.IGNORECASE,
)


def _is_toc(doc):
    """True for table-of-contents / list-of-figures chunks: they repeat headings but explain nothing."""
    lines = [ln for ln in doc.page_content.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    return sum(bool(_TOC_LINE.search(ln)) for ln in lines) / len(lines) >= 0.5


def _transient(msg):
    return any(t in msg for t in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


class _Throttle:
    """Keeps embedding calls under the per-minute token limit (shared by all chats)."""

    def __init__(self, per_min):
        self.per_min = per_min
        self.events = []  # (time, tokens)
        self._lock = threading.Lock()

    def wait(self, tokens, on_wait=None):
        warned_oversized = False
        while True:
            pause = 0.0
            with self._lock:
                now = time.time()
                self.events = [(t, k) for t, k in self.events if now - t < 60]
                used = sum(k for _, k in self.events)
                if tokens > self.per_min and not warned_oversized:
                    logger.warning(
                        "Single embedding batch (%d tokens) exceeds per-minute budget (%d); "
                        "sending once the window clears.",
                        tokens,
                        self.per_min,
                    )
                    warned_oversized = True
                if not self.events or used + tokens <= self.per_min:
                    self.events.append((now, tokens))
                    return
                pause = 60 - (now - self.events[0][0]) + 0.5
            # Never hold the lock while invoking callbacks or sleeping.
            if on_wait:
                on_wait(int(pause) + 1)
            time.sleep(max(pause, 1))


_THROTTLE = _Throttle(EMBED_TOKENS_PER_MIN)


class RerankerUnavailableError(RuntimeError):
    """Raised only when the optional sentence-transformers reranker package is missing."""


_rerankers = {}
_rerankers_lock = threading.Lock()


def get_reranker(model_name=RERANK_MODEL):
    """Load and cache the cross-encoder reranker safely across Searcher instances."""
    if model_name not in _rerankers:
        with _rerankers_lock:
            if model_name not in _rerankers:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as e:
                    raise RerankerUnavailableError(
                        "Rerank mode needs: pip install sentence-transformers"
                    ) from e
                _rerankers[model_name] = CrossEncoder(model_name)
    return _rerankers[model_name]


# ----------------------------------------------------------------------------
# Searcher: retrieval modes on top of one vector index
# ----------------------------------------------------------------------------
class Searcher:
    def __init__(self, vector, embeddings):
        from rank_bm25 import BM25Okapi

        self.vector = vector
        self.embeddings = embeddings
        self.docs = list(vector.docstore._dict.values())
        self._pos = {_key(d): i for i, d in enumerate(self.docs)}
        self.bm25 = BM25Okapi([_tokens(d.page_content) for d in self.docs])
        self._qcache = {}
        self._reranker = None

    def embed(self, query):
        if query not in self._qcache:
            self._qcache[query] = self.embeddings.embed_query(query)
        return self._qcache[query]

    def _bm25_top(self, query, n):
        scores = self.bm25.get_scores(_tokens(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in order[:n] if scores[i] > 0]

    def _hybrid(self, query, k, pool=20):
        """Reciprocal rank fusion of vector and BM25 rankings."""
        vec = self.vector.similarity_search_by_vector(self.embed(query), k=min(pool, len(self.docs)))
        kw = self._bm25_top(query, pool)
        fused, by_key = {}, {}
        for ranking in (vec, kw):
            for rank, d in enumerate(ranking, 1):
                fused[_key(d)] = fused.get(_key(d), 0.0) + 1.0 / (60 + rank)
                by_key[_key(d)] = d
        best = sorted(fused, key=fused.get, reverse=True)
        return self._drop_toc([by_key[x] for x in best], k)

    @staticmethod
    def _drop_toc(docs, k):
        """Prefer real content over contents-page chunks (kept only if little else is left)."""
        kept = [d for d in docs if not _is_toc(d)]
        return (kept if len(kept) >= min(k, 3) else docs)[:k]

    def _load_reranker(self):
        if self._reranker is None:
            self._reranker = get_reranker(RERANK_MODEL)
        return self._reranker

    def rerank_scores(self, query, docs):
        model = self._load_reranker()
        return list(model.predict([(query, d.page_content) for d in docs]))

    def expand(self, docs, top_n=EXPAND_TOP_N, max_chars=0):
        """Add the chunk before/after each top hit (same file only), in reading order.

        With max_chars > 0 the context is capped: best hits are kept first, neighbours
        only while they fit (Groq's free tier allows few tokens per request).
        """
        order = [self._pos[_key(d)] for d in docs if _key(d) in self._pos]
        neighbours = []
        for d in docs[:top_n]:
            i = self._pos.get(_key(d))
            if i is None:
                continue
            for j in (i - 1, i + 1):
                if 0 <= j < len(self.docs) and src(self.docs[j]) == src(self.docs[i]):
                    neighbours.append(j)
        chosen, used = [], 0
        for i in order + neighbours:
            if i in chosen:
                continue
            size = len(self.docs[i].page_content)
            if max_chars and chosen and used + size > max_chars:
                continue
            chosen.append(i)
            used += size
        return [self.docs[i] for i in sorted(chosen)]

    def search(self, query, mode=DEFAULT_MODE, k=TOP_K):
        k = min(k, len(self.docs))
        if mode == "sim":
            docs = self.vector.similarity_search_by_vector(self.embed(query), k=min(k + 8, len(self.docs)))
            return self._drop_toc(docs, k)
        if mode == "mmr":
            docs = self.vector.max_marginal_relevance_search_by_vector(
                self.embed(query), k=k, fetch_k=min(30, len(self.docs)), lambda_mult=0.7
            )
            return self._drop_toc(docs, k)
        if mode == "hybrid":
            return self._hybrid(query, k)
        if mode == "rerank":
            cands = self._hybrid(query, 20)
            scores = self.rerank_scores(query, cands)
            ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
            return [d for _, d in ranked[:k]]
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}")


def rerank_available():
    return importlib.util.find_spec("sentence_transformers") is not None


# ----------------------------------------------------------------------------
# KnowledgeBase: the documents of ONE chat
# ----------------------------------------------------------------------------
def _ensure_trusted_index_path(path):
    """Allow pickle deserialization only for indexes inside the app's configured data directory."""
    trusted_root = Path(os.environ.get("NOTES_DATA_DIR", "data")).resolve()
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(trusted_root)
    except ValueError as e:
        raise ValueError(
            f"Refusing to load FAISS pickle index outside trusted data directory ({trusted_root}): {resolved}"
        ) from e


class KnowledgeBase:
    def __init__(
        self,
        path,
        embeddings=None,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        embed_id=None,
        rate_limited=None,
    ):
        self.path = Path(path)
        self._embeddings = embeddings
        self.embeddings = embeddings if embeddings is not None else _LazyEmbeddings()
        self.embed_id = embed_id or EMBED_ID
        self.rate_limited = (EMBED_PROVIDER == "gemini") if rate_limited is None else rate_limited
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
        self.vector = None
        self.stale = False  # True: index was built with a different embedding model
        self._searcher = None
        if (self.path / "index.faiss").exists():
            if self._saved_embed_id() != self.embed_id:
                self.stale = True
            else:
                # Security note: FAISS.load_local uses Python pickle (index.pkl), which can execute
                # arbitrary code on untrusted files. Only deserialize indexes created by this app
                # inside NOTES_DATA_DIR (never load downloaded or user-supplied index directories).
                _ensure_trusted_index_path(self.path)
                self.vector = FAISS.load_local(
                    str(self.path), self.embeddings, allow_dangerous_deserialization=True
                )

    def _saved_embed_id(self):
        meta = self.path / "embed.json"
        if meta.exists():
            try:
                return json.loads(meta.read_text()).get("id")
            except json.JSONDecodeError:
                return None
        return f"gemini:{EMBED_MODEL}"  # indexes made before this setting existed

    # -- info ---------------------------------------------------------------
    def files(self):
        seen = []
        if self.vector is not None:
            for d in self.vector.docstore._dict.values():
                if src(d) not in seen:
                    seen.append(src(d))
        return seen

    def chunk_count(self, name=None):
        if self.vector is None:
            return 0
        return sum(1 for d in self.vector.docstore._dict.values() if name is None or src(d) == name)

    @property
    def searcher(self):
        if self.vector is None or not self.vector.docstore._dict:
            return None
        if self._searcher is None:
            self._searcher = Searcher(self.vector, self.embeddings)
        return self._searcher

    # -- changing the index ---------------------------------------------------
    def _add_batch(self, batch, on_wait=None):
        tokens = int(sum(len(d.page_content) for d in batch) / 3)  # cautious estimate
        for attempt in range(8):
            if self.rate_limited:
                _THROTTLE.wait(tokens, on_wait)
            try:
                if self.vector is None:
                    self.vector = FAISS.from_documents(batch, self.embeddings)
                else:
                    self.vector.add_documents(batch)
                return
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if attempt == 7 or not _transient(msg):
                    raise
                m = re.search(r"retry in ([\d.]+)\s*s", msg)
                pause = float(m.group(1)) + 2 if m else 2 ** min(attempt + 1, 5)
                if on_wait:
                    on_wait(int(pause))
                time.sleep(pause)

    def _save(self):
        if self.vector is None or not self.vector.docstore._dict:
            self.reset()
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tag = uuid.uuid4().hex[:8]
        staging = self.path.parent / f".{self.path.name}.tmp.{tag}"
        backup = self.path.parent / f".{self.path.name}.bak.{tag}"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            # Stage all index files into a sibling directory on the same volume so a partial
            # write inside save_local() or embed.json never touches the existing valid index.
            self.vector.save_local(str(staging))
            (staging / "embed.json").write_text(json.dumps({"id": self.embed_id}), encoding="utf-8")
            for required in ("index.faiss", "index.pkl", "embed.json"):
                target = staging / required
                if not target.exists() or target.stat().st_size == 0:
                    raise OSError(f"Staged index file is missing or empty: {required}")
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        # Windows cannot replace a non-empty directory in place, so move the old directory
        # aside to a same-volume backup, move staging into place, and restore on failure.
        had_existing = self.path.exists()
        moved_old = False
        try:
            if had_existing:
                self.path.rename(backup)
                moved_old = True
            staging.rename(self.path)
        except Exception:
            if moved_old and backup.exists() and not self.path.exists():
                backup.rename(self.path)
            shutil.rmtree(staging, ignore_errors=True)
            raise
        if moved_old:
            shutil.rmtree(backup, ignore_errors=True)
        self._searcher = None

    def add_file(self, path, progress=None, on_wait=None):
        """Index a file. Returns the number of chunks. Never leaves a half-indexed file."""
        chunks = self.splitter.split_documents(load_file(path))
        name = src(chunks[0])
        if name in self.files():
            raise ValueError(f"'{name}' is already attached to this chat.")
        try:
            for i in range(0, len(chunks), EMBED_BATCH):
                self._add_batch(chunks[i : i + EMBED_BATCH], on_wait)
                if progress:
                    progress(min(i + EMBED_BATCH, len(chunks)), len(chunks))
            self._save()
        except Exception:
            self._remove(name)
            if self.vector is not None and not self.vector.docstore._dict:
                self.vector = None
            raise
        return len(chunks)

    def _remove(self, name):
        if self.vector is None:
            return
        ids = [i for i, d in self.vector.docstore._dict.items() if src(d) == name]
        if ids:
            self.vector.delete(ids)

    def remove_file(self, name):
        self._remove(name)
        self._save()

    def reset(self):
        """Delete the saved index (the attached files themselves are not touched)."""
        for f in ("index.faiss", "index.pkl", "embed.json"):
            (self.path / f).unlink(missing_ok=True)
        self.vector, self._searcher, self.stale = None, None, False

    def rebuild(self, files_dir, progress=None, on_wait=None):
        """Re-index every file in files_dir (used after switching embedding model)."""
        self.reset()
        results = []
        for f in sorted(Path(files_dir).glob("*")):
            try:
                results.append((f.name, self.add_file(f, progress, on_wait)))
            except Exception as e:  # noqa: BLE001
                results.append((f.name, f"error: {e}"))
        return results


# ----------------------------------------------------------------------------
# LLM
# ----------------------------------------------------------------------------
_llms = {}


def get_llm(name):
    if name not in _llms:
        validate_config(require_llm=True, require_embed=False)
        if LLM_PROVIDER == "groq":
            from langchain_groq import ChatGroq

            _llms[name] = ChatGroq(
                model=name,
                temperature=0.2,
                max_tokens=int(os.environ.get("GROQ_MAX_TOKENS", 3000)),
            )
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI

            _llms[name] = ChatGoogleGenerativeAI(model=name)
    return _llms[name]


def _extract_text(content):
    """Normalize a message or stream chunk content (string or list of blocks) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict):
                if b.get("type") in ("thinking", "reasoning"):
                    continue
                if isinstance(b.get("text"), str):
                    parts.append(b["text"])
        return "".join(parts)
    return ""


def get_text(response):
    """Plain text of a reply; strips <think>...</think> reasoning that some models include."""
    c = _extract_text(response.content)
    return re.sub(r"<think>.*?(?:</think>|$)", "", c, flags=re.DOTALL).strip()


class _ThinkFilter:
    """Streaming state machine that strips <think>...</think> across chunk boundaries."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self):
        self.in_think = False
        self.buf = ""

    @staticmethod
    def _prefix_len(text, tag):
        max_len = min(len(text), len(tag) - 1)
        for n in range(max_len, 0, -1):
            if text.endswith(tag[:n]):
                return n
        return 0

    def feed(self, piece):
        self.buf += piece
        out = []
        while self.buf:
            if not self.in_think:
                idx = self.buf.find(self._OPEN)
                if idx != -1:
                    if idx:
                        out.append(self.buf[:idx])
                    self.buf = self.buf[idx + len(self._OPEN) :]
                    self.in_think = True
                    continue
                keep = self._prefix_len(self.buf, self._OPEN)
                emit_len = len(self.buf) - keep
                if emit_len > 0:
                    out.append(self.buf[:emit_len])
                    self.buf = self.buf[emit_len:]
                break
            idx = self.buf.find(self._CLOSE)
            if idx != -1:
                self.buf = self.buf[idx + len(self._CLOSE) :]
                self.in_think = False
                continue
            keep = self._prefix_len(self.buf, self._CLOSE)
            self.buf = self.buf[len(self.buf) - keep :] if keep else ""
            break
        return "".join(out)

    def flush(self):
        if self.in_think:
            self.buf = ""
            return ""
        rem, self.buf = self.buf, ""
        return rem


def _retry_seconds(msg):
    """'Please try again in 6.34s' / '1m2.5s' / '250ms' -> seconds (None if absent)."""
    m = re.search(r"(?:try again|retry) in ([\d.]+)ms", msg)
    if m:
        return float(m.group(1)) / 1000
    m = re.search(r"(?:try again|retry) in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", msg)
    if m and any(m.groups()):
        h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + sec
    return None


_dead_models = set()  # models that do not exist / are not allowed for this key


def _short_error(msg):
    """First 160 characters (redacted) plus the token numbers Groq reports (limit and requested)."""
    clean = _redact_secrets(msg)
    nums = re.search(r"Limit (\d+), Requested (\d+)", clean)
    extra = f" [limit {nums.group(1)} tokens, requested {nums.group(2)}]" if nums else ""
    return clean[:160] + extra


def _handle_llm_error(name, msg, attempt, retries):
    """Return True if the same model should be retried after sleeping, False to move on."""
    if "model_not_found" in msg or "does not exist" in msg or "decommissioned" in msg:
        _dead_models.add(name)
        logger.warning("Marking unavailable model as dead: %s", name)
        return False
    delay = _retry_seconds(msg) if ("429" in msg or "RATE" in msg.upper()) else None
    if delay is not None and delay <= 40 and attempt < retries - 1:
        logger.info("Rate limited on %s; waiting %.1fs", name, delay + 1)
        time.sleep(delay + 1)  # per-minute limit: just wait a moment
        return True
    if "503" in msg and attempt < retries - 1:
        logger.info("Transient 503 on %s; backing off", name)
        time.sleep(2 ** (attempt + 1))
        return True
    return False


def call_llm(prompt, retries=3, max_tokens=None):
    """Try each model in LLM_MODELS. Wait out short rate limits, skip to the next model otherwise."""
    errors = []
    for name in LLM_MODELS:
        if name in _dead_models:
            errors.append(f"[{name}] not available for this key (skipped)")
            continue
        for attempt in range(retries):
            try:
                extra = {"max_tokens": max_tokens} if (max_tokens and LLM_PROVIDER == "groq") else {}
                text = get_text(get_llm(name).invoke(prompt, **extra))
                if text.strip():
                    return text
                errors.append(f"[{name}] returned an empty reply")
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if _handle_llm_error(name, msg, attempt, retries):
                    continue
                errors.append(f"[{name}] {_short_error(msg)}")
                break
    return "All models failed:\n" + "\n".join(errors)


def stream_llm(prompt, retries=3, max_tokens=None):
    """Stream text pieces from the first working model, stripping <think> tags on the fly."""
    errors = []
    for name in LLM_MODELS:
        if name in _dead_models:
            errors.append(f"[{name}] not available for this key (skipped)")
            continue
        for attempt in range(retries):
            yielded = False
            lead = ""
            filt = _ThinkFilter()
            try:
                extra = {"max_tokens": max_tokens} if (max_tokens and LLM_PROVIDER == "groq") else {}
                for chunk in get_llm(name).stream(prompt, **extra):
                    raw = _extract_text(getattr(chunk, "content", chunk))
                    if not raw:
                        continue
                    out = filt.feed(raw)
                    if not out:
                        continue
                    if not yielded:
                        lead += out
                        if lead.strip():
                            yielded = True
                            yield lead
                            lead = ""
                    else:
                        yield out
                tail = filt.flush()
                if tail:
                    if not yielded:
                        lead += tail
                        if lead.strip():
                            yielded = True
                            yield lead
                    else:
                        yield tail
                if yielded:
                    return
                errors.append(f"[{name}] returned an empty reply")
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if yielded:
                    yield f"\n\n[The answer was cut off: {_short_error(msg)}]"
                    return
                if _handle_llm_error(name, msg, attempt, retries):
                    continue
                errors.append(f"[{name}] {_short_error(msg)}")
                break
    raise RuntimeError("All models failed:\n" + "\n".join(errors))


# ----------------------------------------------------------------------------
# Prompts and tasks
# ----------------------------------------------------------------------------
def format_context(docs):
    return "\n\n".join(f"[{src(d)} {loc(d)}]\n{d.page_content}" for d in docs)


def _history_text(history, turns=2):
    msgs = [m for m in (history or []) if m.get("kind", "text") == "text"][-turns * 2 :]
    return "\n".join(f"{m['role'].title()}: {m['content'][:600]}" for m in msgs)


_FOLLOWUP = re.compile(
    r"\b(it|its|that|this|they|them|their|those|these|he|she|there|more|also|again|else|"
    r"same|above|previous|former|latter)\b|^\s*(and|but|so|then|why|how about|what about)\b",
    re.IGNORECASE,
)


def _retrieval_query(query, history):
    """A short question that points back ('and where?', 'explain it more') borrows the
    previous question. A short but self-contained one ('speaker diarization') does not,
    otherwise the old topic pollutes the search."""
    if history and len(query.split()) < 8 and _FOLLOWUP.search(query):
        prev = [m["content"] for m in history if m["role"] == "user"]
        if prev:
            return f"{prev[-1]} {query}"
    return query


def ask_prompt(query, docs, history=None, retry=False):
    convo = _history_text(history)
    return (
        "Answer using only the context below and no outside knowledge. "
        "Cite sources like [file p.N] or [file slide N]. "
        "Write formulas in plain text and do not copy stray repeated symbols. "
        "Cover every relevant step or point in the context, not just the first few. "
        "If the context covers the question only in part, answer what it does say and "
        "state what is missing. A table of contents or list of figures is not an answer. "
        "Reply exactly 'Not found in your documents.' only when the context contains "
        "nothing relevant to the question."
        + (
            " This is a second attempt with a wider context: read all of it carefully before giving up."
            if retry
            else ""
        )
        + "\n\n"
        + (f"Conversation so far:\n{convo}\n\n" if convo else "")
        + f"Context:\n{format_context(docs)}\n\nQuestion: {query}"
    )


def is_not_found(text):
    return bool(re.match(r"\s*not found in your documents\.?\s*$", text, re.IGNORECASE))


def retrieve(kb, query, mode=DEFAULT_MODE, history=None, k=TOP_K, expand=True, max_chars=None):
    searcher = kb.searcher
    if searcher is None:
        return []
    q = _retrieval_query(query, history)
    if MAX_VECTOR_DISTANCE > 0:
        # LangChain FAISS returns L2^2 distance on IndexFlatL2 (lower = closer).
        top = searcher.vector.similarity_search_with_score_by_vector(searcher.embed(q), k=1)
        if not top or float(top[0][1]) > MAX_VECTOR_DISTANCE:
            logger.info(
                "Query rejected by relevance threshold (top_dist=%.3f > %.3f)",
                float(top[0][1]) if top else -1.0,
                MAX_VECTOR_DISTANCE,
            )
            return []
    try:
        docs = searcher.search(q, mode=mode, k=k)
    except RerankerUnavailableError:
        if mode != "rerank":
            raise
        logger.warning("Optional reranker unavailable; falling back from 'rerank' to 'hybrid'.")
        docs = searcher.search(q, mode="hybrid", k=k)
    cap = MAX_CONTEXT_CHARS if max_chars is None else max_chars
    if EXPAND_NEIGHBORS and expand:
        return searcher.expand(docs, max_chars=cap)
    return searcher.expand(docs, top_n=0, max_chars=cap) if cap else docs


def too_large(text):
    """True when the provider rejected the request for size (HTTP 413 / tokens per minute)."""
    return text.startswith("All models failed") and (
        "413" in text or "Request too large" in text or "reduce your message size" in text
    )


_SHRINK_ATTEMPTS = (
    (None, True, None),
    (4000, True, 1500),
    (2000, False, 800),
    (1000, False, 500),
)


def _shrinking(run):
    """run(cap, use_history, max_tokens) -> (text, docs). If every model says 'request too
    large', retry with a smaller context and a smaller reply cap, then without history."""
    for cap, use_history, mt in _SHRINK_ATTEMPTS:
        text, docs = run(cap, use_history, mt)
        if not too_large(text):
            break
    return text, docs


def _shrinking_stream(build_fn):
    """Settle model fallback and 413 shrinking before returning (generator, final_docs)."""
    for i, (cap, use_history, mt) in enumerate(_SHRINK_ATTEMPTS):
        prompt, docs = build_fn(cap, use_history)
        if prompt is None:
            return iter((NOT_FOUND_TEXT,)), []
        gen = stream_llm(prompt, max_tokens=mt)
        try:
            first = next(gen)
            return itertools.chain((first,), gen), docs
        except RuntimeError as e:
            if not too_large(str(e)) or i == len(_SHRINK_ATTEMPTS) - 1:
                raise


def summarize_prompt(topic, docs):
    return (
        f"Write a concise, well-structured summary of: {topic}\n"
        "Use only the context. Use short headings or bullets and cite sources like "
        "[file p.N] after each point. If the context does not cover the topic, say "
        "'Not found in your documents.'\n\n"
        f"Context:\n{format_context(docs)}"
    )


def answer(kb, query, mode=DEFAULT_MODE, history=None):
    def run(cap, use_history, mt):
        h = history if use_history else None
        docs = retrieve(kb, query, mode, h, max_chars=cap)
        if not docs:
            return NOT_FOUND_TEXT, []
        return call_llm(ask_prompt(query, docs, h), max_tokens=mt), docs

    text, docs = _shrinking(run)
    if is_not_found(text) and docs:  # second chance with a wider net before giving up
        wider = retrieve(kb, query, mode, history, k=TOP_K * 2)
        if {_key(d) for d in wider} != {_key(d) for d in docs}:
            text2 = call_llm(ask_prompt(query, wider, history, retry=True))
            if not text2.startswith("All models failed"):
                return text2, wider
    return text, docs


def answer_stream(kb, query, mode=DEFAULT_MODE, history=None, retry=False, k=TOP_K):
    """Retrieve and prime streaming answer; returns (text_generator, final_docs)."""

    def build(cap, use_history):
        h = history if use_history else None
        docs = retrieve(kb, query, mode, h, k=k, max_chars=cap)
        if not docs:
            return None, []
        return ask_prompt(query, docs, h, retry=retry), docs

    return _shrinking_stream(build)


def answer_retry_stream(kb, query, prev_docs, mode=DEFAULT_MODE, history=None):
    """Stream a wider-context second attempt after 'Not found', or return (None, prev_docs)."""
    if not prev_docs:
        return None, prev_docs
    wider = retrieve(kb, query, mode, history, k=TOP_K * 2)
    if {_key(d) for d in wider} == {_key(d) for d in prev_docs}:
        return None, prev_docs
    try:
        return answer_stream(kb, query, mode=mode, history=history, retry=True, k=TOP_K * 2)
    except RuntimeError:
        return None, prev_docs


def summarize(kb, topic, mode=DEFAULT_MODE):
    topic = topic.strip() or "main topics and key points"

    def run(cap, use_history, mt):
        docs = retrieve(kb, topic, mode, k=10, max_chars=cap)
        if not docs:
            return NOT_FOUND_TEXT, []
        return call_llm(summarize_prompt(topic, docs), max_tokens=mt), docs

    return _shrinking(run)


def summarize_stream(kb, topic, mode=DEFAULT_MODE):
    """Retrieve and prime streaming summary; returns (text_generator, final_docs)."""
    topic = topic.strip() or "main topics and key points"

    def build(cap, use_history):
        docs = retrieve(kb, topic, mode, k=10, max_chars=cap)
        if not docs:
            return None, []
        return summarize_prompt(topic, docs), docs

    return _shrinking_stream(build)


def parse_quiz(text):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = t.find("["), t.rfind("]")
    if a == -1 or b == -1:
        return None
    try:
        data = json.loads(t[a : b + 1])
    except json.JSONDecodeError:
        return None
    out = []
    for it in data:
        try:
            opts = [str(o) for o in it["options"]]
            ai = int(it["answer_index"])
            if len(opts) >= 2 and 0 <= ai < len(opts):
                out.append(
                    {
                        "question": str(it["question"]),
                        "options": opts,
                        "answer_index": ai,
                        "explanation": str(it.get("explanation", "")),
                    }
                )
        except (KeyError, TypeError, ValueError):
            continue
    return out or None


def make_quiz(kb, topic, mode=DEFAULT_MODE, n=5):
    """Return (quiz_items_or_None, raw_text, docs)."""
    topic = topic.strip() or "main topics and key points"

    def run(cap, use_history, mt):
        docs = retrieve(kb, topic, mode, k=8, max_chars=cap)
        if not docs:
            return NOT_FOUND_TEXT, []
        prompt = (
            f"Create {n} multiple-choice questions to test understanding of: {topic}\n"
            "Use only the context. Each question needs 4 options with exactly one correct. "
            "Reply with ONLY a JSON array, no other text. Each item: "
            '{"question": str, "options": [str, str, str, str], "answer_index": 0-3, '
            '"explanation": "one sentence with a citation like [file p.N]"}. '
            "If the context does not cover the topic, reply with [].\n\n"
            f"Context:\n{format_context(docs)}"
        )
        return call_llm(prompt, max_tokens=mt), docs

    raw, docs = _shrinking(run)
    return parse_quiz(raw), raw, docs


# ----------------------------------------------------------------------------
# Helpers for the UI
# ----------------------------------------------------------------------------
def cited_sources(text, docs):
    """Chunks whose file + page label appear in the answer (falls back to all)."""
    low = text.lower()
    hit = [
        d
        for d in docs
        if src(d).lower() in low and re.search(rf"(?<![\w.]){re.escape(loc(d).lower())}(?!\d)", low)
    ]
    return hit or docs


def to_sources(docs):
    return [{"file": src(d), "loc": loc(d), "text": d.page_content} for d in docs]
