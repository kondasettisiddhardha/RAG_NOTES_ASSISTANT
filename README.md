# Notes Assistant

**A multi-chat, local-first RAG assistant for studying and querying technical documents — with hybrid retrieval, cross-encoder reranking, page-level citations, interactive quizzes, and token-by-token streaming.**

Built with **Streamlit**, **LangChain**, **FAISS**, **BM25**, and **Sentence-Transformers**, supporting both **Groq** (with free local `BAAI/bge-small-en-v1.5` embeddings) and **Google Gemini** providers.

---

## Features

- **Multi-Format Document Ingestion**: Upload **PDF**, **DOCX**, **PPTX**, **TXT**, or **MD** files directly inside any chat, with a live 4-stage indexing progress bar (`Parse → Chunk → Embed → Index`).
- **4 Retrieval Modes**: `sim` (dense vector), `mmr` (Max Marginal Relevance), `hybrid` (FAISS + BM25 via Reciprocal Rank Fusion), and `rerank` (hybrid + `ms-marco-MiniLM-L-6-v2` cross-encoder).
- **Context-Preserving Search**: Automatically down-ranks table-of-contents noise and expands top hits with adjacent chunks from the same file in reading order.
- **Token-by-Token Streaming**: Streams answers progressively for **Ask**, **Follow-up**, and **Summarize** flows, stripping `<think>...</think>` reasoning blocks on the fly and settling model fallback / 413 payload shrinking before the first token renders.
- **Page-Level Citations & Sources**: Every answer cites `[file p.N]` / `[file slide N]` / `[file part N]` and filters the expandable **Sources** panel to the cited passages.
- **One-Click Study Actions**: Per-answer **Ask** (contextual follow-up), **Summarize**, and **Quiz** (auto-graded multiple-choice cards with explanations and score).
- **Resilient Provider Layer**: Automatic model fallback, short rate-limit waits, progressive context shrinking on HTTP 413 TPM limits, automatic re-indexing if embedding models change, and `"Not found"` wider-context retry.

---

## Screenshots

> *Add your screenshots here after running the app locally:*
>
> - `![Chat and Streaming Answer](docs/screenshot-chat.png)`
> - `![Indexing Timeline and Quiz Mode](docs/screenshot-quiz.png)`

---

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Document Indexing Flow"]
        U["Upload PDF / DOCX / PPTX / TXT / MD"] --> L["load_file() + page/slide labels"]
        L --> S["RecursiveCharacterTextSplitter (1000 / 150)"]
        S --> E["Embeddings (Local BGE or Gemini)"]
        E --> F["Per-chat FAISS Index + embed.json"]
    end

    subgraph Query["Question & Streaming Flow"]
        Q["User Question / Follow-up"] --> R["Searcher (Vector + BM25 RRF -> Cross-Encoder)"]
        R --> T["TOC Filter + Neighbor Expansion"]
        T --> P["Prompt Builder + 413 Shrinking"]
        P --> M["stream_llm() + <think> State Machine"]
        M --> UI["st.write_stream() -> Cited Sources + Actions"]
        M -. "If 'Not found'" .-> W["Wider Retrieval (2x top-k) & Replace Stream"]
    end
```

---

## Quick Start (Windows `cmd`)

```cmd
REM 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate.bat

REM 2. Install dependencies
pip install -r requirements.txt

REM 3. Configure environment variables
copy .env.example .env
REM Edit .env and set GROQ_API_KEY (or GEMINI_API_KEY)

REM 4. Run the app
streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate` and copy with `cp .env.example .env`.

Try uploading [sample_docs/sample_notes.txt](sample_docs/sample_notes.txt) to test Q&A, summarization, and quiz generation immediately.

---

## Configuration

All settings are optional except the API key for your chosen provider (`GROQ_API_KEY` or `GEMINI_API_KEY`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | Active LLM backend: `groq` or `gemini`. |
| `GROQ_API_KEY` | — | Required when `LLM_PROVIDER=groq`. Fails fast if missing. |
| `GROQ_MODELS` | `openai/gpt-oss-120b,llama-3.3-70b-versatile` | Comma-separated Groq fallback model list. |
| `GROQ_MAX_TOKENS` | `3000` | Maximum completion tokens requested from Groq. |
| `GEMINI_API_KEY` | — | Required when `LLM_PROVIDER=gemini` or `EMBED_PROVIDER=gemini`. Fails fast if missing. |
| `LLM_MODELS` | `gemini-3.8-flash` | Comma-separated Gemini fallback model list. |
| `RETRIEVAL_MODE` | `rerank` | Default retrieval mode: `sim`, `mmr`, `hybrid`, or `rerank`. |
| `EMBED_PROVIDER` | `local` (for Groq) / `gemini` (for Gemini) | Embedding backend: `local` or `gemini`. |
| `EMBED_MODEL` | `gemini-embedding-001` | Gemini embedding model name. |
| `LOCAL_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Hugging Face Sentence-Transformers model for local embeddings. |
| `QUERY_PREFIX` | `Represent this sentence for searching relevant passages: ` | Query instruction prefix for BGE-family local embedders. |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model used in `rerank` mode. |
| `TOP_K` | `6` | Default number of chunks retrieved before neighbor expansion. |
| `CHUNK_SIZE` | `1000` | Character chunk size for `RecursiveCharacterTextSplitter`. |
| `CHUNK_OVERLAP` | `150` | Character overlap between adjacent chunks. |
| `MAX_CONTEXT_CHARS` | `9000` (Groq) / `0` (Gemini) | Character cap on retrieved context (`0` disables the cap). |
| `MAX_VECTOR_DISTANCE` | `0.95` (`local:BAAI/bge-small-en-v1.5`) / `0.0` (uncalibrated) | Provider-aware FAISS L2² distance cutoff (`0` disables). Defaults to `0.95` only for the calibrated local BGE model and `0.0` (disabled) for uncalibrated models such as Gemini unless explicitly set. |
| `EXPAND_NEIGHBORS` | `1` | Set to `1` to include adjacent chunks from the same file. |
| `EXPAND_TOP_N` | `3` | Number of top hits whose adjacent chunks are added during expansion. |
| `EMBED_BATCH` | `16` | Chunks embedded per batch during indexing. |
| `EMBED_TOKENS_PER_MIN` | `22000` | Sliding-window throttle for Gemini free-tier embeddings. |
| `MAX_UPLOAD_MB` | `25` | Maximum allowed upload file size in MB (checked before saving to disk). |
| `NOTES_DATA_DIR` | `data` | Trusted directory for `chats.json`, uploaded files, and FAISS indexes. |
| `PDF_PATH` | `BREVORA_COMPLETE_PROJECT_GUIDE.pdf` | Reference PDF path used by `eval_retrieval.py`. |

---

## How Retrieval & Streaming Work

1. **Hybrid Search + RRF**: `Searcher._hybrid()` retrieves the top 20 candidates from FAISS dense embeddings and the top 20 from `BM25Okapi`, fusing them via Reciprocal Rank Fusion (`score = 1 / (60 + rank)`).
2. **Cross-Encoder Reranking**: In `rerank` mode, `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores the fused candidates jointly with the query to sharpen top-1 precision.
3. **TOC Filtering & Neighbor Expansion**: `_drop_toc()` filters out table-of-contents/list-of-figures chunks, and `expand()` appends adjacent chunks (`i - 1`, `i + 1`) from the same document sorted back into reading order.
4. **Streaming Pipeline**:
   - `answer_stream()` and `summarize_stream()` settle model fallbacks, dead-model skipping, and HTTP 413 context-shrinking *before* yielding the first token to `st.write_stream()`.
   - `_ThinkFilter` strips `<think>...</think>` reasoning blocks across arbitrary chunk boundaries so internal chain-of-thought never appears in the answer.
   - If an `Ask` stream finishes with `"Not found in your documents."` and a wider (`2x top-k`) search finds new chunks, the UI clears the placeholder and streams the second-chance response in place.

---

## Evaluation

Two offline retrieval benchmarks are included (both evaluated on `BREVORA_COMPLETE_PROJECT_GUIDE.pdf`, `80` chunks at `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`). Because they use different matching criteria and question sets, both are kept separately labelled below.

### Benchmark A — Page-Match Evaluation (`eval/run_eval.py`, 30 questions)

Reproduce with:

```cmd
python eval\run_eval.py
```

Full configuration, label audit, and results are recorded in [eval/results.md](eval/results.md) (`local:BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `k=5`, **scored BEFORE neighbor expansion and relevance thresholding**, indexing time `52.606 s` on `--rebuild`, RSS `776.0 MB` after loading models / `87.0 MB` before model load):

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Warm Uncached (ms/q: mean / med)* | Warm Pre-Cached Search-Only (ms/q: mean / med)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sim` | 0.73 | 0.87 | 0.87 | 0.79 | 45.50 / 42.58 | 1.97 / 1.96 |
| `mmr` | 0.73 | 0.87 | 0.93 | 0.81 | 59.44 / 56.31 | 20.74 / 20.43 |
| `hybrid` | 0.87 | 0.93 | 0.97 | 0.90 | 43.41 / 44.61 | 5.93 / 5.32 |
| `rerank` | **0.90** | **0.93** | 0.93 | **0.91** | 1402.68 / 1409.55 | 1319.93 / 1317.64 |

*\*Separated cold vs warm latency benchmark (warm-up excluded): cold embedding init `42.299 s`, cold reranker init `0.489 s` (after `torch` loaded), warm query embedding only `36.57 ms` mean. Expected-page labels in `eval/questions.csv` are AI-labelled from PDF text and user spot-checked (not independently double-annotated human ground truth).*

### Benchmark B — Phrase-Match Evaluation (`eval_retrieval.py`, 26 questions)

Comparing the historical `results.txt` run (`gemini-embedding-001`) against the current rerun (`local:BAAI/bge-small-en-v1.5`, run safely in an isolated temp directory):

| Mode | `gemini-embedding-001` (Hit@1 / @3 / @5 / MRR) | `local:BAAI/bge-small-en-v1.5` (Hit@1 / @3 / @5 / MRR) | Multi-fact Coverage (plain → neighbours, local) |
| :--- | :---: | :---: | :---: |
| `sim` | 0.62 / 0.77 / 0.85 / 0.70 | 0.50 / 0.62 / 0.81 / 0.59 | 4/8 → 6/8 |
| `mmr` | 0.62 / 0.69 / 0.77 / 0.67 | 0.50 / 0.73 / 0.77 / 0.60 | 4/8 → 7/8 |
| `hybrid` | 0.65 / 0.85 / 0.88 / 0.75 | 0.65 / 0.77 / 0.77 / 0.71 | 4/8 → 8/8 |
| `rerank` | 0.73 / 0.85 / 0.96 / 0.81 | 0.73 / 0.85 / 0.88 / 0.78 | 5/8 → 8/8 |

**Evaluation caveats**:
- Single reference PDF (`BREVORA_COMPLETE_PROJECT_GUIDE.pdf`, 27 pages, 80 chunks).
- Score distributions for answerable vs. **in-domain** unanswerable queries overlap (local BGE L2² distance: `0.406–0.788` vs. `0.608–1.072`; cross-encoder: `-8.59–7.08` vs. `-10.98–0.75`). `MAX_VECTOR_DISTANCE=0.95` filters out-of-domain queries before calling the LLM, while the prompt-level `"Not found in your documents."` rule remains the safety net for in-domain unanswerables.
- A 10-question Groq LLM check (`openai/gpt-oss-120b`) is saved in [eval/results.md](eval/results.md) as a manual-review table (no accuracy percentage claimed until graded).

### Diagnostic & Helper Scripts

```bash
# Inspect index contents, retrieval rankings, and prompt context for a question
python scripts/diagnose.py "explain hardware interface"

# List models available to your GROQ_API_KEY
python scripts/list_groq_models.py
```

---

## Testing & Linting

All unit and UI smoke tests run offline using deterministic hashing bag-of-words embeddings (`FakeEmbeddings`) and scripted fake LLMs:

```cmd
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest -v

REM Optional real local-embedder integration test (requires sentence-transformers and cached/downloaded model):
set RUN_INTEGRATION_TESTS=1
pytest -m integration -v
```

---

## Project Structure

```text
.
├── app.py                     # Streamlit UI, streaming orchestration, chat state
├── RAG.py                     # Ingestion, FAISS/BM25/reranker retrieval, LLM streaming & fallback
├── chats.py                   # Atomic JSON persistence & per-chat storage directories
├── eval_retrieval.py          # Offline phrase-match retrieval benchmark (Hit@K, MRR, coverage)
├── eval/
│   ├── questions.csv          # 30 questions with page labels (AI-labelled, user spot-checked)
│   ├── run_eval.py            # Offline page-match benchmark + optional 10-question LLM check
│   └── results.md             # Saved benchmark output and exact config
├── scripts/
│   ├── diagnose.py            # Three-stage retrieval/prompt CLI debugger
│   └── list_groq_models.py    # Utility to list available Groq models
├── sample_docs/
│   └── sample_notes.txt       # Harmless sample study guide for quick demos
├── tests/                     # Pytest unit tests + Streamlit AppTest UI smoke tests
├── .streamlit/config.toml     # Dark theme, XSRF protection, minimal toolbar
├── Dockerfile                 # Python 3.12-slim, CPU torch, pre-cached HF models, non-root user
├── docker-compose.yml         # Local Docker setup with persistent /app/data volume
├── pyproject.toml             # Pytest & Ruff configuration
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # Runtime + pytest & ruff
└── .env.example               # Template environment configuration
```

---

## Running with Docker

The Docker image uses `python:3.12-slim` with CPU-only PyTorch, runs as a non-root user (`appuser`), and pre-downloads `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` at build time so cold starts do not wait on model downloads.

```bash
# Build and run with Docker Compose (persists chats & indexes in a named volume at /app/data)
cp .env.example .env   # add your API key
docker compose up --build

# Or build and run the image directly
docker build -t notes-assistant .
docker run --rm -p 8501:8501 --env-file .env -v notes_data:/app/data notes-assistant
```

Then open `http://localhost:8501`.

---

## What I Learned

- **Hybrid + Reranking beats pure vector search on technical docs**: Vector similarity alone struggles with exact acronyms and parameter names. On the 26-question phrase-match benchmark with local `BAAI/bge-small-en-v1.5`, adding BM25 via RRF raised `MRR` from `0.59` to `0.71` and cross-encoder reranking reached `0.78` (`0.81` historically with `gemini-embedding-001`). On the 30-question page-match benchmark, `MRR` rose from `0.79` (`sim`) to `0.90` (`hybrid`) and `0.91` (`rerank`).
- **Neighbor expansion solves boundary-split answers**: Multi-fact technical explanations frequently span chunk boundaries; expanding top hits with `i ± 1` chunks from the same file raised local multi-fact coverage from `4/8` (`hybrid` plain) and `5/8` (`rerank` plain) to `8/8`.
- **Lazy model loading dramatically improves startup**: Deferring `sentence_transformers` import via `importlib.util.find_spec()` and wrapping embeddings in `_LazyEmbeddings` cut cold empty-chat startup from `46.621 s` to `9.150 s` (moving the one-time cold model load to first indexing or search).
- **Streaming requires pre-stream error settling**: Resolving model fallback and HTTP 413 context-shrinking *before* returning the generator keeps `st.write_stream()` clean without partial-error flashes.

---

## Security, Privacy & Honest Limitations

- **Third-Party Provider Privacy**: Free-tier LLM/embedding APIs (Groq, Gemini) may log or use submitted prompts and retrieved passages under their terms of service—do not upload confidential or sensitive documents when using external APIs.
- **Local Pickle Indexes**: `FAISS.load_local(..., allow_dangerous_deserialization=True)` uses Python pickle files (`index.pkl`), which can execute arbitrary code if tampered with or loaded from an untrusted source. `RAG.KnowledgeBase` enforces a path check refusing to deserialize any index outside `NOTES_DATA_DIR` (default `data/`). Never point `NOTES_DATA_DIR` at untrusted folders or copy index files from external sources.
- **No OCR for Scanned PDFs**: `PyPDFLoader` extracts embedded text only; image-only scanned PDFs raise a helpful error instead of indexing blank pages.
- **Single-User Persistence & Shared Cache**: `chats.json` is stored locally on disk and loaded KnowledgeBase indexes live in a shared per-process `st.cache_resource` cache (`_kb_cache()`). There is no authentication or per-user isolation—all browser sessions against the same server process share the same chats and cached indexes, making this app suitable for local or single-user deployments only.

---

## License

MIT — see [LICENSE](LICENSE).
