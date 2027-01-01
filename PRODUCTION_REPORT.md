# PRODUCTION_REPORT.md

Summary of all verified changes, measurements, gaps, and honest interview takeaways on branch `production-readiness` (branched from `main` at `f7b492e`; **not pushed**).

- **Python interpreter**: `C:\Users\konda\AppData\Local\Programs\Python\Python312\python.exe` (`Python 3.12.2`). No new virtual environment created and no dependencies modified.
- **Secrets / private files**: `.env` was never read or printed. `data/`, `brevora_index/`, `pdf/`, and `eval/docs/` were never committed. `PROJECT_MASTER_GUIDE.md` remains untouched and untracked.

---

## 1. Commits (`main..HEAD`, one line per commit)

- `cc03ea3` — Optimize startup and rerun speed with lazy embeddings, callbacks, and targeted KB cache
- `97334b4` — Fix duplicate upload overwriting or deleting existing stored file *(failing test first)*
- `e49cd0a` — Add configurable `MAX_VECTOR_DISTANCE` relevance threshold to skip LLM on irrelevant queries *(failing tests first)*
- `40d53c3` — Read `VERSION` from `pyproject.toml`, remove stale docstring, dead branch, and `globals().get("value")` hack
- `3d63b5f` — Restrict FAISS pickle loading to indexes inside `NOTES_DATA_DIR` *(failing test first)*
- `6bdcd33` — Document single-user shared `st.cache_resource` limitation
- `d6154c9` — Add Phase 2 eval scaffold and 30 unverified draft questions
- `4ef9cff` — Record Phase 2 retrieval benchmark and 10-question LLM check in `eval/results.md`
- `edb6199` — Add env config, fail-fast key check, log redaction filter, PDF safety validation, and offline tests
- `c02e55f` — Apply ruff formatting, add Docker `HEALTHCHECK`, and enforce `ruff format --check .` in CI
- `e07aaa3` — Update README with Windows setup, full env config, and both labelled benchmarks
- *(plus the commit adding this `PRODUCTION_REPORT.md`)*

---

## 2. Before vs After (every number tied to the command run)

### Tests, Lint & Format

| Metric | Before (`f7b492e`) | After (`production-readiness` audit) | Command |
| :--- | :---: | :---: | :--- |
| Pytest suite | `25 passed, 2 warnings in 14.34s` | `37 passed, 1 skipped, 2 warnings in 9.52s` | `python -m pytest -q` |
| Ruff lint | `All checks passed!` | `All checks passed!` | `python -m ruff check .` |
| Ruff format | `10 files would be reformatted, 4 files already formatted` | `18 files already formatted` | `python -m ruff format --check .` |

*(Reconciliation of prior test-duration numbers: all three runs executed the exact same `37 passed, 1 skipped, 2 warnings` test suite on Python `3.12.2` — `12.32s` right after `ruff format`, `11.76s` before committing `PRODUCTION_REPORT.md`, and `9.52s` during the final audit. The difference is normal OS/CPU run-to-run variance, not a change in test count.)*

*(The 1 skipped test is `test_optional_real_local_embedder_integration`, marked `@pytest.mark.integration` and skipped unless `RUN_INTEGRATION_TESTS=1`.)*

### Performance Optimizations (`cc03ea3`, isolated offline `perf_bench.py`)

| Metric | Before (`f7b492e`) | After (`cc03ea3`) | Command |
| :--- | :---: | :---: | :--- |
| Cold startup + empty chat | `46.621 s` (`torch`/`sentence_transformers` imported, embeddings loaded) | `9.150 s` (`torch`/`sentence_transformers` **not** imported, embeddings **not** loaded) | `python perf_bench.py cold_empty` |
| Empty `KnowledgeBase.__init__` | `37.455 s` (`embeddings_loaded=true`) | `0.000 s` (`embeddings_loaded=false`) | `python perf_bench.py rag_real` |
| PDF indexing (80 chunks) | `15.111 s` *(after eager init)* | `52.286 s` *(absorbs cold model load)* | `python perf_bench.py rag_real` |
| Reopen existing saved index | `0.550 s` (`embeddings_loaded=true`) | `0.049 s` (`embeddings_loaded=false`) | `python perf_bench.py rag_real` |
| `KnowledgeBase.__init__` on `+ New chat` | `1` | `0` | `python perf_bench.py ui_warm` |
| `KnowledgeBase.__init__` reopening chat A after deleting other chat | `1` | `0` | `python perf_bench.py ui_warm` |
| First RAG question (local `rerank`, `FakeLLM`) | `1.782 s` | `1.648 s` | `python perf_bench.py rag_real` |
| Avg subsequent RAG question (3 q, `FakeLLM`) | `1.314 s` | `1.332 s` | `python perf_bench.py rag_real` |
| Live browser: open 3-msg recent chat | `1.975 s` | `0.848 s` | Live browser (`http://localhost:8501/`) |
| Live browser: `+ New chat` | `1.202–1.560 s` | `1.160 s` (`1.024 s` final reset) | Live browser (`http://localhost:8501/`) |

### Relevance Threshold (3 Out-of-Domain Irrelevant Questions)

Command: `python measure_threshold.py` (before) / `python verify_after_threshold.py` (after), on `BREVORA_COMPLETE_PROJECT_GUIDE.pdf` with `local:BAAI/bge-small-en-v1.5`, `MAX_VECTOR_DISTANCE=0.95`:

| Question | Before (top L2² dist / rerank score) | After (`MAX_VECTOR_DISTANCE=0.95`) |
| :--- | :--- | :--- |
| What is the capital of France? | `dist=1.072`, `rr=-10.98` (retrieved `p.17`, sent to LLM) | `'Not found in your documents.'` (`docs=0`, LLM skipped) |
| How do I bake a chocolate birthday cake at home? | `dist=1.096`, `rr=-11.08` (retrieved `p.2`, sent to LLM) | `'Not found in your documents.'` (`docs=0`, LLM skipped) |
| Who won the 2022 FIFA World Cup final? | `dist=1.078`, `rr=-10.92` (retrieved `p.8`, sent to LLM) | `'Not found in your documents.'` (`docs=0`, LLM skipped) |

Calibration basis (`local:BAAI/bge-small-en-v1.5`, 26 answerable questions in `eval_retrieval.TESTS`): L2² distance `min=0.406`, `p90=0.751`, `max=0.788`; all 7 unanswerables (including in-domain ones) spanned `0.608–1.072`. Uncalibrated providers/models (e.g., Gemini) default to `MAX_VECTOR_DISTANCE=0.0` (disabled) unless explicitly configured. In-domain unanswerables overlap answerables, so the prompt rule remains necessary.

### Benchmark A — Phrase-Match Evaluation (`eval_retrieval.py`, 26 questions, 80 chunks)

Commands: historical `results.txt` (`gemini-embedding-001`) vs `python run_eval_retrieval_safe.py` (isolated cwd running unmodified `eval_retrieval.py` with `local:BAAI/bge-small-en-v1.5`, preserving user's `brevora_index/`).

| Mode | Historical `results.txt` (`gemini-embedding-001`) Hit@1 / @3 / @5 / MRR | Current Rerun (`local:BAAI/bge-small-en-v1.5`) Hit@1 / @3 / @5 / MRR | Coverage (plain → neighbours, local) |
| :--- | :---: | :---: | :---: |
| `sim` | 0.62 / 0.77 / 0.85 / 0.70 | 0.50 / 0.62 / 0.81 / 0.59 | 4/8 → 6/8 |
| `mmr` | 0.62 / 0.69 / 0.77 / 0.67 | 0.50 / 0.73 / 0.77 / 0.60 | 4/8 → 7/8 |
| `hybrid` | 0.65 / 0.85 / 0.88 / 0.75 | 0.65 / 0.77 / 0.77 / 0.71 | 4/8 → 8/8 |
| `rerank` | 0.73 / 0.85 / 0.96 / 0.81 | 0.73 / 0.85 / 0.88 / 0.78 | 5/8 → 8/8 |

### Benchmark B — Page-Match Evaluation (`eval/run_eval.py`, 30 questions, 80 chunks)

Commands: `python eval/run_eval.py --rebuild`, `python eval/run_eval.py --llm-check`, and `python bench_latency_separated.py` (saved in [eval/results.md](eval/results.md); `local:BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`, `k=5`).

- **Neighbor expansion & threshold**: **NOT applied** during Hit@K / MRR scoring (`eval/run_eval.py` calls `searcher.search()` directly, not `RAG.retrieve()`). Both **are** applied during `--llm-check` (`RAG.answer_stream()`).
- **Label audit**: All 30 `expected_page` labels are **AI-labelled from PDF text and user spot-checked** (not independently double-annotated ground truth). Read-only page audit confirmed 0 unsupported pages, with partial-coverage notes on `Q01` (`p.2` brief mention), `Q14` (`p.10` model size only), and `Q19` (`p.15` multi-engine rationale vs `p.21` explicit 2026 Q&A).
- **Indexing time** (`--rebuild`): `52.606 s` (includes cold model load)
- **Process RSS memory**: `87.0 MB` (before model load) / `776.0 MB` (after loading models on `--rebuild`)
- **Cold init (isolated, `bench_latency_separated.py`)**: reopen saved index `222.12 ms`, embedding init `42.299 s`, reranker init `0.489 s` (after `torch` imported). Warm query embedding only: mean `36.57 ms` / median `35.77 ms` (`29.20–52.70 ms`).

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Warm Uncached (ms/q: mean / med) | Warm Pre-Cached Search-Only (ms/q: mean / med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sim` | 0.73 | 0.87 | 0.87 | 0.79 | `45.50` / `42.58` | `1.97` / `1.96` |
| `mmr` | 0.73 | 0.87 | 0.93 | 0.81 | `59.44` / `56.31` | `20.74` / `20.43` |
| `hybrid` | 0.87 | 0.93 | 0.97 | 0.90 | `43.41` / `44.61` | `5.93` / `5.32` |
| `rerank` | 0.90 | 0.93 | 0.93 | 0.91 | `1402.68` / `1409.55` | `1319.93` / `1317.64` |

- **10-question Groq LLM check** (`openai/gpt-oss-120b`, TTFA range `1.86–25.37 s`): saved in [eval/results.md](eval/results.md) as a manual-review table (`_pending review_`). No accuracy percentage is claimed until human grading is completed.

---

## 3. Things Not Run or Verified (and Why)

1. **`docker build`**: Docker CLI `29.10.2` is installed, but the Docker daemon is not running (`open //./pipe/docker_engine: The system cannot find the file specified.`). Only `docker build --help` was verified.
2. **Code coverage percentage**: Neither `pytest-cov` nor `coverage` is installed (`find_spec` returned `False`), and dependencies were not modified without permission.
3. **Human grading of the 10 LLM answers** in `eval/results.md`: left as `_pending review_` rather than self-grading AI answers as ground truth.
4. **Full independent ground-truth annotation of `eval/questions.csv`**: labels are AI-labelled from PDF text and user spot-checked, not independently double-annotated.
5. **Re-running `eval_retrieval.py` against `gemini-embedding-001`**: not re-run because current config uses `EMBED_PROVIDER=local` and the user's `brevora_index/` was intentionally preserved untouched.
6. **Optional integration test (`RUN_INTEGRATION_TESTS=1 pytest -m integration`)**: skipped in the standard offline suite run (`37 passed, 1 skipped`).

---

## 4. Resolved Improvements & Remaining Weaknesses

### Resolved in Final Review

1. **Corrupt or unreadable `chats.json` fails fast instead of wiping data** — `chats.load_all()` now catches `json.JSONDecodeError` and `UnicodeDecodeError`, logs the error, raises `CorruptChatsError` (leaving the file untouched), and validates chat IDs against `^[A-Za-z0-9_-]{1,64}$`. *(Single-user storage itself remains a limitation below.)*
2. **Module-level cached `CrossEncoder` (`get_reranker`)** — Thread-safe double-checked locking shares one `CrossEncoder` instance across `Searcher` objects so switching chats no longer reloads model weights.

### Remaining Weaknesses (Ranked)

1. **No authentication / single-user shared state & cache** — All sessions share `data/chats.json` and `_kb_cache()`. *Fix*: Add user auth, per-user namespaces, and SQLite/Postgres persistence (or FastAPI + database backend).
2. **FAISS pickle deserialization (`index.pkl`)** — Path-restricted to `NOTES_DATA_DIR`, but pickle still risks code execution if `data/` is tampered with. *Fix*: Store chunk text/metadata in JSON/SQLite alongside raw `faiss.write_index` / `faiss.read_index` (zero pickle).
3. **High CPU latency in `rerank` mode (`1.32–1.40 s/q` warm) & cold embedding load (`42.3 s`)** — Expected on CPU without GPU/ONNX quantization. *Fix*: Default to `hybrid` for interactive low-latency usage (it achieved `0.90 MRR` and `0.97 Hit@5` on Benchmark B at `43.4 ms` uncached / `5.9 ms` search-only), or serve ONNX-quantized models.
4. **Streamlit rerun latency floor (`~0.85–1.16 s` live clicks)** — WebSocket round-trip and full script reruns dominate warm UI clicks even when Python takes `76–111 ms`. *Fix*: Move UI to a thin frontend calling a FastAPI backend if sub-100 ms UX is needed.
5. **In-domain unanswerable overlap** — `MAX_VECTOR_DISTANCE=0.95` stops out-of-domain queries, not in-domain ones missing from the PDF. *Fix*: Calibrate a combined hybrid/rerank abstain classifier on a larger labeled unanswerable dataset.
6. **Single-document benchmark & AI-labelled eval set** — 26–30 questions on one 27-page PDF can overfit tuning decisions. *Fix*: Expand to 3–5 diverse PDFs with human-authored `question,expected_page` labels.
7. **No OCR for scanned PDFs** — Image-only PDFs return a helpful error but cannot be indexed. *Fix*: Add optional Tesseract / vision-LLM OCR fallback behind a flag.
8. **Deprecation warnings** — `langchain-community` (used for `FAISS`) and `pytest-asyncio` `asyncio_default_fixture_loop_scope`. *Fix*: Migrate FAISS wrapper directly to `faiss` + JSON docstore and configure `asyncio_default_fixture_loop_scope` in `pyproject.toml`.

---

## 5. Three Honest Resume Sentences (Measured Numbers Only)

1. Built **Notes Assistant**, a multi-chat local-first RAG app (Streamlit, FAISS, BM25, Reciprocal Rank Fusion, cross-encoder reranking) with streaming citations, upload validation (`%PDF-` header, size cap, encrypted/corrupt/scanned checks), secret-redacting logging, and `37` passing offline tests (`ruff check` and `ruff format --check` clean).
2. Benchmarked 4 retrieval modes across a 27-page technical PDF (`80` chunks) with local `BAAI/bge-small-en-v1.5` embeddings: on 30 page-match questions `hybrid` raised MRR from `0.79` (`sim`) to `0.90` (`Hit@5`: `0.97`) and `rerank` reached `0.91` MRR (`Hit@1`: `0.90`); on 26 phrase-match questions neighbor expansion lifted multi-fact coverage from `4/8` (`hybrid`) and `5/8` (`rerank`) to `8/8`.
3. Cut cold empty-chat startup from `46.6 s` to `9.2 s` (`5.1×` faster) and saved-index reopen time from `0.55 s` to `0.049 s` by replacing eager `sentence_transformers` imports with `importlib.util.find_spec()`, adding lazy embedding initialization, switching sidebar actions to callbacks, and isolating per-chat cache invalidation.
