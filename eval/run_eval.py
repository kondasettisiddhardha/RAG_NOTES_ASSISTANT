"""Reproducible retrieval benchmark using verified page labels in eval/questions.csv.

Usage (from the project root, Windows cmd):
    python eval\\run_eval.py
    python eval\\run_eval.py --pdf eval\\docs\\BREVORA_COMPLETE_PROJECT_GUIDE.pdf
    python eval\\run_eval.py --llm-check

Notes:
- Every row must have a human-verified expected_page (one or more 1-indexed pages separated by '|').
- Unverified rows (blank expected_page) are never scored as ground truth.
- The local FAISS index is built inside eval/index (gitignored) with NOTES_DATA_DIR set accordingly.
"""

import argparse
import csv
import datetime
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KS = (1, 3, 5)


def get_rss_mb():
    """Return current process resident set size (MB) if available, without requiring extra deps."""
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except ImportError:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
        except Exception:  # noqa: BLE001
            return None
    return None


_UNVERIFIED_MARKERS = ("unverified", "needs human", "needs verification", "drafted by ai", "pending")


def parse_expected_pages(raw_pages, row_num, question):
    """Parse pipe-separated 1-indexed positive integers with row-specific error messages."""
    parts = [p.strip() for p in raw_pages.split("|")]
    pages = set()
    for token in parts:
        if not token:
            raise ValueError(
                f"Row {row_num} ({question[:40]!r}): empty page token in expected_page={raw_pages!r}."
            )
        try:
            page = int(token)
        except ValueError as e:
            raise ValueError(
                f"Row {row_num} ({question[:40]!r}): malformed page number {token!r} in expected_page={raw_pages!r}."
            ) from e
        if page <= 0:
            raise ValueError(
                f"Row {row_num} ({question[:40]!r}): page number must be >= 1, got {page} in expected_page={raw_pages!r}."
            )
        pages.add(page)
    return pages


def _is_marked_unverified(status_text):
    low = (status_text or "").strip().lower()
    return any(marker in low for marker in _UNVERIFIED_MARKERS)


def load_verified_questions(csv_path):
    """Return (verified_list, unverified_count, total_count).

    Rows with blank expected_page or an explicit unverified status marker are excluded from scoring.
    Malformed or non-positive expected_page values raise ValueError with row details.
    """
    verified = []
    unverified = 0
    total = 0
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row_num, row in enumerate(csv.DictReader(f), start=2):
            q = (row.get("question") or "").strip()
            raw_pages = (row.get("expected_page") or "").strip()
            status_text = (row.get("status") or "").strip()
            if not q:
                continue
            total += 1
            if not raw_pages or _is_marked_unverified(status_text):
                unverified += 1
                continue
            pages = parse_expected_pages(raw_pages, row_num, q)
            verified.append((q, pages))
    return verified, unverified, total


def first_hit_rank(docs, expected_pages):
    for rank, d in enumerate(docs, 1):
        page_num = d.metadata.get("page")
        if page_num is not None and (page_num + 1) in expected_pages:
            return rank
    return None


def main():
    ap = argparse.ArgumentParser(description="Evaluate Notes Assistant retrieval modes.")
    ap.add_argument("--questions", default="eval/questions.csv", help="Path to question CSV")
    ap.add_argument(
        "--pdf",
        default="eval/docs/BREVORA_COMPLETE_PROJECT_GUIDE.pdf",
        help="Path to local PDF to index (gitignored)",
    )
    ap.add_argument("--index-dir", default="eval/index", help="Trusted directory for eval FAISS index")
    ap.add_argument("--output", default="eval/results.md", help="Where to save Markdown report")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuilding the eval index")
    ap.add_argument(
        "--llm-check",
        action="store_true",
        help="Also run 10 questions through the configured LLM for manual answer review",
    )
    args = ap.parse_args()

    q_path = Path(args.questions)
    if not q_path.exists():
        raise SystemExit(f"Questions file not found: {q_path}")

    try:
        verified, unverified, total = load_verified_questions(q_path)
    except ValueError as e:
        raise SystemExit(f"Invalid questions file: {e}") from e
    if not verified:
        raise SystemExit(
            f"No scored questions found in {q_path} (total={total}, unverified={unverified}). "
            "Fill in positive 1-indexed expected_page values and remove unverified status markers before running evaluation."
        )

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    index_root = Path(args.index_dir).resolve()
    index_root.mkdir(parents=True, exist_ok=True)
    os.environ["NOTES_DATA_DIR"] = str(index_root)

    import RAG  # import after setting NOTES_DATA_DIR

    kb_path = index_root / "eval_kb"
    kb = RAG.KnowledgeBase(kb_path, rate_limited=(RAG.EMBED_PROVIDER == "gemini"))
    index_time_s = None
    if args.rebuild or kb.stale or not kb.files():
        kb.reset()
        t0 = time.perf_counter()
        kb.add_file(pdf_path)
        index_time_s = time.perf_counter() - t0

    searcher = kb.searcher
    if searcher is None or not searcher.docs:
        raise SystemExit("Evaluation index is empty; nothing to search.")
    chunk_count = len(searcher.docs)
    rss_mb = get_rss_mb()

    rows = []
    skipped_modes = []
    for mode in RAG.MODES:
        hits = {k: 0 for k in KS}
        rr_total = 0.0
        latencies_ms = []
        try:
            for q, expected in verified:
                t0 = time.perf_counter()
                docs = searcher.search(q, mode=mode, k=max(KS))
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                rank = first_hit_rank(docs, expected)
                for k in KS:
                    if rank is not None and rank <= k:
                        hits[k] += 1
                rr_total += (1.0 / rank) if rank is not None else 0.0
        except Exception as e:  # noqa: BLE001
            reason = f"{type(e).__name__}: {e}"
            print(f"Skipping mode '{mode}': {reason}")
            skipped_modes.append((mode, reason))
            continue
        n = len(verified)
        rows.append(
            {
                "mode": mode,
                "hit1": hits[1] / n,
                "hit3": hits[3] / n,
                "hit5": hits[5] / n,
                "mrr": rr_total / n,
                "latency_ms": statistics.mean(latencies_ms),
            }
        )

    if not rows:
        details = "; ".join(f"{m} ({r})" for m, r in skipped_modes)
        raise SystemExit(f"All retrieval modes failed: {details}")

    lines = [
        "# Retrieval Evaluation Results",
        "",
        "## Configuration",
        "",
        f"- **Date (UTC)**: `{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}`",
        f"- **Python**: `{platform.python_version()}`",
        f"- **PDF**: `{pdf_path.name}`",
        f"- **Embedding provider / model**: `{RAG.EMBED_PROVIDER}` / `{RAG.EMBED_ID}`",
        f"- **Reranker model**: `{RAG.RERANK_MODEL}`",
        f"- **Chunk size / overlap**: `{RAG.CHUNK_SIZE}` / `{RAG.CHUNK_OVERLAP}`",
        f"- **k (retrieval top-k)**: `{max(KS)}` (app default `TOP_K={RAG.TOP_K}`)",
        f"- **Expand neighbors (app config `RAG.EXPAND_NEIGHBORS`)**: `{RAG.EXPAND_NEIGHBORS}` "
        "*(NOT applied during component-level `searcher.search()` scoring below; applied during `--llm-check` via `RAG.answer_stream()`.)*",
        f"- **Relevance threshold (`MAX_VECTOR_DISTANCE`)**: `{RAG.MAX_VECTOR_DISTANCE}` "
        "*(NOT applied during component-level `searcher.search()` scoring below; applied during `--llm-check`.)*",
        f"- **Total questions**: `{total}`",
        f"- **Scored questions**: `{len(verified)}`",
        f"- **Unverified questions (excluded)**: `{unverified}`",
        f"- **Chunk count**: `{chunk_count}`",
        f"- **Indexing time**: `{f'{index_time_s:.3f} s' if index_time_s is not None else 'reused existing index'}`",
        f"- **Process RSS memory**: `{f'{rss_mb} MB' if rss_mb is not None else 'unavailable'}`",
        "",
        "## Retrieval Metrics (component-level `searcher.search()`, BEFORE neighbor expansion)",
        "",
        "| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms/q) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['mode']}` | {r['hit1']:.2f} | {r['hit3']:.2f} | {r['hit5']:.2f} | "
            f"{r['mrr']:.2f} | {r['latency_ms']:.1f} |"
        )
    if skipped_modes:
        lines.extend(["", "### Skipped Retrieval Modes", ""])
        for mode, reason in skipped_modes:
            lines.append(f"- `{mode}`: {reason}")

    if args.llm_check:
        key_var = "GROQ_API_KEY" if RAG.LLM_PROVIDER == "groq" else "GEMINI_API_KEY"
        if not os.environ.get(key_var):
            lines.extend(["", "## Answer Quality Check", "", f"Skipped: `{key_var}` is not configured."])
        else:
            lines.extend(
                [
                    "",
                    "## Answer Quality Check (10 questions — manual review required)",
                    "",
                    f"- **LLM provider / model**: `{RAG.LLM_PROVIDER}` / `{RAG.LLM_MODELS[0]}`",
                    "",
                    "| # | Question | Expected Page(s) | Cited Page(s) | TTFA (s) | Answer Preview | Manual Grade (correct / partly / wrong) |",
                    "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
                ]
            )
            for idx, (q, expected) in enumerate(verified[:10], 1):
                t0 = time.perf_counter()
                gen, docs = RAG.answer_stream(kb, q, mode=RAG.DEFAULT_MODE)
                first_piece = next(gen, "")
                ttfa = time.perf_counter() - t0
                rest = "".join(gen)
                full_answer = (first_piece + rest).replace("\n", " ").replace("|", "\\|")
                cited = sorted({RAG.loc(d) for d in RAG.cited_sources(first_piece + rest, docs)})
                exp_str = "\\|".join(str(p) for p in sorted(expected))
                lines.append(
                    f"| {idx} | {q.replace('|', '\\|')} | {exp_str} | {', '.join(cited) or 'none'} | "
                    f"{ttfa:.2f} | {full_answer[:140]} | _pending review_ |"
                )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines) + "\n"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
