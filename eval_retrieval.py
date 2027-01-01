"""Retrieval evaluation for the Brevora Notes Assistant (no LLM calls, no generation quota).

Usage
    python eval_retrieval.py                    # compare modes at your current chunk settings
    python eval_retrieval.py --chunks 600,1000,1500   # also compare chunk sizes (builds indexes)

A question counts as found when a retrieved chunk contains one of its `must`
phrases (lower-case match). Phrases were checked against the PDF text.
"""

import argparse

import RAG

# (question, [phrases any of which must appear in a retrieved chunk])
TESTS = [
    ("How are the voice features scaled before the speaker clustering step?", ["standardscaler"]),
    (
        "How does keeping several candidate sequences differ from always picking the top token?",
        ["beam search"],
    ),
    ("How was the smaller summarization network trained from the larger one?", ["knowledge distillation"]),
    ("In the large-scale design, what keeps audio streaming from overwhelming the GPUs?", ["kafka"]),
    ("How many automated test cases does the project include?", ["7 test cases"]),
    ("How are the tables styled in the generated PDF reports?", ["zebra"]),
    ("What guarantees PageRank converges to a unique result?", ["perron"]),
    ("What is used to drop silence before transcription at scale?", ["silero"]),
    ("Which decoding method does the local summarizer use and why?", ["do_sample"]),
    ("Which data protection regulations motivate the privacy design?", ["gdpr"]),
    ("What future model could give multilingual abstractive summaries?", ["mt5"]),
    ("How does the speech model align words to time stamps?", ["dynamic time warping"]),
    ("What happens when the audio is in a language other than English?", ["translate"]),
    ("What can a user do if a speaker is assigned the wrong label?", ["alias"]),
    ("How was the diarizer tested without real recordings?", ["sine wave"]),
    ("What happens if the audio file does not exist?", ["filenotfounderror"]),
    ("How many parameters does the local summarization model have?", ["306m"]),
    ("Why is the audio sampled at 16 kHz?", ["nyquist"]),
    ("What would improve diarization in crowded meetings?", ["x-vector", "ecapa"]),
    ("How does the system deal with people talking at once?", ["overlapping speech"]),
    ("Which window function reduces spectral leakage?", ["hamming"]),
    ("How are frequencies converted to the Mel scale?", ["2595"]),
    ("Why was a heavy diarization library avoided?", ["pyannote"]),
    ("What audio codec is used in the production architecture?", ["opus"]),
    ("How do inference workers autoscale?", ["keda"]),
    ("Which library writes the Word documents?", ["python-docx"]),
]

# Topics the PDF never covers (checked: no 'author', 'price', 'dataset', 'android', 'word error').
UNANSWERABLE = [
    "What is the capital of France?",
    "Who won the 2022 football world cup?",
    "What is the monthly price of Brevora?",
    "Who are the authors of the Brevora project?",
    "What word error rate did Whisper achieve on your test meetings?",
    "What dataset was used to train the diarizer?",
    "Which Android app version supports Brevora?",
]

# Multi-fact questions: ALL phrases must be in the context sent to the LLM.
# These catch answers that are cut in half by a chunk or page boundary.
COVERAGE = [
    ("How does Brevora perform speaker diarization?", ["timestamp boundaries", "standardscaler", "kmeans"]),
    (
        "How does Brevora extract action items without a cloud LLM?",
        ["modal commitments", "deadline extraction"],
    ),
    ("What are the limitations and future work of the project?", ["streaming", "ecapa", "mt5"]),
    (
        "How does the sliding window handle meetings that are too long for the transformer?",
        ["450 words", "second-stage", "1024"],
    ),
    ("Why is Brevora better for privacy than cloud meeting tools?", ["gdpr", "host cpu"]),
    (
        "What does the large-scale production design use to handle streaming audio?",
        ["kafka", "silero", "triton"],
    ),
    ("How does Brevora decide a speaker's gender from pitch?", ["152.0", "bimodal"]),
    ("How is the project tested?", ["7 test cases", "sine wave"]),
]

KS = (1, 3, 5)


def open_kb(path, chunk_size=RAG.CHUNK_SIZE, overlap=RAG.CHUNK_OVERLAP):
    """Open (or build from the PDF) the index used for evaluation."""
    kb = RAG.KnowledgeBase(path, chunk_size=chunk_size, overlap=overlap)
    if kb.stale:  # built with another embedding model: start again from the PDF
        kb.reset()
    if not kb.files():
        print(f"Building {path} from {RAG.PDF_PATH} ...")
        kb.add_file(RAG.PDF_PATH)
    return kb


def first_hit(docs, phrases):
    for i, d in enumerate(docs, 1):
        text = d.page_content.lower()
        if any(p in text for p in phrases):
            return i
    return None


def evaluate(searcher, mode, verbose=False):
    hits = {k: 0 for k in KS}
    rr = 0.0
    for q, must in TESTS:
        docs = searcher.search(q, mode=mode, k=max(KS))
        first = first_hit(docs, must)
        for k in KS:
            if first and first <= k:
                hits[k] += 1
        rr += 1 / first if first else 0.0
        if verbose and (first is None or first > 1):
            print(f"   {'MISSED' if first is None else 'rank ' + str(first):<7}| {q}")
    n = len(TESTS)
    return {**{f"Hit@{k}": hits[k] / n for k in KS}, "MRR": rr / n}


def print_table(rows):
    cols = [f"Hit@{k}" for k in KS] + ["MRR"]
    print(f"{'setting':<22}" + "".join(f"{c:>9}" for c in cols))
    for name, r in rows:
        print(f"{name:<22}" + "".join(f"{r[c]:>9.2f}" for c in cols))


def parse_chunk_sizes(raw):
    """Parse and validate comma-separated positive chunk sizes."""
    if not raw.strip():
        return []
    sizes = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty chunk size entry in {raw!r}; use e.g. '600,1000,1500'.")
        try:
            size = int(token)
        except ValueError as e:
            raise ValueError(f"Invalid chunk size {token!r}; must be a positive integer.") from e
        if size <= 0:
            raise ValueError(f"Invalid chunk size {size}; must be > 0.")
        sizes.append(size)
    return sizes


def top_rerank_score(searcher, query):
    """Return the highest cross-encoder score for query, or None if no candidates/scores exist."""
    docs = searcher.search(query, mode="hybrid", k=20)
    if not docs:
        return None
    scores = searcher.rerank_scores(query, docs)
    return max(scores) if scores else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="", help="comma list of chunk sizes, e.g. 600,1000,1500")
    ap.add_argument("--verbose", action="store_true", help="show questions not ranked first")
    args = ap.parse_args()

    try:
        sizes = parse_chunk_sizes(args.chunks)
    except ValueError as e:
        raise SystemExit(f"Argument error: {e}") from e

    # ---- 1. compare retrieval modes at current chunk settings ----------------
    searcher = open_kb("brevora_index").searcher
    if searcher is None or not searcher.docs:
        raise SystemExit("Index is empty; add documents before running eval_retrieval.py.")
    print(f"Chunks in index: {len(searcher.docs)} | questions: {len(TESTS)}\n")
    rows = []
    skipped = []
    for mode in RAG.MODES:
        try:
            if args.verbose:
                print(f"[{mode}]")
            rows.append((mode, evaluate(searcher, mode, args.verbose)))
        except Exception as e:  # noqa: BLE001
            reason = f"{type(e).__name__}: {e}"
            print(f"Skipping {mode}: {reason}")
            skipped.append((mode, reason))
    if not rows:
        raise SystemExit("All retrieval modes failed: " + "; ".join(f"{m} ({r})" for m, r in skipped))
    print()
    print_table(rows)
    if skipped:
        print("\nWARNING: Incomplete benchmark — skipped mode(s):")
        for mode, reason in skipped:
            print(f"  - {mode}: {reason}")

    # ---- 2. unanswerable questions: can scores tell them apart? --------------
    print("\nTop vector distance (lower = closer). Answerable vs unanswerable:")
    ans = [
        searcher.vector.similarity_search_with_score_by_vector(searcher.embed(q), k=1)[0][1] for q, _ in TESTS
    ]
    una = [
        searcher.vector.similarity_search_with_score_by_vector(searcher.embed(q), k=1)[0][1]
        for q in UNANSWERABLE
    ]
    print(f"  answerable   : min {min(ans):.3f}  max {max(ans):.3f}")
    print(f"  unanswerable : min {min(una):.3f}  max {max(una):.3f}")
    if min(una) > max(ans):
        print(f"  -> a distance cutoff between {max(ans):.3f} and {min(una):.3f} separates them.")
    else:
        print("  -> the ranges overlap: a distance cutoff alone is not reliable.")

    if "rerank" in dict(rows):
        print("\nCross-encoder top score (higher = more relevant):")
        a2 = [s for s in (top_rerank_score(searcher, q) for q, _ in TESTS) if s is not None]
        u2 = [s for s in (top_rerank_score(searcher, q) for q in UNANSWERABLE) if s is not None]
        if a2 and u2:
            print(f"  answerable   : min {min(a2):.2f}  max {max(a2):.2f}")
            print(f"  unanswerable : min {min(u2):.2f}  max {max(u2):.2f}")
            if max(u2) < min(a2):
                print(f"  -> a rerank-score cutoff between {max(u2):.2f} and {min(a2):.2f} separates them.")
            else:
                print("  -> the ranges overlap: keep the prompt's 'Not found' rule as the safety net.")
        else:
            print("  -> skipped: reranker returned no scores for answerable/unanswerable queries.")

    # ---- 2b. coverage of multi-fact questions, with and without neighbours ----
    print("\nCoverage: are ALL needed facts inside the context sent to the LLM?")
    for mode in dict(rows):
        got = {False: 0, True: 0}
        for q, must in COVERAGE:
            docs = searcher.search(q, mode=mode)
            for expand in (False, True):
                ctx = " ".join(d.page_content.lower() for d in (searcher.expand(docs) if expand else docs))
                got[expand] += all(p in ctx for p in must)
        print(f"  {mode:<7} plain {got[False]}/{len(COVERAGE)}   with neighbours {got[True]}/{len(COVERAGE)}")

    # ---- 3. optional chunk-size comparison -----------------------------------
    if sizes:
        print("\nChunk-size comparison (hybrid mode; first run builds each index):")
        chunk_rows = []
        for cs in sizes:
            ov = max(50, cs * 15 // 100)
            s = open_kb(f"data/eval_cs_{cs}", cs, ov).searcher
            if s is None or not s.docs:
                print(f"  Skipping size {cs}: empty index.")
                continue
            chunk_rows.append((f"size {cs} / ov {ov}", evaluate(s, "hybrid")))
        if chunk_rows:
            print()
            print_table(chunk_rows)


if __name__ == "__main__":
    main()
