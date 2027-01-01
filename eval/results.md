# Retrieval Evaluation Results

## Configuration

- **Date (UTC)**: `2027-01-01T07:33:33+00:00`
- **Python**: `3.12.2`
- **PDF**: `BREVORA_COMPLETE_PROJECT_GUIDE.pdf`
- **Embedding provider / model**: `local` / `local:BAAI/bge-small-en-v1.5`
- **Reranker model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Chunk size / overlap**: `1000` / `150`
- **k (retrieval top-k)**: `5` (app default `TOP_K=6`)
- **Expand neighbors**: `True`
- **Relevance threshold (`MAX_VECTOR_DISTANCE`)**: `0.95`
- **Verified questions scored**: `30` (skipped unverified: `0`)
- **Chunk count**: `80`
- **Indexing time**: `reused existing index` *(measured on initial `--rebuild` run: `52.606 s`)*
- **Process RSS memory**: `87.0 MB` *(before model load; measured on `--rebuild` run after loading embeddings: `776.0 MB`)*
- **Notes**:
  - `expected_page` labels in `eval/questions.csv` are AI-labelled from PDF text and user spot-checked (not independently gold-standard annotated).
  - Latency reflects execution order with `Searcher._qcache`: on the `--rebuild` run (where embeddings were already loaded), latencies were `sim=38.6 ms/q`, `mmr=20.2 ms/q`, `hybrid=6.3 ms/q`, `rerank=1321.1 ms/q`. On this reused-index run, `sim` (`1204.1 ms/q`) absorbed the one-time cold `LocalEmbeddings` load on query 1 while `mmr` (`5.2 ms/q`) and `hybrid` (`5.9 ms/q`) reused cached query vectors.

## Retrieval Metrics (page-level match)

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sim` | 0.73 | 0.87 | 0.87 | 0.79 | 1204.1 |
| `mmr` | 0.73 | 0.87 | 0.93 | 0.81 | 5.2 |
| `hybrid` | 0.87 | 0.93 | 0.97 | 0.90 | 5.9 |
| `rerank` | 0.90 | 0.93 | 0.93 | 0.91 | 1495.4 |

## Answer Quality Check (10 questions — manual review required)

- **LLM provider / model**: `groq` / `openai/gpt-oss-120b`
- **No accuracy percentage reported**: 10 samples require manual grading (`correct` / `partly correct` / `wrong`).

| # | Question | Expected Page(s) | Cited Page(s) | TTFA (s) | Answer Preview | Manual Grade (correct / partly / wrong) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | What core problem does Brevora solve and what makes it offline-first? | 2\|3\|15 | p.15, p.2 | 3.69 | **Core problem Brevora solves**   - Organizations spend many hours each week manually compiling Minutes of the Meeting (MOM), suffer from “m | _pending review_ |
| 2 | What are the five main layers in Brevora's high-level system architecture? | 4 | p.4 | 1.86 | The high‑level architecture of Brevora is organized into five stacked layers:  1. **Ingestion Layer** – handles input media (MP3, WAV, MP4,  | _pending review_ |
| 3 | Which Python library and minimum version are used for the Brevora user interface? | 5 | p.5 | 5.82 | The Brevora user interface is built with **Streamlit**, requiring at least **version 1.37.0**. [BREVORA_COMPLETE_PROJECT_GUIDE.pdf p.5] | _pending review_ |
| 4 | Why is a Hamming window function applied before extracting spectral features? | 6 | p.5 | 20.08 | A Hamming window is multiplied with each analysis frame **before** the Fourier transform so that the abrupt edges of the finite‑length segme | _pending review_ |
| 5 | How are linear frequencies converted to the Mel scale and how many triangular filterbanks are used? | 6 | p.6 | 20.70 | **Conversion from linear frequency (Hz) to the Mel scale**  The guide maps a linear frequency *f* (in hertz) to its perceptual Mel value *m* | _pending review_ |
| 6 | How is the fundamental pitch period selected from autocorrelation and what confirms a frame is voiced? | 7\|17 | p.6, p.7 | 23.75 | **Selection of the fundamental pitch period ( τ* ) from the autocorrelation**  1. **Frame preparation** – Speech is split into 35 ms windows | _pending review_ |
| 7 | How does TextRank represent a transcript as a graph for extractive summarization? | 8\|17 | p.12, p.18, p.8 | 25.37 | **Graph representation in TextRank**  1. **Vertices** – Each sentence in the transcript becomes a node (vertex) of an undirected graph. The  | _pending review_ |
| 8 | How does Brevora handle long transcripts that exceed the transformer token window? | 8\|12\|18 | p.14, p.15, p.16, p.18, p.21, p.3 | 25.30 | **How Brevora processes transcripts that are longer than the transformer’s token window**  1. **Sliding‑Window Semantic Chunker**      - Bre | _pending review_ |
| 9 | What are ROUGE-1, ROUGE-2, and ROUGE-L used to measure in summary evaluation? | 10\|19 | p.10 | 20.38 | ROUGE‑1, ROUGE‑2 and ROUGE‑L are recall‑oriented metrics that quantify how well a generated summary matches a reference summary:  * **ROUGE‑ | _pending review_ |
| 10 | Why does the codebase prefer Path.resolve() over plain string concatenation for file paths? | 11 | p.11 | 24.03 | The codebase uses **`Path.resolve()`** rather than naïve string concatenation because it automatically normalizes the path for the operating | _pending review_ |
