"""Unit tests for RAG.py (no network, no real API keys, no model downloads)."""

import json

import pytest
from docx import Document as DocxDocument
from langchain_core.documents import Document
from pptx import Presentation

import RAG
from tests.conftest import FakeEmbeddings, FakeLLM


def _write_minimal_pdf(path, text="Hello Brevora PDF"):
    safe = text.replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offs = []
    for o in objs:
        offs.append(len(pdf))
        pdf.extend(o)
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offs:
        pdf.extend(f"{off:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(bytes(pdf))


def test_load_file_all_supported_formats_and_labels(tmp_path):
    pdf_p = tmp_path / "sample.pdf"
    _write_minimal_pdf(pdf_p, "PDF page text")
    pdf_docs = RAG.load_file(pdf_p)
    assert len(pdf_docs) == 1
    assert "PDF page text" in pdf_docs[0].page_content
    assert RAG.loc(pdf_docs[0]) == "p.1"
    assert RAG.src(pdf_docs[0]) == "sample.pdf"

    docx_p = tmp_path / "sample.docx"
    d = DocxDocument()
    d.add_paragraph("Word paragraph content")
    tbl = d.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "ColA"
    tbl.cell(0, 1).text = "ColB"
    d.save(docx_p)
    docx_docs = RAG.load_file(docx_p)
    assert "Word paragraph content" in docx_docs[0].page_content
    assert "ColA | ColB" in docx_docs[0].page_content
    assert RAG.loc(docx_docs[0]) == "part 1"

    pptx_p = tmp_path / "sample.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Slide Title"
    slide.placeholders[1].text = "Slide Body"
    prs.save(pptx_p)
    pptx_docs = RAG.load_file(pptx_p)
    assert "Slide Title" in pptx_docs[0].page_content
    assert RAG.loc(pptx_docs[0]) == "slide 1"

    txt_p = tmp_path / "sample.txt"
    txt_p.write_text("Alpha paragraph\n\nBeta paragraph", encoding="utf-8")
    txt_docs = RAG.load_file(txt_p)
    assert RAG.loc(txt_docs[0]) == "part 1"

    md_p = tmp_path / "sample.md"
    md_p.write_text("# Heading\n\nMarkdown body", encoding="utf-8")
    md_docs = RAG.load_file(md_p)
    assert RAG.loc(md_docs[0]) == "part 1"
    assert "Markdown body" in md_docs[0].page_content

    bad_p = tmp_path / "sample.xyz"
    bad_p.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        RAG.load_file(bad_p)

    empty_p = tmp_path / "empty.txt"
    empty_p.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        RAG.load_file(empty_p)


def test_chunk_metadata_preserved_and_expand_rules(tmp_path):
    fa = tmp_path / "a.txt"
    fb = tmp_path / "b.txt"
    fa.write_text("\n\n".join(f"FileA chunk {i} " + ("a " * 350) for i in range(4)), encoding="utf-8")
    fb.write_text("FileB chunk 0 " + ("b " * 350), encoding="utf-8")

    kb = RAG.KnowledgeBase(
        tmp_path / "idx",
        embeddings=FakeEmbeddings(),
        embed_id="fake:bow",
        chunk_size=500,
        overlap=50,
        rate_limited=False,
    )
    kb.add_file(fa)
    kb.add_file(fb)

    s = kb.searcher
    assert all(d.metadata.get("source") and d.metadata.get("label") for d in s.docs)

    # Pick a middle chunk of a.txt and verify expand stays inside a.txt, restores reading order, and caps chars
    a_indices = [i for i, d in enumerate(s.docs) if RAG.src(d) == "a.txt"]
    last_a = s.docs[a_indices[-1]]
    expanded = s.expand([last_a], top_n=1)
    assert all(RAG.src(d) == "a.txt" for d in expanded)
    positions = [s._pos[RAG._key(d)] for d in expanded]
    assert positions == sorted(positions)

    capped = s.expand([s.docs[a_indices[1]]], top_n=1, max_chars=len(s.docs[a_indices[1]].page_content) + 10)
    assert len(capped) == 1


def test_is_toc_detection():
    toc_doc = Document(
        page_content=(
            "1. Introduction ........ 1\n"
            "2. Architecture ........ 4\n"
            "3. Evaluation .......... 9\n"
            "4. Conclusion .......... 15\n"
        )
    )
    prose_doc = Document(
        page_content=(
            "Hybrid search fuses dense vectors and BM25.\n"
            "Reciprocal rank fusion merges rankings.\n"
            "Cross-encoders rerank the top candidates.\n"
            "Neighbor chunks preserve context across breaks.\n"
        )
    )
    short_doc = Document(page_content="1. Intro .... 1\n2. Body .... 2")
    assert RAG._is_toc(toc_doc) is True
    assert RAG._is_toc(prose_doc) is False
    assert RAG._is_toc(short_doc) is False


def test_retrieval_query_followup_detection():
    hist = [
        {"role": "user", "content": "How does Brevora perform diarization?"},
        {"role": "assistant", "content": "It uses MFCC features and KMeans."},
    ]
    assert RAG._retrieval_query("and why?", hist) == "How does Brevora perform diarization? and why?"
    assert (
        RAG._retrieval_query("explain it more", hist)
        == "How does Brevora perform diarization? explain it more"
    )
    # Standalone short query should NOT be polluted by history
    assert RAG._retrieval_query("speaker diarization", hist) == "speaker diarization"
    # Long follow-up (>= 8 words) stays standalone
    long_q = "Can you explain the full clustering pipeline in more detail please?"
    assert RAG._retrieval_query(long_q, hist) == long_q


def test_retry_seconds_and_short_error_redacts_secrets():
    assert RAG._retry_seconds("Please try again in 250ms") == pytest.approx(0.25)
    assert RAG._retry_seconds("Please try again in 6.34s") == pytest.approx(6.34)
    assert RAG._retry_seconds("retry in 1m2.5s") == pytest.approx(62.5)
    assert RAG._retry_seconds("retry in 1h0m5s") == pytest.approx(3605.0)
    assert RAG._retry_seconds("no retry hint") is None

    msg = "413 Request failed for Bearer gsk_supersecretkey12345 Limit 6000, Requested 8500 " + ("z" * 200)
    short = RAG._short_error(msg)
    assert "gsk_supersecretkey12345" not in short
    assert "[REDACTED]" in short
    assert "[limit 6000 tokens, requested 8500]" in short
    assert len(short) <= 210


def test_call_llm_fallback_dead_skip_empty_and_429_wait(monkeypatch):
    sleeps = []
    monkeypatch.setattr(RAG.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"flaky": 0}

    def get_llm(name):
        if name == "dead":
            return FakeLLM(invoke_fn=lambda p, **kw: (_ for _ in ()).throw(RuntimeError("decommissioned")))
        if name == "empty":
            return FakeLLM(invoke_fn=lambda p, **kw: "<think>hidden</think>   ")
        if name == "flaky":

            def flaky(p, **kw):
                attempts["flaky"] += 1
                if attempts["flaky"] == 1:
                    raise RuntimeError("429 Rate limit: try again in 2s")
                return "recovered reply"

            return FakeLLM(invoke_fn=flaky)
        return FakeLLM(invoke_fn=lambda p, **kw: "unused")

    monkeypatch.setattr(RAG, "get_llm", get_llm)
    monkeypatch.setattr(RAG, "LLM_MODELS", ["dead", "empty", "flaky"])

    assert RAG.call_llm("hello") == "recovered reply"
    assert "dead" in RAG._dead_models
    assert sleeps == [3.0]

    # When all fail, returns formatted All models failed string
    monkeypatch.setattr(RAG, "LLM_MODELS", ["dead", "empty"])
    out = RAG.call_llm("hello")
    assert out.startswith("All models failed:")
    assert "skipped" in out


def test_shrinking_retries_after_413():
    calls = []

    def run(cap, use_history, mt):
        calls.append((cap, use_history, mt))
        if cap is None:
            return "All models failed:\n[m1] 413 Request too large", ["d1", "d2"]
        return "ok", ["d1"]

    text, docs = RAG._shrinking(run)
    assert text == "ok"
    assert docs == ["d1"]
    assert calls == [(None, True, None), (4000, True, 1500)]


def test_parse_quiz_valid_and_malformed():
    good = (
        "Here you go:\n```json\n"
        + json.dumps(
            [
                {
                    "question": "Q1",
                    "options": ["A", "B", "C", "D"],
                    "answer_index": 2,
                    "explanation": "Because C.",
                },
                {"question": "Bad index", "options": ["A", "B"], "answer_index": 9},
                {"missing": "fields"},
            ]
        )
        + "\n```"
    )
    parsed = RAG.parse_quiz(good)
    assert len(parsed) == 1
    assert parsed[0]["answer_index"] == 2

    assert RAG.parse_quiz("not json at all") is None
    assert RAG.parse_quiz("[]") is None
    assert RAG.parse_quiz("[{broken json}]") is None


def test_cited_sources_boundary_and_fallback():
    d1 = Document(page_content="one", metadata={"source": "guide.pdf", "page": 0, "label": "p.1"})
    d10 = Document(page_content="ten", metadata={"source": "guide.pdf", "page": 9, "label": "p.10"})
    d2 = Document(page_content="two", metadata={"source": "slides.pptx", "page": 1, "label": "slide 2"})

    # Citing p.10 must NOT falsely match p.1
    hits = RAG.cited_sources("See [guide.pdf p.10] for details.", [d1, d10, d2])
    assert hits == [d10]

    # Falls back to all docs when no citation matches
    assert RAG.cited_sources("Unformatted answer.", [d1, d10]) == [d1, d10]


def test_knowledge_base_lifecycle_rollback_stale_and_rebuild(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTES_DATA_DIR", str(tmp_path))
    files_dir = tmp_path / "files"
    files_dir.mkdir()
    f1 = files_dir / "one.txt"
    f1.write_text("First document about transformers.", encoding="utf-8")
    f2 = files_dir / "two.txt"
    f2.write_text("Second document about FAISS.", encoding="utf-8")

    emb = FakeEmbeddings()
    kb = RAG.KnowledgeBase(tmp_path / "idx", embeddings=emb, embed_id="fake:v1", rate_limited=False)
    n1 = kb.add_file(f1)
    assert n1 >= 1
    assert kb.files() == ["one.txt"]
    assert kb.chunk_count("one.txt") == n1

    # Duplicate raises ValueError
    with pytest.raises(ValueError, match="already attached"):
        kb.add_file(f1)

    # Failed add on batch 2 rolls back batch 1 without leaving partial file in index
    big_f = files_dir / "big.txt"
    big_f.write_text("\n\n".join(f"Batch chunk {i} " + ("x " * 120) for i in range(25)), encoding="utf-8")

    class FailSecondBatch(FakeEmbeddings):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("boom")
            return super().embed_documents(texts)

    kb_fail = RAG.KnowledgeBase(
        tmp_path / "idx",
        embeddings=FailSecondBatch(),
        chunk_size=200,
        overlap=20,
        embed_id="fake:v1",
        rate_limited=False,
    )
    with pytest.raises(RuntimeError, match="boom"):
        kb_fail.add_file(big_f)
    assert kb_fail.files() == ["one.txt"]
    big_f.unlink()

    # Add f2 cleanly, then remove f1 and verify stale rebuild respects disk files
    kb = RAG.KnowledgeBase(tmp_path / "idx", embeddings=emb, embed_id="fake:v1", rate_limited=False)
    kb.add_file(f2)
    assert kb.files() == ["one.txt", "two.txt"]
    kb.remove_file("one.txt")
    f1.unlink()
    assert kb.files() == ["two.txt"]

    # Stale index detection when embed_id changes
    kb_new = RAG.KnowledgeBase(tmp_path / "idx", embeddings=emb, embed_id="fake:v2", rate_limited=False)
    assert kb_new.stale is True
    assert kb_new.vector is None
    res = kb_new.rebuild(files_dir)
    assert res == [("two.txt", 1)]
    assert kb_new.stale is False
    assert kb_new.files() == ["two.txt"]


def test_throttle_with_simulated_clock(monkeypatch):
    clock = [100.0]
    waits = []

    def fake_time():
        return clock[0]

    def fake_sleep(sec):
        waits.append(sec)
        clock[0] += sec

    monkeypatch.setattr(RAG.time, "time", fake_time)
    monkeypatch.setattr(RAG.time, "sleep", fake_sleep)

    th = RAG._Throttle(per_min=100)
    th.wait(60)
    assert waits == []
    # Next 60 tokens exceed 100/min -> waits until 60s window expires
    th.wait(60, on_wait=lambda s: waits.append(("cb", s)))
    assert any(isinstance(w, tuple) and w[0] == "cb" for w in waits)
    assert clock[0] >= 160.0


def test_rerank_available_uses_find_spec_without_importing(monkeypatch):
    import importlib.util
    import sys

    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object() if name == "sentence_transformers" else None
    )
    assert RAG.rerank_available() is True
    assert "sentence_transformers" not in sys.modules

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert RAG.rerank_available() is False


def test_lazy_embeddings_deferred_until_embed_call(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTES_DATA_DIR", str(tmp_path))
    calls = {"n": 0}
    fake = FakeEmbeddings()

    def spy_get_embeddings():
        calls["n"] += 1
        return fake

    monkeypatch.setattr(RAG, "get_embeddings", spy_get_embeddings)

    idx_dir = tmp_path / "lazy_idx"
    kb = RAG.KnowledgeBase(idx_dir, embed_id="fake:lazy", rate_limited=False)
    assert calls["n"] == 0

    doc = tmp_path / "note.txt"
    doc.write_text("Lazy embedding initialization test passage.", encoding="utf-8")
    kb.add_file(doc)
    assert calls["n"] >= 1

    # Reopening an existing saved index does not instantiate embeddings either
    calls["n"] = 0
    kb_reopen = RAG.KnowledgeBase(idx_dir, embed_id="fake:lazy", rate_limited=False)
    assert calls["n"] == 0
    assert kb_reopen.files() == ["note.txt"]

    # Querying triggers lazy embedding lookup
    kb_reopen.searcher.search("lazy embedding", mode="sim", k=1)
    assert calls["n"] >= 1


def test_retrieve_returns_empty_when_below_relevance_threshold(tmp_path, monkeypatch):
    txt = tmp_path / "notes.txt"
    txt.write_text("FAISS vector search and BM25 hybrid retrieval.", encoding="utf-8")
    kb = RAG.KnowledgeBase(
        tmp_path / "idx", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False
    )
    kb.add_file(txt)

    # Set a strict vector distance threshold that an unrelated query exceeds
    monkeypatch.setattr(RAG, "MAX_VECTOR_DISTANCE", 0.5)
    assert RAG.retrieve(kb, "chocolate birthday cake recipe", mode="sim") == []


def test_answer_and_stream_skip_llm_when_no_relevant_chunks(tmp_path, monkeypatch):
    txt = tmp_path / "notes.txt"
    txt.write_text("FAISS vector search and BM25 hybrid retrieval.", encoding="utf-8")
    kb = RAG.KnowledgeBase(
        tmp_path / "idx", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False
    )
    kb.add_file(txt)

    llm_calls = {"n": 0}

    def fail_if_called(name):
        llm_calls["n"] += 1
        raise AssertionError("LLM should not be called when nothing relevant is retrieved")

    monkeypatch.setattr(RAG, "MAX_VECTOR_DISTANCE", 0.5)
    monkeypatch.setattr(RAG, "get_llm", fail_if_called)

    text, docs = RAG.answer(kb, "chocolate birthday cake recipe", mode="sim")
    assert RAG.is_not_found(text)
    assert docs == []
    assert llm_calls["n"] == 0

    gen, sdocs = RAG.answer_stream(kb, "chocolate birthday cake recipe", mode="sim")
    assert RAG.is_not_found("".join(gen))
    assert sdocs == []
    assert llm_calls["n"] == 0


def test_version_matches_pyproject():
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert RAG.VERSION == expected


def test_knowledge_base_refuses_pickle_index_outside_data_dir(tmp_path, monkeypatch):
    trusted_dir = tmp_path / "trusted_data"
    outside_dir = tmp_path / "untrusted_outside"
    trusted_dir.mkdir()
    outside_dir.mkdir()
    (outside_dir / "index.faiss").write_bytes(b"fake")
    (outside_dir / "index.pkl").write_bytes(b"fake")
    (outside_dir / "embed.json").write_text(json.dumps({"id": "fake:v1"}), encoding="utf-8")

    monkeypatch.setenv("NOTES_DATA_DIR", str(trusted_dir))
    with pytest.raises(ValueError, match="outside trusted data directory"):
        RAG.KnowledgeBase(outside_dir, embeddings=FakeEmbeddings(), embed_id="fake:v1", rate_limited=False)


def _write_blank_pdf(path):
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offs = []
    for o in objs:
        offs.append(len(pdf))
        pdf.extend(o)
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offs:
        pdf.extend(f"{off:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(bytes(pdf))


def test_pdf_validation_header_corrupt_encrypted_scanned_and_size(tmp_path, monkeypatch):
    # Fake PDF missing %PDF- magic header
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("definitely not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="missing %PDF- header"):
        RAG.load_file(fake_pdf)

    # Corrupted PDF with valid %PDF- prefix
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n\x00\xffbroken content")
    with pytest.raises(ValueError, match="corrupted or malformed"):
        RAG.load_file(corrupt_pdf)

    # Scanned/blank PDF with no extractable text
    blank_pdf = tmp_path / "scanned.pdf"
    _write_blank_pdf(blank_pdf)
    with pytest.raises(ValueError, match="scanned PDF"):
        RAG.load_file(blank_pdf)

    # Encrypted PDF
    import pypdf

    class FakeEncryptedReader:
        is_encrypted = True

        def __init__(self, _path):
            pass

    monkeypatch.setattr(pypdf, "PdfReader", FakeEncryptedReader)
    enc_pdf = tmp_path / "encrypted.pdf"
    enc_pdf.write_bytes(b"%PDF-1.4\nplaceholder")
    with pytest.raises(ValueError, match="encrypted or password-protected"):
        RAG.load_file(enc_pdf)

    # Upload size limit enforced
    monkeypatch.setattr(RAG, "MAX_UPLOAD_MB", 1)
    with pytest.raises(ValueError, match="upload size limit"):
        RAG.validate_upload("big.pdf", 2 * 1024 * 1024, b"%PDF-")


def test_all_four_retrieval_modes_offline(tmp_path, monkeypatch):
    doc = tmp_path / "topics.txt"
    doc.write_text(
        "\n\n".join(
            [
                "BM25 keyword matching excels at exact acronyms like KEDA and MFCC.",
                "FAISS dense vectors capture semantic meaning for meeting summaries.",
                "Reciprocal Rank Fusion combines vector and keyword rankings.",
                "Cross-encoder reranking scores query and passage pairs jointly.",
            ]
        ),
        encoding="utf-8",
    )
    kb = RAG.KnowledgeBase(
        tmp_path / "idx",
        embeddings=FakeEmbeddings(),
        embed_id="fake:bow",
        chunk_size=200,
        overlap=20,
        rate_limited=False,
    )
    kb.add_file(doc)
    s = kb.searcher

    for mode in ("sim", "mmr", "hybrid"):
        docs = s.search("BM25 KEDA acronyms", mode=mode, k=2)
        assert len(docs) == 2

    # Rerank mode tested offline with a fake scorer favoring the BM25/KEDA chunk
    monkeypatch.setattr(
        s,
        "rerank_scores",
        lambda q, cands: [10.0 if "KEDA" in d.page_content else -1.0 for d in cands],
    )
    reranked = s.search("BM25 KEDA acronyms", mode="rerank", k=2)
    assert len(reranked) == 2
    assert "KEDA" in reranked[0].page_content

    with pytest.raises(ValueError, match="Unknown mode"):
        s.search("anything", mode="bogus", k=1)


def test_validate_config_fails_fast_when_keys_missing(monkeypatch):
    monkeypatch.setattr(RAG, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(RAG, "EMBED_PROVIDER", "local")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        RAG.validate_config(require_llm=True, require_embed=True)

    monkeypatch.setattr(RAG, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(RAG, "EMBED_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        RAG.validate_config(require_llm=True, require_embed=True)


def test_secret_redacting_log_filter():
    import logging

    rec = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Failed with key gsk_abc123SECRET and arg %s",
        args=("Bearer my-secret-token",),
        exc_info=None,
    )
    flt = RAG._SecretRedactingFilter()
    assert flt.filter(rec) is True
    assert "gsk_abc123SECRET" not in rec.msg
    assert "my-secret-token" not in rec.args[0]
    assert "[REDACTED]" in rec.msg
    assert "[REDACTED]" in rec.args[0]


@pytest.mark.integration
def test_optional_real_local_embedder_integration():
    import os

    if os.environ.get("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 to run the real local embedding integration test.")
    if not RAG.rerank_available():
        pytest.skip("sentence-transformers is not installed.")
    emb = RAG.LocalEmbeddings()
    vecs = emb.embed_documents(["hybrid search combines dense and sparse retrieval"])
    assert len(vecs) == 1
    assert len(vecs[0]) > 0
