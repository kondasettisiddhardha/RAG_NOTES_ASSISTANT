"""UI smoke tests using streamlit.testing.v1.AppTest (no network, fake LLM & embeddings)."""

import json
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import chats
import RAG
from tests.conftest import ROOT, FakeEmbeddings, FakeLLM


@pytest.fixture
def isolated_app(tmp_path, monkeypatch):
    st.cache_resource.clear()
    data_dir = tmp_path / "data"
    monkeypatch.setenv("NOTES_DATA_DIR", str(data_dir))
    monkeypatch.setattr(chats, "DATA", data_dir)
    monkeypatch.setattr(chats, "CHATS_FILE", data_dir / "chats.json")

    fake_emb = FakeEmbeddings()
    monkeypatch.setattr(RAG, "EMBED_PROVIDER", "local")
    monkeypatch.setattr(RAG, "EMBED_ID", "fake:bow")
    monkeypatch.setattr(RAG, "DEFAULT_MODE", "hybrid")
    monkeypatch.setattr(RAG, "_embeddings", fake_emb)
    monkeypatch.setattr(RAG, "make_embeddings", lambda: fake_emb)
    monkeypatch.setattr(RAG, "get_embeddings", lambda: fake_emb)
    yield data_dir
    st.cache_resource.clear()


def _seed_chat_with_file(
    data_dir, filename="notes.txt", text="Brevora uses FAISS and BM25 for hybrid search."
):
    all_chats = {}
    cid = chats.create(all_chats, title="Test Chat")
    fdir = chats.files_dir(cid)
    doc_path = fdir / filename
    doc_path.write_text(text, encoding="utf-8")
    kb = RAG.KnowledgeBase(
        chats.index_path(cid), embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False
    )
    kb.add_file(doc_path)
    return cid, doc_path


def test_ui_first_load_new_chat_and_delete(isolated_app, monkeypatch):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not at.exception
    first_cid = at.session_state["active"]
    assert len(chats.load_all()) == 1

    # Clicking New Chat when already on an empty chat reuses it
    at.button(key="new_chat").click().run()
    assert not at.exception
    assert at.session_state["active"] == first_cid
    assert len(chats.load_all()) == 1

    # Seed a non-empty chat, verify New Chat creates a fresh chat, then delete the old one
    cid2, _ = _seed_chat_with_file(isolated_app)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.session_state["active"] = cid2
    at.run()
    at.button(key="new_chat").click().run()
    assert not at.exception
    assert at.session_state["active"] != cid2

    # Delete seeded chat from sidebar
    at.button(key=f"del_{cid2}").click().run()
    assert not at.exception
    assert cid2 not in chats.load_all()


def test_ui_attach_file_and_ask_with_xss_escape_and_error_handling(isolated_app, monkeypatch):
    fake_upload = SimpleNamespace(
        name="demo.txt",
        getvalue=lambda: b"Hybrid retrieval combines vector search and BM25.",
    )
    submissions = iter(
        [
            SimpleNamespace(text="What is <script>alert(1)</script> hybrid retrieval?", files=[fake_upload]),
        ]
    )
    orig_chat_input = st.chat_input

    def fake_chat_input(*args, **kwargs):
        orig_chat_input(*args, **kwargs)
        return next(submissions, None)

    monkeypatch.setattr(st, "chat_input", fake_chat_input)
    monkeypatch.setattr(
        RAG,
        "get_llm",
        lambda name: FakeLLM(
            stream_fn=lambda p, **kw: ["Hybrid combines ", "vectors and BM25 [demo.txt part 1]."]
        ),
    )
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not at.exception
    cid = at.session_state["active"]
    saved = chats.load_all()[cid]["messages"]
    # Upload note + user question + assistant answer
    assert any("Added **demo.txt**" in m["content"] for m in saved)
    assert saved[-1]["role"] == "assistant"
    assert "vectors and BM25" in saved[-1]["content"]

    # Subsequent rerun with no new submission renders escaped user pill and per-answer buttons
    at.run()
    assert not at.exception
    html_blobs = "\n".join(m.value for m in at.markdown)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_blobs
    assert "<script>alert(1)</script>" not in html_blobs
    ans_idx = len(saved) - 1
    assert at.button(key=f"act_ask_{cid}_{ans_idx}")
    assert at.button(key=f"act_summarize_{cid}_{ans_idx}")
    assert at.button(key=f"act_quiz_{cid}_{ans_idx}")


def test_ui_streaming_ask_followup_summarize_quiz_and_remove(isolated_app, monkeypatch):
    cid, doc_path = _seed_chat_with_file(isolated_app)
    assert doc_path.exists()

    def stream_fn(prompt, **kwargs):
        if "multiple-choice questions" in prompt:
            yield json.dumps(
                [
                    {
                        "question": "What does Brevora use?",
                        "options": ["FAISS and BM25", "SQL", "Redis", "None"],
                        "answer_index": 0,
                        "explanation": "It uses FAISS and BM25 [notes.txt part 1].",
                    }
                ]
            )
        elif "Write a concise, well-structured summary" in prompt:
            yield "Summary: "
            yield "Hybrid search with FAISS [notes.txt part 1]."
        else:
            yield "Brevora uses "
            yield "FAISS and BM25 [notes.txt part 1]."

    llm = FakeLLM(stream_fn=stream_fn)
    monkeypatch.setattr(RAG, "get_llm", lambda name: llm)
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # 1. Ask a question (streamed, rendered once)
    at.chat_input[0].set_value("What does Brevora use?").run()
    assert not at.exception
    saved = chats.load_all()[cid]["messages"]
    assert saved[-1]["role"] == "assistant"
    assert saved[-1]["content"] == "Brevora uses FAISS and BM25 [notes.txt part 1]."
    assert saved[-1]["sources"]
    md_values = [m.value for m in at.markdown]
    assert md_values.count("Brevora uses FAISS and BM25 [notes.txt part 1].") == 1

    # 2. Follow-up via per-answer Ask button
    ans_idx = len(saved) - 1
    at.button(key=f"act_ask_{cid}_{ans_idx}").click().run()
    assert not at.exception
    assert at.session_state["followup"] == ans_idx

    at.chat_input[0].set_value("Tell me more about it").run()
    assert not at.exception
    assert "followup" not in at.session_state or at.session_state["followup"] is None
    saved = chats.load_all()[cid]["messages"]
    assert len(saved) == 4

    # Every assistant text answer has per-answer action buttons
    for idx, msg in enumerate(saved):
        if msg["role"] == "assistant" and msg.get("kind") in ("text", "quiz"):
            assert at.button(key=f"act_ask_{cid}_{idx}")
            assert at.button(key=f"act_summarize_{cid}_{idx}")
            assert at.button(key=f"act_quiz_{cid}_{idx}")

    # 3. Summarize via per-answer Summarize button (streamed)
    ans2_idx = len(saved) - 1
    at.button(key=f"act_summarize_{cid}_{ans2_idx}").click().run()
    assert not at.exception
    saved = chats.load_all()[cid]["messages"]
    assert "Hybrid search with FAISS [notes.txt part 1]." in saved[-1]["content"]

    # 4. Quiz via per-answer Quiz button (non-streamed JSON)
    ans3_idx = len(saved) - 1
    at.button(key=f"act_quiz_{cid}_{ans3_idx}").click().run()
    assert not at.exception
    saved = chats.load_all()[cid]["messages"]
    assert saved[-1]["kind"] == "quiz"
    assert len(saved[-1]["quiz"]) == 1

    # 5. Removing document deletes both FAISS chunks and disk copy
    at.button(key=f"rm_{cid}_notes.txt").click().run()
    assert not at.exception
    assert not doc_path.exists()
    kb_after = RAG.KnowledgeBase(chats.index_path(cid), embeddings=FakeEmbeddings(), embed_id="fake:bow")
    assert kb_after.files() == []


def test_ui_all_models_failed_redacted_and_no_actions(isolated_app, monkeypatch):
    cid, _ = _seed_chat_with_file(isolated_app)

    def fail_stream(p, **kw):
        raise RuntimeError("401 Invalid API key gsk_secretvalue99999999")
        yield  # pragma: no cover

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(stream_fn=fail_stream))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    at.chat_input[0].set_value("Hello?").run()
    assert not at.exception
    saved = chats.load_all()[cid]["messages"]
    assert saved[-1]["content"].startswith("All models failed:")
    assert "gsk_secretvalue99999999" not in saved[-1]["content"]
    assert saved[-1]["sources"] == []
    # Action buttons are suppressed on failed replies
    with pytest.raises(KeyError):
        at.button(key=f"act_ask_{cid}_{len(saved) - 1}")


def test_ui_theme_toggle_light_and_dark(isolated_app):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "Dark"
    assert "#09090B" in at.html[0].value

    at.session_state["theme_mode"] = "Light"
    at.run()
    assert not at.exception
    assert "#FFFFFF" in at.html[0].value


def test_ui_long_history_collapsed_and_targeted_cache_eviction(isolated_app, monkeypatch):
    c_long, _ = _seed_chat_with_file(isolated_app, filename="long.txt", text="Long history test text.")
    all_chats = chats.load_all()
    c_other = chats.create(all_chats, title="Other Chat")
    other_path = chats.files_dir(c_other) / "other.txt"
    other_path.write_text("Other chat text.", encoding="utf-8")
    RAG.KnowledgeBase(
        chats.index_path(c_other), embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False
    ).add_file(other_path)

    for i in range(8):
        all_chats[c_long]["messages"].append({"role": "user", "kind": "text", "content": f"User q {i}"})
        all_chats[c_long]["messages"].append(
            {
                "role": "assistant",
                "kind": "text",
                "content": f"Assistant a {i}",
                "sources": [],
                "topic": f"User q {i}",
            }
        )
    all_chats[c_long]["updated"] = "2026-12-01T12:00:00"
    all_chats[c_other]["updated"] = "2026-12-01T11:00:00"
    all_chats[c_other]["messages"].append({"role": "user", "kind": "text", "content": "Other q"})
    chats.save_all(all_chats)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not at.exception
    assert at.session_state["active"] == c_long

    # 16 messages total, default visible is 12 -> 4 earlier messages hidden
    show_btn = at.button(key=f"show_older_{c_long}")
    assert "4 earlier messages" in show_btn.label
    # Original index preserved on last message (index 15)
    assert at.button(key=f"act_ask_{c_long}_15")

    # Expanding reveals earlier messages
    show_btn.click().run()
    assert not at.exception
    assert any("User q 0" in m.value for m in at.markdown)

    # Load c_other into KB cache, then delete c_other and verify c_long stays cached
    init_calls = {"n": 0}
    orig_init = RAG.KnowledgeBase.__init__

    def spy_init(self, *args, **kwargs):
        init_calls["n"] += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(RAG.KnowledgeBase, "__init__", spy_init)
    at.button(key=f"chatbtn_{c_other}").click().run()
    assert not at.exception
    assert init_calls["n"] == 1  # c_other loaded once

    at.button(key=f"del_{c_other}").click().run()
    assert not at.exception
    assert at.session_state["active"] == c_long

    init_calls["n"] = 0
    at.button(key="new_chat").click().run()
    assert not at.exception
    assert init_calls["n"] == 0  # empty New chat does not init KnowledgeBase

    at.button(key=f"chatbtn_{c_long}").click().run()
    assert not at.exception
    assert init_calls["n"] == 0  # c_long remained cached after deleting c_other


def test_ui_duplicate_upload_preserves_original_file(isolated_app, monkeypatch):
    cid, doc_path = _seed_chat_with_file(isolated_app, filename="demo.txt", text="ORIGINAL CONTENT FOR DEMO")
    assert doc_path.exists()
    original_bytes = doc_path.read_bytes()

    dup_upload = SimpleNamespace(
        name="demo.txt",
        getvalue=lambda: b"OVERWRITE ATTEMPT",
    )
    submissions = iter([SimpleNamespace(text="", files=[dup_upload])])
    orig_chat_input = st.chat_input

    def fake_chat_input(*args, **kwargs):
        orig_chat_input(*args, **kwargs)
        return next(submissions, None)

    monkeypatch.setattr(st, "chat_input", fake_chat_input)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not at.exception

    saved = chats.load_all()[cid]["messages"]
    assert any("already attached" in m["content"].lower() for m in saved)
    assert doc_path.exists(), "Original stored file was deleted on duplicate upload!"
    assert doc_path.read_bytes() == original_bytes, "Original stored file was overwritten!"
