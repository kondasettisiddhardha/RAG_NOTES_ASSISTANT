"""Stage 1 tests: streaming LLM, <think> filtering, shrinking, and Not-found retry."""

import pytest

import RAG
from tests.conftest import FakeEmbeddings, FakeLLM


def _make_kb(tmp_path, texts):
    txt = tmp_path / "notes.txt"
    txt.write_text("\n\n".join(texts), encoding="utf-8")
    kb = RAG.KnowledgeBase(
        tmp_path / "idx", embeddings=FakeEmbeddings(), embed_id="fake:bow", rate_limited=False
    )
    kb.add_file(txt)
    return kb


def test_stream_llm_normal_and_gemini_blocks(monkeypatch):
    def stream_fn(prompt, **kwargs):
        yield "Hello "
        yield [{"type": "thinking", "text": "secret"}, {"type": "text", "text": "world"}]
        yield ["!"]

    llm = FakeLLM(stream_fn=stream_fn)
    monkeypatch.setattr(RAG, "get_llm", lambda name: llm)
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    pieces = list(RAG.stream_llm("hi"))
    assert "".join(pieces) == "Hello world!"


def test_stream_llm_strips_think_tags_across_chunk_boundaries(monkeypatch):
    chunks = [
        "Start ",
        "<thi",
        "nk>internal ",
        "reasoning</thi",
        "nk>middle ",
        "<th",
        "is stays>",
        " <think>trailing unclosed",
    ]
    llm = FakeLLM(stream_fn=lambda p, **kw: chunks)
    monkeypatch.setattr(RAG, "get_llm", lambda name: llm)
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    out = "".join(RAG.stream_llm("hi"))
    assert out == "Start middle <this stays> "
    assert "internal" not in out
    assert "reasoning" not in out
    assert "trailing unclosed" not in out


def test_stream_llm_fallback_before_first_piece_and_dead_model(monkeypatch):
    calls = []

    def get_llm(name):
        calls.append(name)
        if name == "dead":

            def fail_dead(p, **kw):
                raise RuntimeError("model_not_found: bad model")
                yield  # pragma: no cover

            return FakeLLM(stream_fn=fail_dead)
        if name == "empty":
            return FakeLLM(stream_fn=lambda p, **kw: ["<think>only thought</think>", "   "])
        if name == "ratelimited":

            def fail_429(p, **kw):
                raise RuntimeError("429 Rate limit reached: Limit 6000, Requested 7000")
                yield  # pragma: no cover

            return FakeLLM(stream_fn=fail_429)
        return FakeLLM(stream_fn=lambda p, **kw: ["final ", "answer"])

    monkeypatch.setattr(RAG, "get_llm", get_llm)
    monkeypatch.setattr(RAG, "LLM_MODELS", ["dead", "empty", "ratelimited", "good"])

    assert "".join(RAG.stream_llm("q")) == "final answer"
    assert "dead" in RAG._dead_models
    # Second call skips 'dead'
    calls.clear()
    assert "".join(RAG.stream_llm("q")) == "final answer"
    assert "dead" not in calls


def test_stream_llm_all_fail_raises_with_details(monkeypatch):
    def fail_413(p, **kw):
        raise RuntimeError("413 Request too large: Limit 6000, Requested 9500")
        yield  # pragma: no cover

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(stream_fn=fail_413))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    with pytest.raises(RuntimeError) as exc:
        list(RAG.stream_llm("q"))
    msg = str(exc.value)
    assert msg.startswith("All models failed:")
    assert "[limit 6000 tokens, requested 9500]" in msg


def test_stream_llm_cutoff_after_yielding_text(monkeypatch):
    def partial(p, **kw):
        yield "First part "
        raise RuntimeError("connection reset by peer")

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(stream_fn=partial))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1", "m2"])

    out = "".join(RAG.stream_llm("q"))
    assert out.startswith("First part ")
    assert "[The answer was cut off: connection reset by peer]" in out
    # Must NOT fall back to m2 after yielding text
    assert "m2" not in out


def test_answer_stream_settles_413_shrinking_before_return(tmp_path, monkeypatch):
    # Create multiple paragraphs (>3000 chars each) so there are plenty of chunks to shrink
    paras = [f"Topic alpha paragraph {i} " + ("x " * 400) for i in range(10)]
    kb = _make_kb(tmp_path, paras)

    seen_lens = []

    def stream_fn(prompt, **kwargs):
        seen_lens.append((len(prompt), kwargs.get("max_tokens")))
        if len(prompt) > 4500:
            raise RuntimeError("413 Request too large: Limit 6000, Requested 8000")
        yield "Shrunk answer [notes.txt part 1]"

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(stream_fn=stream_fn))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    gen, docs = RAG.answer_stream(kb, "Topic alpha", mode="sim")
    # Failure and shrinking already settled before returning (first piece already pulled)
    assert len(seen_lens) >= 2
    assert seen_lens[-1][1] == 1500
    assert docs  # final docs match the successful shrunk retrieval
    assert "".join(gen) == "Shrunk answer [notes.txt part 1]"


def test_summarize_stream_shares_prompt_and_streams(tmp_path, monkeypatch):
    kb = _make_kb(tmp_path, ["Brevora summarizes meetings locally using BART."])
    captured = {}

    def stream_fn(prompt, **kwargs):
        captured["prompt"] = prompt
        yield "Summary: "
        yield "local BART [notes.txt part 1]"

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(stream_fn=stream_fn))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    gen, docs = RAG.summarize_stream(kb, "Brevora", mode="sim")
    assert "Write a concise, well-structured summary of: Brevora" in captured["prompt"]
    assert "".join(gen) == "Summary: local BART [notes.txt part 1]"
    assert len(docs) >= 1


def test_answer_retry_stream_on_not_found(tmp_path, monkeypatch):
    # Make >6 chunks so k=TOP_K*2 returns strictly more chunks than k=TOP_K
    paras = [f"Section {i}: special detail number {i}." + (" filler" * 160) for i in range(12)]
    kb = _make_kb(tmp_path, paras)

    prompts = []

    def stream_fn(prompt, **kwargs):
        prompts.append(prompt)
        if "second attempt with a wider context" in prompt:
            yield "Found on wider retry [notes.txt part 1]"
        else:
            yield "Not found in your documents."

    monkeypatch.setattr(RAG, "get_llm", lambda name: FakeLLM(stream_fn=stream_fn))
    monkeypatch.setattr(RAG, "LLM_MODELS", ["m1"])

    gen1, docs1 = RAG.answer_stream(kb, "special detail", mode="sim")
    out1 = "".join(gen1)
    assert RAG.is_not_found(out1)

    gen2, docs2 = RAG.answer_retry_stream(kb, "special detail", docs1, mode="sim")
    assert gen2 is not None
    assert len(docs2) > len(docs1)
    assert "".join(gen2) == "Found on wider retry [notes.txt part 1]"
