"""Unit tests for evaluation scripts and scripts/diagnose.py helpers."""

import pytest

import eval_retrieval
from eval import run_eval
from scripts import diagnose


def test_load_verified_questions_mixed_and_invalid(tmp_path):
    mixed = tmp_path / "mixed.csv"
    mixed.write_text(
        "question,expected_page,status\n"
        "Verified single?,3,AI-labelled from PDF text; user spot-checked\n"
        "Verified multi?,4|7,verified\n"
        "Blank page?,,Drafted by AI – needs human verification\n"
        "Still needs check?,5,AI-labelled from PDF text; needs human spot-check\n",
        encoding="utf-8",
    )
    verified, unverified, total = run_eval.load_verified_questions(mixed)
    assert total == 4
    assert len(verified) == 2
    assert unverified == 2
    assert verified[0][1] == {3}
    assert verified[1][1] == {4, 7}

    # Malformed page number -> row-specific ValueError
    bad_fmt = tmp_path / "bad_fmt.csv"
    bad_fmt.write_text(
        "question,expected_page,status\nBad page?,abc,verified\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Row 2.*malformed page number 'abc'"):
        run_eval.load_verified_questions(bad_fmt)

    # Non-positive page number -> row-specific ValueError
    zero_page = tmp_path / "zero.csv"
    zero_page.write_text(
        "question,expected_page,status\nZero page?,0,verified\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Row 2.*>= 1"):
        run_eval.load_verified_questions(zero_page)

    neg_page = tmp_path / "neg.csv"
    neg_page.write_text(
        "question,expected_page,status\nNegative page?,2|-1,verified\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Row 2.*>= 1"):
        run_eval.load_verified_questions(neg_page)

    empty_token = tmp_path / "empty_tok.csv"
    empty_token.write_text(
        "question,expected_page,status\nEmpty token?,2||3,verified\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Row 2.*empty page token"):
        run_eval.load_verified_questions(empty_token)


def test_eval_retrieval_chunk_validation_and_empty_rerank():
    assert eval_retrieval.parse_chunk_sizes("600, 1000, 1500") == [600, 1000, 1500]
    assert eval_retrieval.parse_chunk_sizes("") == []
    assert eval_retrieval.parse_chunk_sizes("   ") == []
    for malformed in ("600,,1000", "600,", ",600", ","):
        with pytest.raises(ValueError, match="Empty chunk size entry"):
            eval_retrieval.parse_chunk_sizes(malformed)
    with pytest.raises(ValueError, match="Invalid chunk size"):
        eval_retrieval.parse_chunk_sizes("600,abc")
    with pytest.raises(ValueError, match="> 0"):
        eval_retrieval.parse_chunk_sizes("0")

    class EmptySearcher:
        def search(self, query, mode, k):
            return []

        def rerank_scores(self, query, docs):
            return []

    class NoScoreSearcher:
        def search(self, query, mode, k):
            return ["doc"]

        def rerank_scores(self, query, docs):
            return []

    assert eval_retrieval.top_rerank_score(EmptySearcher(), "q") is None
    assert eval_retrieval.top_rerank_score(NoScoreSearcher(), "q") is None


def test_diagnose_helpers(tmp_path, monkeypatch):
    # Whole-word check avoids substring false positives
    assert diagnose.contains_term("neural art model", "art") is True
    assert diagnose.contains_term("startup start part", "art") is False

    # Friendly error on invalid chat ID
    import chats

    monkeypatch.setattr(chats, "DATA", tmp_path)
    monkeypatch.setattr(chats, "CHATS_FILE", tmp_path / "chats.json")
    allc = {}
    cid = chats.create(allc, title="Only chat")
    with pytest.raises(SystemExit, match=f"not found.*{cid}"):
        diagnose.pick_chat("missing_id")
