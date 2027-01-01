"""Unit tests for chats.py persistence and cleanup."""

import pytest

import chats


def test_chats_persistence_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(chats, "DATA", tmp_path)
    monkeypatch.setattr(chats, "CHATS_FILE", tmp_path / "chats.json")

    # Missing file -> {}
    assert chats.load_all() == {}

    # Corrupt JSON -> raises CorruptChatsError and preserves file untouched
    tmp_path.mkdir(parents=True, exist_ok=True)
    chats_file = tmp_path / "chats.json"
    chats_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(chats.CorruptChatsError, match="corrupted"):
        chats.load_all()
    assert chats_file.read_text(encoding="utf-8") == "{bad json"

    # Invalid UTF-8 bytes -> raises CorruptChatsError and preserves file untouched
    bad_bytes = b"\xff\xfe\x00bad"
    chats_file.write_bytes(bad_bytes)
    with pytest.raises(chats.CorruptChatsError, match="UTF-8"):
        chats.load_all()
    assert chats_file.read_bytes() == bad_bytes

    # Non-dict JSON -> raises CorruptChatsError and preserves file untouched
    chats_file.write_text('["not", "a", "dict"]', encoding="utf-8")
    with pytest.raises(chats.CorruptChatsError, match="JSON object"):
        chats.load_all()
    chats_file.unlink()

    all_chats = {}
    c1 = chats.create(all_chats, title="First")
    c2 = chats.create(all_chats, title="Second")
    all_chats[c1]["updated"] = "2026-01-01T00:00:00"
    all_chats[c2]["updated"] = "2026-02-01T00:00:00"
    chats.save_all(all_chats)

    loaded = chats.load_all()
    assert set(loaded) == {c1, c2}
    assert [c["id"] for c in chats.recent_first(loaded)] == [c2, c1]

    fdir = chats.files_dir(c1)
    assert fdir.exists()
    (fdir / "note.txt").write_text("hi", encoding="utf-8")
    assert chats.index_path(c1) == tmp_path / "chats" / c1 / "index"

    chats.delete(loaded, c1)
    assert c1 not in chats.load_all()
    assert not (tmp_path / "chats" / c1).exists()


def test_chats_rejects_invalid_chat_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(chats, "DATA", tmp_path)
    monkeypatch.setattr(chats, "CHATS_FILE", tmp_path / "chats.json")

    for bad_id in ("", "../escape", "a/b", "a\\b", "bad id", "x" * 65):
        with pytest.raises(ValueError, match="Invalid chat ID"):
            chats.index_path(bad_id)
        with pytest.raises(ValueError, match="Invalid chat ID"):
            chats.files_dir(bad_id)
        with pytest.raises(ValueError, match="Invalid chat ID"):
            chats.delete({}, bad_id)
