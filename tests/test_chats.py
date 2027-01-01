"""Unit tests for chats.py persistence and cleanup."""

import chats


def test_chats_persistence_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(chats, "DATA", tmp_path)
    monkeypatch.setattr(chats, "CHATS_FILE", tmp_path / "chats.json")

    # Missing file -> {}
    assert chats.load_all() == {}

    # Corrupt JSON -> {}
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "chats.json").write_text("{bad json", encoding="utf-8")
    assert chats.load_all() == {}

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
