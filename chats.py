"""Saves chats to disk so they survive restarts.

data/
  chats.json                  titles + messages of every chat
  chats/<chat_id>/index/      that chat's vector index
  chats/<chat_id>/files/      copies of the files attached to that chat
"""

import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

DATA = Path(os.environ.get("NOTES_DATA_DIR", "data"))
CHATS_FILE = DATA / "chats.json"


def _now():
    return datetime.now().isoformat(timespec="seconds")


def load_all():
    if CHATS_FILE.exists():
        try:
            return json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_all(chats):
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = CHATS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(chats, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CHATS_FILE)


def create(chats, title="New chat"):
    cid = uuid.uuid4().hex[:10]
    chats[cid] = {
        "id": cid,
        "title": title,
        "created": _now(),
        "updated": _now(),
        "messages": [],
    }
    save_all(chats)
    return cid


def touch(chat):
    chat["updated"] = _now()


def delete(chats, cid):
    chats.pop(cid, None)
    shutil.rmtree(DATA / "chats" / cid, ignore_errors=True)
    save_all(chats)


def index_path(cid):
    return DATA / "chats" / cid / "index"


def files_dir(cid):
    p = DATA / "chats" / cid / "files"
    p.mkdir(parents=True, exist_ok=True)
    return p


def recent_first(chats):
    return sorted(chats.values(), key=lambda c: c["updated"], reverse=True)
