"""Saves chats to disk so they survive restarts.

data/
  chats.json                  titles + messages of every chat
  chats/<chat_id>/index/      that chat's vector index
  chats/<chat_id>/files/      copies of the files attached to that chat
"""

import json
import logging
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

DATA = Path(os.environ.get("NOTES_DATA_DIR", "data"))
CHATS_FILE = DATA / "chats.json"

_VALID_CHAT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CorruptChatsError(RuntimeError):
    """Raised when chats.json exists but cannot be parsed as valid JSON."""


def _validate_chat_id(cid):
    if not isinstance(cid, str) or not _VALID_CHAT_ID.fullmatch(cid):
        raise ValueError(f"Invalid chat ID: {cid!r}")
    return cid


def _now():
    return datetime.now().isoformat(timespec="seconds")


def load_all():
    if CHATS_FILE.exists():
        try:
            data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.error("Corrupted chats file %s (%s); leaving file untouched.", CHATS_FILE, e)
            raise CorruptChatsError(
                f"Chat history file {CHATS_FILE} is corrupted or unreadable UTF-8 and was left untouched. "
                "Back it up or repair it before restarting."
            ) from e
        if not isinstance(data, dict):
            logger.error("Invalid chats file %s (expected JSON object); leaving file untouched.", CHATS_FILE)
            raise CorruptChatsError(
                f"Chat history file {CHATS_FILE} does not contain a JSON object and was left untouched."
            )
        return data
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
    _validate_chat_id(cid)
    chats.pop(cid, None)
    shutil.rmtree(DATA / "chats" / cid, ignore_errors=True)
    save_all(chats)


def index_path(cid):
    _validate_chat_id(cid)
    return DATA / "chats" / cid / "index"


def files_dir(cid):
    _validate_chat_id(cid)
    p = DATA / "chats" / cid / "files"
    p.mkdir(parents=True, exist_ok=True)
    return p


def recent_first(chats):
    return sorted(chats.values(), key=lambda c: c["updated"], reverse=True)
