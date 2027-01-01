import html
import logging
from pathlib import Path

import streamlit as st

import chats
import RAG

logger = logging.getLogger(__name__)
RAG.install_secret_filter(logger)

st.set_page_config(
    page_title="Notes Assistant",
    page_icon=":material/menu_book:",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Theme palettes (Dark / Light toggle in sidebar)
# ----------------------------------------------------------------------------
THEMES = {
    "Dark": {
        "bg": "#09090B",
        "surface": "#18181B",
        "sidebar": "#111114",
        "text": "#FAFAFA",
        "muted": "#A1A1AA",
        "border": "#27272A",
        "accent": "#3B82F6",
        "accent_text": "#FFFFFF",
        "input_bg": "#18181B",
        "code_bg": "#27272A",
        "hover": "#27272A",
    },
    "Light": {
        "bg": "#FFFFFF",
        "surface": "#F8FAFC",
        "sidebar": "#F1F5F9",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#E2E8F0",
        "accent": "#2563EB",
        "accent_text": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "code_bg": "#F1F5F9",
        "hover": "#E2E8F0",
    },
}


def theme_css(mode_name):
    t = THEMES.get(mode_name, THEMES["Dark"])
    return f"""
<style>
:root {{
  --na-bg: {t["bg"]};
  --na-surface: {t["surface"]};
  --na-sidebar: {t["sidebar"]};
  --na-text: {t["text"]};
  --na-muted: {t["muted"]};
  --na-border: {t["border"]};
  --na-accent: {t["accent"]};
  --na-accent-text: {t["accent_text"]};
  --na-input: {t["input_bg"]};
  --na-code: {t["code_bg"]};
  --na-hover: {t["hover"]};
}}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], header[data-testid="stHeader"] {{
  background-color: var(--na-bg) !important;
  color: var(--na-text) !important;
}}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
  background-color: var(--na-sidebar) !important;
  color: var(--na-text) !important;
  border-right: 1px solid var(--na-border) !important;
}}
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{
  background-color: var(--na-bg) !important;
}}
[data-testid="stAppDeployButton"], .stAppDeployButton {{ display: none !important; }}
.stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
  color: var(--na-text);
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
  color: var(--na-muted) !important;
}}
[data-testid="stChatMessage"] {{
  background-color: var(--na-surface);
  border: 1px solid var(--na-border);
  border-radius: 14px;
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.9rem;
}}
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {{
  background-color: var(--na-input) !important;
  color: var(--na-text) !important;
}}
[data-testid="stChatInput"] {{
  border: 1px solid var(--na-border) !important;
  border-radius: 14px !important;
}}
[data-testid="stChatInput"] textarea {{
  color: var(--na-text) !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
  color: var(--na-muted) !important;
}}
[data-testid="stChatInput"] button,
header[data-testid="stHeader"] button,
[data-testid="stSidebarHeader"] button {{
  color: var(--na-text) !important;
}}
.stButton > button,
.st-key-side_bottom button,
[data-testid="stPopover"] button {{
  border-radius: 10px;
  border: 1px solid var(--na-border);
  background-color: var(--na-surface);
  color: var(--na-text);
}}
.stButton > button:hover,
.st-key-side_bottom button:hover,
[data-testid="stPopover"] button:hover {{
  background-color: var(--na-hover);
  border-color: var(--na-accent);
}}
[data-testid="stButtonGroup"] button {{
  background-color: var(--na-surface) !important;
  border-color: var(--na-border) !important;
  color: var(--na-text) !important;
}}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {{
  background-color: var(--na-accent) !important;
  border-color: var(--na-accent) !important;
  color: var(--na-accent-text) !important;
}}
[data-testid="stButtonGroup"] button[aria-checked="true"] *,
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * {{
  color: var(--na-accent-text) !important;
}}
.stButton > button[kind="primary"] {{
  background-color: var(--na-accent);
  border-color: var(--na-accent);
  color: var(--na-accent-text);
}}
.stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span {{
  color: var(--na-accent-text) !important;
}}
.stButton > button[kind="tertiary"] {{
  border-color: transparent;
  background-color: transparent;
}}
[data-testid="stExpander"], [data-testid="stStatusWidget"], [data-testid="stStatus"] {{
  background-color: var(--na-surface);
  border: 1px solid var(--na-border);
  border-radius: 12px;
}}
[data-testid="stMarkdownContainer"] table {{
  border-collapse: collapse;
  width: 100%;
  margin: 0.5rem 0;
}}
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td {{
  border: 1px solid var(--na-border);
  padding: 0.55rem 0.75rem;
  text-align: left;
  color: var(--na-text);
}}
[data-testid="stMarkdownContainer"] th {{
  background-color: var(--na-code);
  font-weight: 600;
}}
[data-testid="stMarkdownContainer"] code {{
  background-color: var(--na-code);
  color: var(--na-text);
}}
[data-baseweb="select"] div,
[data-baseweb="popover"] > div,
[data-testid="stPopoverBody"],
[data-testid="stPopoverBody"] > div {{
  background-color: var(--na-surface) !important;
  color: var(--na-text) !important;
  border-color: var(--na-border) !important;
}}
[data-testid="stCheckbox"] label > div:first-child {{
  border: 1px solid var(--na-border) !important;
}}
[data-testid="stPopoverBody"] p,
[data-testid="stPopoverBody"] label,
[data-testid="stPopoverBody"] span {{
  color: var(--na-text);
}}
</style>
"""


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
if "chats" not in st.session_state:
    try:
        st.session_state.chats = chats.load_all()
    except chats.CorruptChatsError as e:
        st.error(str(e))
        st.stop()
if not st.session_state.chats:
    st.session_state.active = chats.create(st.session_state.chats)
if st.session_state.get("active") not in st.session_state.chats:
    st.session_state.active = chats.recent_first(st.session_state.chats)[0]["id"]

ALL = st.session_state.chats


# Shared per-process cache: single-user limitation (all sessions in one process share this dict
# and the same on-disk chats.json; there is no auth or per-user isolation).
@st.cache_resource(show_spinner=False)
def _kb_cache():
    return {}


def get_kb(chat_id):
    cache = _kb_cache()
    if chat_id not in cache:
        cache[chat_id] = RAG.KnowledgeBase(chats.index_path(chat_id))
    return cache[chat_id]


def evict_kb(chat_id):
    _kb_cache().pop(chat_id, None)


def short(text, n=30):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def has_index(cid):
    return (chats.index_path(cid) / "index.faiss").exists()


def is_empty(c):
    """A chat with no messages and no indexed files."""
    return not c["messages"] and not has_index(c["id"])


def cleanup_empty_chats(keep_id=None):
    keep = keep_id if keep_id is not None else st.session_state.get("active")
    for _c in list(ALL.values()):  # drop leftover empty chats so the list stays clean
        if _c["id"] != keep and is_empty(_c):
            evict_kb(_c["id"])
            chats.delete(ALL, _c["id"])


def on_new_chat():
    cur = ALL.get(st.session_state.active)
    if cur is None or not is_empty(cur):  # reuse if already on an empty chat
        st.session_state.active = chats.create(ALL)


def on_select_chat(chat_id):
    st.session_state.active = chat_id
    cleanup_empty_chats(keep_id=chat_id)


def on_delete_chat(chat_id):
    chats.delete(ALL, chat_id)
    evict_kb(chat_id)
    if st.session_state.get("active") == chat_id:
        remaining = chats.recent_first(ALL)
        st.session_state.active = remaining[0]["id"] if remaining else chats.create(ALL)


def on_remove_file(chat_id, filename):
    target_kb = get_kb(chat_id)
    target_kb.remove_file(filename)
    (chats.files_dir(chat_id) / filename).unlink(missing_ok=True)
    target_chat = ALL[chat_id]
    target_chat["messages"].append(
        {"role": "assistant", "kind": "note", "content": f"Removed **{filename}** from this chat."}
    )
    chats.touch(target_chat)
    chats.save_all(ALL)


def on_expand_history(chat_id):
    st.session_state.setdefault("expanded_history", set()).add(chat_id)


DEFAULT_VISIBLE_MESSAGES = 12

if not st.session_state.get("_cleaned_empty"):
    cleanup_empty_chats()
    st.session_state._cleaned_empty = True

cid = st.session_state.active
chat = ALL[cid]
kb = get_kb(cid) if has_index(cid) else None
files = kb.files() if kb is not None else []

# ----------------------------------------------------------------------------
# Sidebar: brand, Dark/Light mode toggle, New chat, Recent chats, Documents, Settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/menu_book: Notes Assistant")
    theme_mode = (
        st.segmented_control(
            "Appearance",
            options=["Dark", "Light"],
            default="Dark",
            key="theme_mode",
            format_func=lambda opt: (
                f":material/dark_mode: {opt}" if opt == "Dark" else f":material/light_mode: {opt}"
            ),
            label_visibility="collapsed",
            width="stretch",
        )
        or "Dark"
    )

    st.button(
        "New chat",
        icon=":material/add:",
        type="primary",
        width="stretch",
        key="new_chat",
        on_click=on_new_chat,
    )

    st.caption("Recent chats")
    with st.container(key="chatlist", height=240, border=False):
        listed = [c for c in chats.recent_first(ALL) if not is_empty(c)]
        if not listed:
            st.caption("Your chats will appear here.")
        for c in listed:
            is_cur = c["id"] == cid
            col_a, col_b = st.columns([6, 1], vertical_alignment="center")
            btn_key = f"{'active' if is_cur else 'chatbtn'}_{c['id']}"
            icon = ":material/chat:" if is_cur else ":material/chat_bubble_outline:"
            col_a.button(
                short(c["title"], 24),
                key=btn_key,
                icon=icon,
                type="secondary" if is_cur else "tertiary",
                width="stretch",
                on_click=on_select_chat,
                args=(c["id"],),
            )
            col_b.button(
                "×",
                key=f"del_{c['id']}",
                type="tertiary",
                help="Delete this conversation",
                on_click=on_delete_chat,
                args=(c["id"],),
            )

    with st.expander(f"Documents ({len(files)})", icon=":material/folder:", expanded=False):
        if not files:
            st.caption("No files attached yet. Use + in the message box.")
        for f in files:
            col_a, col_b = st.columns([5, 1], vertical_alignment="center")
            col_a.markdown(f":material/description: {short(f, 22)}")
            col_a.caption(f"{kb.chunk_count(f)} chunks")
            col_b.button(
                "×",
                key=f"rm_{cid}_{f}",
                type="tertiary",
                help=f"Remove {f}",
                on_click=on_remove_file,
                args=(cid, f),
            )

    with st.container(key="side_bottom"):
        with st.popover("Settings", icon=":material/settings:", width="stretch"):
            mode = st.selectbox(
                "Retrieval mode",
                RAG.MODES,
                index=RAG.MODES.index(RAG.DEFAULT_MODE) if RAG.DEFAULT_MODE in RAG.MODES else 3,
                help="rerank = best quality (needs sentence-transformers). hybrid = vector + keyword.",
            )
            if mode == "rerank" and not RAG.rerank_available():
                st.caption("sentence-transformers not installed: using hybrid instead.")
            SHOW_ALL = st.toggle(
                "Show passages for Not found",
                value=False,
                help="Turn on to see what the search returned when an answer says Not found.",
            )
            st.caption(f"LLM ({RAG.LLM_PROVIDER}): " + ", ".join(RAG.LLM_MODELS))
            st.caption(f"Embeddings: {RAG.EMBED_ID}")

        with st.popover("About", icon=":material/info:", width="stretch"):
            st.markdown(
                "**Notes Assistant**  \nAsk questions about your own documents. Hybrid search and a "
                "reranker find the right passages, and every answer cites the page it came from."
            )

st.html(theme_css(theme_mode))

if (
    kb is not None and kb.stale
):  # index was built with a different embedding model (e.g. after Gemini -> Groq)
    with st.status("Re-indexing this chat's files for the new embedding model…", expanded=True) as s:
        bar = st.progress(0)
        results = kb.rebuild(
            chats.files_dir(cid),
            progress=lambda a, b: bar.progress(a / b),
            on_wait=lambda sec: s.update(label=f"Re-indexing… pausing {sec}s for the rate limit"),
        )
        bad = [f"{n}: {r}" for n, r in results if isinstance(r, str)]
        s.update(label="Re-indexed" + (f" (problems: {'; '.join(bad)})" if bad else ""), state="complete")


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
ACTIONS = [
    ("Ask", ":material/chat_bubble_outline:"),
    ("Summarize", ":material/article:"),
    ("Quiz", ":material/help_outline:"),
]


def request_action(kind, idx):
    """Click handler for the buttons under an answer (idx = that answer, None = whole document)."""
    if kind == "Ask":
        st.session_state.followup = idx
    else:
        st.session_state.pending = {"kind": kind, "idx": idx}


def topic_of(messages, idx):
    """The subject an answer was about: its saved topic, else the question that preceded it."""
    if idx is None:
        return ""
    if messages[idx].get("topic"):
        return messages[idx]["topic"]
    for j in range(idx - 1, -1, -1):
        if messages[j]["role"] == "user":
            return messages[j]["content"]
    return ""


def render_sources(m):
    not_found = "not found in your documents" in m["content"].lower()
    if not m.get("sources") or (not_found and not SHOW_ALL):
        return
    with st.expander(f"Sources ({len(m['sources'])})", icon=":material/menu_book:"):
        for s in m["sources"]:
            st.markdown(f"**{s['file']} · {s['loc']}**")
            st.text(s["text"])


def render_actions(m, idx, hide_followup_hint=False):
    """Ask / Summarize / Quiz directly below the Sources of every AI answer."""
    if m["role"] != "assistant" or m.get("kind") not in ("text", "quiz"):
        return
    if m["content"].startswith("All models failed"):
        return
    with st.container(horizontal=True):
        for label, icon in ACTIONS:
            st.button(
                label,
                icon=icon,
                key=f"act_{label.lower()}_{cid}_{idx}",
                on_click=request_action,
                args=(label, idx),
                width="content",
            )
    if st.session_state.get("followup") == idx and not hide_followup_hint:
        st.caption("↳ Follow-up on this answer: type your question in the message box below.")


def render_quiz(m, idx):
    st.markdown(m["content"])
    done = 0
    for i, q in enumerate(m["quiz"]):
        st.markdown(f"**{i + 1}. {q['question']}**")
        pick = st.radio(
            "answer",
            q["options"],
            index=None,
            key=f"quiz_{cid}_{idx}_{i}",
            label_visibility="collapsed",
        )
        if pick is not None:
            done += 1
            if q["options"].index(pick) == q["answer_index"]:
                st.success(f"Correct. {q['explanation']}")
            else:
                st.error(f"Not quite. Answer: {q['options'][q['answer_index']]}. {q['explanation']}")
    if done == len(m["quiz"]):
        right = sum(
            1
            for i, q in enumerate(m["quiz"])
            if st.session_state.get(f"quiz_{cid}_{idx}_{i}") == q["options"][q["answer_index"]]
        )
        st.markdown(f"### Score: {right} / {len(m['quiz'])}")


def render_answer_text(m, idx):
    if m.get("kind") == "quiz":
        render_quiz(m, idx)
    else:
        st.markdown(m["content"])


def render_body(m, idx, hide_followup_hint=False):
    render_answer_text(m, idx)
    render_sources(m)
    render_actions(m, idx, hide_followup_hint=hide_followup_hint)


def render_message(m, idx, hide_followup_hint=False):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(html.escape(m["content"]).replace("\n", "  \n"))
        return
    with st.chat_message("assistant"):
        render_body(m, idx, hide_followup_hint=hide_followup_hint)


def unpack(value):
    """chat_input returns text and attached files; handle both shapes."""
    if isinstance(value, str):
        return value.strip(), []
    get = value.get if hasattr(value, "get") else (lambda k, d=None: getattr(value, k, d))
    return (get("text") or "").strip(), list(get("files") or [])


def _make_reply(content, docs, topic, quiz=None):
    if quiz:
        reply = {
            "role": "assistant",
            "kind": "quiz",
            "quiz": quiz,
            "content": f"**Quiz: {topic or 'your documents'}**",
        }
    else:
        reply = {"role": "assistant", "kind": "text", "content": content}
    failed = reply["content"].startswith("All models failed")
    reply["sources"] = [] if failed else RAG.to_sources(RAG.cited_sources(reply["content"], docs))
    reply["topic"] = topic
    return reply


def generate(kind, topic, history=None):
    """The one place that calls the backend for Ask, Summarize and Quiz."""
    if kind == "Quiz":
        quiz, raw, docs = RAG.make_quiz(kb, topic, mode)
        out = raw if raw.startswith("All models failed") else "Not found in your documents."
        return _make_reply(out, docs, topic, quiz=quiz)

    with st.status("Searching your documents…", expanded=False) as status:
        try:
            if kind == "Summarize":
                gen, docs = RAG.summarize_stream(kb, topic, mode)
            else:
                gen, docs = RAG.answer_stream(kb, topic, mode, history)
            status.update(label="Generating answer…", state="complete")
        except RuntimeError as e:
            msg = str(e)
            status.update(label="Could not answer", state="error")
            safe = msg if msg.startswith("All models failed") else "Could not generate an answer."
            reply = _make_reply(safe, [], topic)
            st.markdown(reply["content"])
            return reply
        except Exception:  # noqa: BLE001
            status.update(label="Could not answer", state="error")
            reply = _make_reply("Could not generate an answer.", [], topic)
            st.markdown(reply["content"])
            return reply

    slot = st.empty()
    with slot:
        out = st.write_stream(gen)
    if not isinstance(out, str):
        out = "".join(map(str, out))

    if kind != "Summarize" and RAG.is_not_found(out):
        gen2, docs2 = RAG.answer_retry_stream(kb, topic, docs, mode, history)
        if gen2 is not None:
            slot.empty()
            with slot:
                out = st.write_stream(gen2)
            if not isinstance(out, str):
                out = "".join(map(str, out))
            docs = docs2

    return _make_reply(out, docs, topic)


# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
value = st.chat_input(
    "Ask a question or attach files (+)",
    accept_file="multiple",
    file_type=RAG.SUPPORTED_TYPES,
    key="chat_box",
)
messages = chat["messages"]

if not messages and not value:
    has_files = bool(files)
    with st.container(border=True):
        st.title("Ask your documents", anchor=False)
        st.write(
            "Attach PDF, Word, PowerPoint, or text files using **+** in the message box below. "
            "Every answer includes page-level citations."
        )
        if has_files:
            st.caption("Your documents are indexed and ready.")
            with st.container(horizontal=True):
                st.button(
                    "Summarize document",
                    icon=":material/article:",
                    key="act_summarize_hero",
                    on_click=request_action,
                    args=("Summarize", None),
                    width="content",
                )
                st.button(
                    "Quiz me",
                    icon=":material/help_outline:",
                    key="act_quiz_hero",
                    on_click=request_action,
                    args=("Quiz", None),
                    width="content",
                )
        else:
            st.caption("Start by attaching a document below.")

expanded_history = st.session_state.get("expanded_history", set())
if len(messages) > DEFAULT_VISIBLE_MESSAGES and cid not in expanded_history:
    start_idx = len(messages) - DEFAULT_VISIBLE_MESSAGES
    st.button(
        f"Show {start_idx} earlier message{'s' if start_idx != 1 else ''}",
        key=f"show_older_{cid}",
        on_click=on_expand_history,
        args=(cid,),
    )
else:
    start_idx = 0

for i in range(start_idx, len(messages)):
    render_message(messages[i], i, hide_followup_hint=bool(value))

pending = st.session_state.pop("pending", None)
if pending:  # Summarize or Quiz clicked under an answer (or on the empty chat)
    kind = pending["kind"]
    topic = topic_of(messages, pending["idx"])
    user_msg = {
        "role": "user",
        "kind": "text",
        "content": f"{kind}: {topic}" if topic else f"{kind} the documents",
    }
    render_message(user_msg, len(messages))
    messages.append(user_msg)
    if not files:
        reply = {
            "role": "assistant",
            "kind": "note",
            "content": "Attach a document first using **+** in the message box.",
        }
        render_message(reply, len(messages))
    else:
        with st.chat_message("assistant"):
            if kind == "Quiz":
                with st.spinner("Thinking…"):
                    reply = generate(kind, topic)
                render_body(reply, len(messages))
            else:
                reply = generate(kind, topic)
                render_sources(reply)
                render_actions(reply, len(messages), hide_followup_hint=bool(value))
    messages.append(reply)
    chats.touch(chat)
    chats.save_all(ALL)

if value:
    text, uploads = unpack(value)

    for up in uploads:  # 1. index attached files
        if kb is None:
            kb = get_kb(cid)
        safe_name = Path(up.name).name
        dest = chats.files_dir(cid) / safe_name
        if safe_name in kb.files() or dest.exists():
            reason = (
                f"'{safe_name}' is already attached to this chat."
                if safe_name in kb.files()
                else f"a file named '{safe_name}' already exists in this chat."
            )
            note = f"Could not add **{up.name}**: {reason}"
            messages.append({"role": "assistant", "kind": "note", "content": note})
            render_message(messages[-1], len(messages) - 1)
            continue
        raw_bytes = up.getvalue()
        try:
            RAG.validate_upload(safe_name, len(raw_bytes), raw_bytes[:5])
        except ValueError as e:
            note = f"Could not add **{up.name}**: {e}"
            messages.append({"role": "assistant", "kind": "note", "content": note})
            render_message(messages[-1], len(messages) - 1)
            continue
        dest.write_bytes(raw_bytes)
        wrote_file = True
        with st.status(f"Indexing {up.name}…", expanded=True) as status:
            bar = st.progress(0.0)
            note_slot = st.empty()
            note_slot.caption("Reading and splitting the file…")

            def on_progress(done, total, bar=bar, note_slot=note_slot):
                bar.progress(done / total)
                note_slot.caption(f"Embedding {done} of {total} chunks…")

            def on_wait(sec, status=status, note_slot=note_slot, name=up.name):
                status.update(label=f"Indexing {name}… pausing {sec}s for rate limit")
                note_slot.caption(f"Pausing {sec}s for free-tier rate limit…")

            try:
                n = kb.add_file(dest, progress=on_progress, on_wait=on_wait)
                bar.progress(1.0)
                note_slot.caption(f"Done: {n} chunks indexed.")
                status.update(label=f"Added {up.name} ({n} chunks)", state="complete")
                note = f"Added **{up.name}** ({n} chunks). You can ask about it now."
            except ValueError as e:
                if wrote_file:
                    dest.unlink(missing_ok=True)
                status.update(label=f"Could not add {up.name}", state="error")
                note = f"Could not add **{up.name}**: {e}"
            except Exception as e:  # noqa: BLE001
                if wrote_file:
                    dest.unlink(missing_ok=True)
                logger.warning("Failed to index %s (%s)", up.name, type(e).__name__)
                status.update(label=f"Could not add {up.name}", state="error")
                note = f"Could not add **{up.name}**. Check the file format and provider settings."
        messages.append({"role": "assistant", "kind": "note", "content": note})
        render_message(messages[-1], len(messages) - 1)
        if chat["title"] == "New chat":
            chat["title"], chat["auto_title"] = short(up.name, 40), True

    if text:  # 2. a question typed in the message box (a follow-up if Ask was pressed)
        follow = st.session_state.pop("followup", None)
        history = list(messages[: follow + 1]) if follow is not None else list(messages)
        user_msg = {"role": "user", "kind": "text", "content": text}
        render_message(user_msg, len(messages))
        messages.append(user_msg)
        if chat["title"] == "New chat" or chat.get("auto_title"):
            chat["title"], chat["auto_title"] = short(text, 40), False

        if not (kb.files() if kb is not None else []):
            reply = {
                "role": "assistant",
                "kind": "note",
                "content": "Attach a document first using **+** in the message box.",
            }
            render_message(reply, len(messages))
        else:
            with st.chat_message("assistant"):
                reply = generate("Ask", text, history)
                render_sources(reply)
                render_actions(reply, len(messages), hide_followup_hint=True)
        messages.append(reply)

    chats.touch(chat)
    chats.save_all(ALL)
    if uploads:
        st.rerun()  # refresh the sidebar document list
