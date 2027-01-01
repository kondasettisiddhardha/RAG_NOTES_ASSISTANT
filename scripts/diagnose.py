"""Find out WHY a question says 'Not found in your documents'.

Usage (from the project folder):
    python diagnose.py "explain hardware interface"
    python diagnose.py "explain hardware interface" --chat CHAT_ID
    python diagnose.py "explain hardware interface" --ask      # also calls the language model

It checks three things in order:
  1. Is the text in the index at all?   (if not: the PDF text was not extracted properly)
  2. Does retrieval bring those chunks back?   (if not: a search problem)
  3. What does the model say when it is given them?   (--ask)
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chats  # noqa: E402
import RAG  # noqa: E402

STOP = {
    "explain",
    "what",
    "how",
    "the",
    "and",
    "for",
    "are",
    "does",
    "about",
    "tell",
    "give",
    "with",
    "from",
    "this",
    "that",
    "was",
    "were",
    "who",
    "why",
    "when",
    "where",
    "which",
    "describe",
    "define",
    "show",
    "list",
    "please",
}


def snippet(text, word, width=110):
    i = text.lower().find(word.lower())
    if i < 0:
        return text[:width].replace("\n", " ")
    a, b = max(0, i - width // 2), min(len(text), i + width // 2)
    return text[a:b].replace("\n", " ")


def pick_chat(chat_id):
    allc = chats.load_all()
    if chat_id:
        return allc[chat_id]["id"], allc[chat_id]["title"]
    for c in chats.recent_first(allc):
        kb = RAG.KnowledgeBase(chats.index_path(c["id"]))
        if kb.files():
            return c["id"], c["title"]
    raise SystemExit("No chat with documents found in data/chats.json.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--chat", default="")
    ap.add_argument("--ask", action="store_true")
    args = ap.parse_args()

    cid, title = pick_chat(args.chat)
    kb = RAG.KnowledgeBase(chats.index_path(cid))
    print(
        f"Engine version: {getattr(RAG, 'VERSION', 'OLD FILE: replace RAG.py with the latest')}"
        f" | provider: {RAG.LLM_PROVIDER} | models: {RAG.LLM_MODELS}"
    )
    print(f"Chat: {title} ({cid})")
    if kb.stale:
        raise SystemExit(
            "This index was built with another embedding model. "
            "Open the chat in the app once so it re-indexes, then run this again."
        )
    s = kb.searcher
    print(
        f"Files: {kb.files()} | chunks: {len(s.docs)} | embeddings: {RAG.EMBED_ID} | mode: {RAG.DEFAULT_MODE}"
    )
    toc = [RAG.loc(d) for d in s.docs if RAG._is_toc(d)]
    print(
        f"Contents-page chunks detected (down-ranked in search): {toc[:12]}{' ...' if len(toc) > 12 else ''}"
    )

    # 1. is the text there?
    words = [w for w in re.findall(r"[a-z0-9]+", args.question.lower()) if len(w) > 2 and w not in STOP]
    phrase = " ".join(words)
    print(f"\n[1] Is the text in the index?  (searching for: {words})")
    in_phrase = [d for d in s.docs if phrase and phrase in re.sub(r"\s+", " ", d.page_content.lower())]
    print(f"   exact phrase '{phrase}': found in {len(in_phrase)} chunk(s)")
    for d in in_phrase[:4]:
        print(f"      {RAG.src(d)} {RAG.loc(d)}: ...{snippet(d.page_content, words[0])}...")
    for w in words:
        n = sum(w in d.page_content.lower() for d in s.docs)
        print(f"   word '{w}': in {n} chunk(s)")
    if not any(sum(w in d.page_content.lower() for d in s.docs) for w in words):
        print(
            "   -> None of these words are in the index. The PDF text may not have been extracted "
            "(text inside images, scanned pages) or the document uses different words."
        )
    mid = s.docs[len(s.docs) // 2]
    print(f"   extraction sample ({RAG.loc(mid)}): {mid.page_content[:200]!r}")

    # 2. what does retrieval return?
    print("\n[2] What does retrieval return?")
    modes = [m for m in ("sim", "hybrid", "rerank") if m != "rerank" or RAG.rerank_available()]
    for mode in modes:
        docs = s.search(args.question, mode=mode, k=5)
        print(f"   {mode}:")
        for i, d in enumerate(docs, 1):
            has = any(w in d.page_content.lower() for w in words)
            print(
                f"      {i}. {RAG.loc(d):<9} {'has-words' if has else '         '} "
                f"{d.page_content[:90].replace(chr(10), ' ')!r}"
            )

    # 3. what the model receives / says
    docs = RAG.retrieve(kb, args.question, RAG.DEFAULT_MODE)
    ctx = RAG.format_context(docs)
    print(
        f"\n[3] Context sent to the model: {len(docs)} chunks, {len(ctx)} characters "
        f"(cap {RAG.MAX_CONTEXT_CHARS or 'none'}), pages {sorted({RAG.loc(d) for d in docs})}"
    )
    if args.ask:
        text, used = RAG.answer(kb, args.question, RAG.DEFAULT_MODE)
        print("\nModel answer:\n" + text)
        if RAG.too_large(text):
            print(
                "\nEvery model said the request is too large even after shrinking it. Look for "
                "'limit ... requested ...' above: it is Groq's token limit for your account."
            )
    else:
        print("   (add --ask to also see the model's answer)")

    print("\nHow to read this:")
    print(" - Text missing in [1]            -> extraction problem, not a search problem.")
    print(" - Text present, not in [2]       -> search problem (tell me the output).")
    print(
        " - Text present and in [2], but the app says Not found -> model/prompt problem: "
        "try --ask, and check the model list in .env."
    )


if __name__ == "__main__":
    main()
