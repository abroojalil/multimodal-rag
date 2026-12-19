"""Streamlit page: streamlit run app.py"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingest import INDEX_DIR, ROOT, main as build_index
from rag.embedder import GemmaEmbedder
from rag.guard import check, load_guard
from rag.index import Index
from rag.llm import SETUP_HELP, answer, candidates

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Ask my files", page_icon="📂")


@st.cache_resource(show_spinner="Loading EmbeddingGemma 2...")
def embedder():
    return GemmaEmbedder()


@st.cache_resource(show_spinner="Loading prompt-injection guard...")
def guard():
    return load_guard()


@st.cache_resource
def index():
    return Index.load(INDEX_DIR)


st.title("Ask my files")

with st.sidebar:
    folder = st.text_input("Folder", str(ROOT / "data"))
    if st.button("Re-index folder"):
        try:
            with st.spinner("Embedding files..."):
                build_index(folder)
            index.clear()
            st.success("Index rebuilt")
        except ValueError as e:  # missing or empty folder
            st.error(str(e))
    k = st.slider("Sources to retrieve", 1, 10, 5)
    try:
        chain = candidates()
        if chain:
            st.caption("LLM order: " + " → ".join(f"{c['provider']} ({c['model']})" for c in chain))
        else:
            st.warning(SETUP_HELP)
    except RuntimeError as e:  # e.g. LLM_PROVIDER typo
        st.error(str(e))
    try:
        g = guard()
        st.caption(f"Guard: {g.name}" if g else "Guard: off (no injection checks)")
    except RuntimeError as e:  # GUARD typo, or GUARD_REQUIRED and nothing loads
        st.error(str(e))
        st.stop()

if not (INDEX_DIR / "items.json").exists():
    st.info("No index yet. Click **Re-index folder** in the sidebar.")
    st.stop()

question = st.chat_input("Ask about your files")
if question:
    st.chat_message("user").write(question)
    hits = index().search(question, embedder(), k=k)
    verdict = check(question, hits, guard())
    with st.chat_message("assistant"):
        if verdict.question_blocked:
            st.warning("Blocked: this question looks like a prompt-injection attempt.")
            st.stop()
        if verdict.blocked_sources:
            st.warning("Ignored possible injected instructions in: " + ", ".join(verdict.blocked_sources))
        if verdict.warning:
            st.caption(verdict.warning)
        hits = verdict.hits
        try:
            with st.spinner("Thinking..."):
                result = answer(question, hits)
            st.markdown(result.text)
            where = "on this computer" if result.provider == "ollama" else "in the cloud"
            st.caption(f"Answered by {result.provider} / {result.model} ({where})")
            for note in result.skipped:
                st.caption(f"Skipped {note}")
        except Exception as e:  # show provider errors instead of a stack trace
            st.error(f"Could not get an answer: {e}")
        with st.expander("Sources"):
            for item, score in hits:
                st.markdown(f"**{item.source}** · score {score:.3f}")
                if item.kind == "image":
                    if Path(item.content).is_file():
                        st.image(item.content, width=300)
                    else:
                        st.caption("(image file no longer exists; re-index the folder)")
                else:
                    st.text(item.content[:500])
