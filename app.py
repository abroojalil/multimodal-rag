"""Streamlit page: streamlit run app.py"""
import streamlit as st
from dotenv import load_dotenv

from ingest import INDEX_DIR, ROOT, main as build_index
from rag.embedder import GemmaEmbedder
from rag.index import Index
from rag.llm import answer, provider_config

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Ask my files", page_icon="📂")


@st.cache_resource(show_spinner="Loading EmbeddingGemma 2...")
def embedder():
    return GemmaEmbedder()


@st.cache_resource
def index():
    return Index.load(INDEX_DIR)


st.title("Ask my files")

with st.sidebar:
    folder = st.text_input("Folder", str(ROOT / "data"))
    if st.button("Re-index folder"):
        with st.spinner("Embedding files..."):
            build_index(folder)
        index.clear()
        st.success("Index rebuilt")
    k = st.slider("Sources to retrieve", 1, 10, 5)
    try:
        cfg = provider_config()
        st.caption(f"LLM: {cfg['provider']} / {cfg['model']}")
    except RuntimeError as e:
        st.error(str(e))

if not (INDEX_DIR / "items.json").exists():
    st.info("No index yet. Click **Re-index folder** in the sidebar.")
    st.stop()

question = st.chat_input("Ask about your files")
if question:
    st.chat_message("user").write(question)
    hits = index().search(question, embedder(), k=k)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                st.markdown(answer(question, hits))
        except Exception as e:  # show provider errors instead of a stack trace
            st.error(f"LLM call failed: {e}")
        with st.expander("Sources"):
            for item, score in hits:
                st.markdown(f"**{item.source}** · score {score:.3f}")
                if item.kind == "image":
                    st.image(item.content, width=300)
                else:
                    st.text(item.content[:500])
