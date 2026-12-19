# Ask my files: multimodal RAG

Ask questions about a folder of mixed files (docx, pdf, json, png/jpg, sql, csv, txt, md).

- **Embeddings:** [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2), run locally. Text and images share one 768-dim space, so a question can retrieve an image.
- **Answers:** OpenAI or Groq through the OpenAI SDK. Retrieved images go to the model as images, so it can read things like the floor plan.
- **Index:** numpy matrix + `items.json` in `index/`.
- **UI:** Streamlit.

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install sentence-transformers[image] torch pypdf python-docx pillow numpy openai streamlit python-dotenv reportlab pytest
# NVIDIA GPU (optional, ~35x faster indexing): swap in the CUDA build
.\.venv\Scripts\python -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu130
copy .env.example .env   # then add GROQ_API_KEY or OPENAI_API_KEY
```

## Run

```powershell
.\.venv\Scripts\python make_samples.py      # makes the 6 sample files in data/
.\.venv\Scripts\python ingest.py            # embeds data/ into index/
.\.venv\Scripts\python -m streamlit run app.py
.\.venv\Scripts\python -m pytest -q
```

To use your own files, put them in `data/` (or pick another folder in the sidebar) and click **Re-index folder**.

## Layout

| File | Job |
|---|---|
| `rag/loaders.py` | one loader per file type → `Item(source, kind, content)` |
| `rag/chunker.py` | ~800-char word chunks with overlap |
| `rag/embedder.py` | EmbeddingGemma 2 wrapper (query/document prompts, images) |
| `rag/index.py` | build, cosine search, save/load |
| `rag/llm.py` | prompt with sources + images, OpenAI/Groq switch |
| `app.py` | Streamlit page |

Sample data is made up ("Northwind Coffee").
