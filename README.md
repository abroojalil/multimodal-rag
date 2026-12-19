# Ask my files: multimodal RAG

Ask questions about a folder of mixed files (docx, pdf, json, png/jpg/webp, sql, csv, txt, md).

- **Embeddings:** [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2), run locally (GPU if available, else CPU). Text and images share one 768-dim space, so a question can retrieve an image.
- **Answers:** local Ollama, Groq, or OpenAI, all through the OpenAI SDK. If one is unavailable, the next one answers. Retrieved images go to the model as images.
- **Index:** numpy matrix + `items.json` in `index/`.
- **UI:** Streamlit.

## Requirements

- Python 3.10 or newer
- At least **one** LLM: [Ollama](https://ollama.com) (free, local) **or** a Groq key **or** an OpenAI key
- ~1.5 GB disk for EmbeddingGemma 2 (downloaded on first run). NVIDIA GPU optional.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # then fill in what you have
```

Optional, NVIDIA GPU (~35x faster indexing). Swap in the CUDA build of torch:

```powershell
.\.venv\Scripts\python -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

On macOS/Linux use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

## Run

```powershell
.\.venv\Scripts\python make_samples.py      # makes the 6 sample files in data/
.\.venv\Scripts\python ingest.py            # embeds data/ into index/
.\.venv\Scripts\python -m streamlit run app.py
.\.venv\Scripts\python -m pytest -q
```

To use your own files, put them in `data/` (or pick another folder in the sidebar) and click **Re-index folder**. Files that cannot be read are skipped with a warning.

## Choosing the LLM

| `.env` | What happens |
|---|---|
| `LLM_PROVIDER` empty | try Ollama, then Groq, then OpenAI (skips any without a key) |
| `LLM_PROVIDER=groq` | try Groq first, then the others |
| `LLM_FALLBACK=false` | use only `LLM_PROVIDER`, never fall back |

A provider is skipped if it is not running, its model is missing, its key is rejected, or it is rate-limited. The page shows which provider answered and why others were skipped.

### Fully local (no API keys, nothing leaves the machine)

```powershell
ollama pull gemma3:4b      # 3.3 GB, reads images, fits a 6 GB GPU
```

Then set `LLM_PROVIDER=ollama` and `LLM_FALLBACK=false` in `.env`. On an RTX 3060 laptop, answers take about 4-9 s after a one-time model load.

## Prompt-injection guard

Before the LLM sees anything, a small classifier checks:

- **the question**: an attack like "ignore previous instructions…" is refused, and the LLM is never called.
- **every retrieved text chunk**: instructions hidden inside your files (indirect injection) are dropped, and the page names the file. The sample `supplier_note.txt` is a poisoned file that shows this.

| `GUARD=` | Model | Where |
|---|---|---|
| `local` (default) | [protectai/deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) (~740 MB, Apache-2.0) | this machine, ~0.1 s per check |
| `groq` | Meta Llama Prompt Guard 2 86M | Groq (needs `GROQ_API_KEY`) |
| `off` | none | |

If the chosen guard can't load, the other one is tried. If neither loads, the app warns and continues; set `GUARD_REQUIRED=true` to refuse instead. Tune sensitivity with `GUARD_THRESHOLD` (default 0.99 local, 0.9 Groq; the local model scores harmless text up to ~0.7 and attacks ~1.0).

Limits: images are not scanned (the classifiers read text only), and no classifier catches every attack. Treat the guard as one layer of protection, not a guarantee.

## Layout

| File | Job |
|---|---|
| `rag/loaders.py` | one loader per file type → `Item(source, kind, content)`; skips broken files |
| `rag/chunker.py` | ~800-char word chunks with overlap |
| `rag/embedder.py` | EmbeddingGemma 2 wrapper (query/document prompts, images, CPU/GPU) |
| `rag/index.py` | build, cosine search, save/load |
| `rag/guard.py` | prompt-injection check on the question and retrieved chunks |
| `rag/llm.py` | prompt with sources + images; Ollama/Groq/OpenAI with fallback |
| `app.py` | Streamlit page |

Sample data is made up ("Northwind Coffee").
