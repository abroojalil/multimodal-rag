"""Answer a question from retrieved items with OpenAI or Groq (same SDK)."""
import base64
import mimetypes
import os
from pathlib import Path

from openai import BadRequestError, OpenAI

from rag.loaders import Item

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY",
             "model_env": "GROQ_MODEL", "model": "qwen/qwen3.8-27b"},
    "openai": {"base_url": "https://api.openai.com/v1", "key": "OPENAI_API_KEY",
               "model_env": "OPENAI_MODEL", "model": "gpt-4o-mini"},
}

# Groq free tier allows 1000 output tokens/min; answers are short anyway
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))

SYSTEM = (
    "You answer questions about the user's files. Use only the provided context "
    "(text excerpts and images). Cite sources in square brackets, like [handbook.docx]. "
    "If the context does not contain the answer, say you could not find it in the files."
)


def provider_config() -> dict:
    name = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if name not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {name!r}")
    p = PROVIDERS[name]
    key = os.getenv(p["key"], "").strip()
    if not key:
        raise RuntimeError(f"{p['key']} is not set. Add it to .env.")
    model = os.getenv(p["model_env"], "").strip() or p["model"]
    return {"provider": name, "base_url": p["base_url"], "api_key": key, "model": model}


def _data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def build_messages(question: str, hits: list[tuple[Item, float]], with_images: bool = True) -> list[dict]:
    parts: list[dict] = [{"type": "text", "text": "Context from the user's files:"}]
    for item, _score in hits:
        if item.kind == "text":
            parts.append({"type": "text", "text": f"[{item.source}]\n{item.content}"})
        elif with_images:
            parts.append({"type": "text", "text": f"[{item.source}] (image below)"})
            parts.append({"type": "image_url", "image_url": {"url": _data_url(item.content)}})
    parts.append({"type": "text", "text": f"Question: {question}"})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]


def answer(question: str, hits: list[tuple[Item, float]]) -> str:
    cfg = provider_config()
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])

    def ask(with_images: bool) -> str:
        r = client.chat.completions.create(
            model=cfg["model"], temperature=0.1, max_tokens=MAX_TOKENS,
            messages=build_messages(question, hits, with_images),
        )
        return r.choices[0].message.content or ""

    has_images = any(i.kind == "image" for i, _ in hits)
    try:
        return ask(with_images=True)
    except BadRequestError:
        if not has_images:
            raise
        # model may not accept images: retry with text only
        return ask(with_images=False) + "\n\n_(Model could not read images; answered from text only.)_"
