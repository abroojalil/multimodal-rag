"""Answer a question from retrieved items with Ollama (local), Groq or OpenAI.

All three speak the OpenAI API. Providers are tried in order; if one is down,
missing a model, has a bad key or is rate-limited, the next one answers.
"""
import base64
import mimetypes
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import openai
from openai import OpenAI

from rag.loaders import Item

PROVIDERS = {
    # fully local: no key, nothing leaves the machine
    "ollama": {"base_url": "http://localhost:11434/v1", "key": None,
               "model_env": "OLLAMA_MODEL", "model": "gemma3:4b"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY",
             "model_env": "GROQ_MODEL", "model": "qwen/qwen3.8-27b"},
    "openai": {"base_url": "https://api.openai.com/v1", "key": "OPENAI_API_KEY",
               "model_env": "OPENAI_MODEL", "model": "gpt-4o-mini"},
}
ORDER = ["ollama", "groq", "openai"]

# Groq free tier allows 1000 output tokens/min; answers are short anyway
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))

SYSTEM = (
    "You answer questions about the user's files. Use only the provided context "
    "(text excerpts and images). Cite sources in square brackets, like [handbook.docx]. "
    "If the context does not contain the answer, say you could not find it in the files."
)

SETUP_HELP = (
    "No LLM is available. Do one of these, then retry:\n"
    "- Local: install Ollama (https://ollama.com) and run `ollama pull gemma3:4b`\n"
    "- Cloud: put GROQ_API_KEY or OPENAI_API_KEY in .env"
)


@dataclass
class Answer:
    text: str
    provider: str
    model: str
    skipped: list[str] = field(default_factory=list)  # why earlier providers were skipped


def provider_config(name: str | None = None) -> dict:
    name = (name or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    if name not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {name!r}")
    p = PROVIDERS[name]
    if p["key"] is None:
        key = "ollama"  # the SDK needs a non-empty value; Ollama ignores it
    else:
        key = os.getenv(p["key"], "").strip()
        if not key:
            raise RuntimeError(f"{p['key']} is not set. Add it to .env.")
    model = os.getenv(p["model_env"], "").strip() or p["model"]
    base_url = os.getenv("OLLAMA_BASE_URL", p["base_url"]) if name == "ollama" else p["base_url"]
    return {"provider": name, "base_url": base_url, "api_key": key, "model": model}


def candidates() -> list[dict]:
    """Providers to try, in order: LLM_PROVIDER first, then the rest that are configured."""
    preferred = os.getenv("LLM_PROVIDER", "").strip().lower()
    if preferred and preferred not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {preferred!r}")
    fallback = os.getenv("LLM_FALLBACK", "true").strip().lower() not in ("0", "false", "no")
    names = [preferred] if preferred else []
    if fallback or not preferred:
        names += [n for n in ORDER if n != preferred]
    out = []
    for n in names:
        try:
            out.append(provider_config(n))
        except RuntimeError:
            pass  # no key for this provider: skip it
    return out


def strip_thinking(text: str) -> str:
    """Reasoning models (e.g. deepseek-r1) prefix answers with <think>...</think>."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def build_messages(question: str, hits: list[tuple[Item, float]], with_images: bool = True) -> list[dict]:
    parts: list[dict] = [{"type": "text", "text": "Context from the user's files:"}]
    for item, _score in hits:
        if item.kind == "text":
            parts.append({"type": "text", "text": f"[{item.source}]\n{item.content}"})
        elif with_images and Path(item.content).is_file():  # image may be deleted since indexing
            parts.append({"type": "text", "text": f"[{item.source}] (image below)"})
            parts.append({"type": "image_url", "image_url": {"url": _data_url(item.content)}})
    parts.append({"type": "text", "text": f"Question: {question}"})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]


def _call(cfg: dict, messages: list[dict]) -> str:
    # no retries for local Ollama: if it is not running, fail fast and fall back
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"],
                    max_retries=0 if cfg["provider"] == "ollama" else 2)
    r = client.chat.completions.create(model=cfg["model"], temperature=0.1,
                                       max_tokens=MAX_TOKENS, messages=messages)
    return strip_thinking(r.choices[0].message.content or "")


def _why(cfg: dict, err: Exception) -> str:
    name, model = cfg["provider"], cfg["model"]
    if isinstance(err, openai.APIConnectionError):
        reason = "not reachable" + (" (is Ollama installed and running?)" if name == "ollama" else "")
    elif isinstance(err, openai.NotFoundError):
        reason = f"model {model} not found" + (f" (run `ollama pull {model}`)" if name == "ollama" else "")
    elif isinstance(err, (openai.AuthenticationError, openai.PermissionDeniedError)):
        reason = "API key rejected"
    elif isinstance(err, openai.RateLimitError):
        reason = "rate limit reached"
    else:
        reason = f"{type(err).__name__}: {str(err)[:120]}"
    return f"{name}: {reason}"


# errors that mean "this provider can't answer right now, try the next one"
FALLBACK_ERRORS = (openai.APIConnectionError, openai.NotFoundError, openai.AuthenticationError,
                   openai.PermissionDeniedError, openai.RateLimitError, openai.InternalServerError)


def answer(question: str, hits: list[tuple[Item, float]], call=_call) -> Answer:
    has_images = any(i.kind == "image" for i, _ in hits)
    skipped: list[str] = []
    for cfg in candidates():
        try:
            try:
                text = call(cfg, build_messages(question, hits))
            except openai.BadRequestError:
                if not has_images:
                    raise
                # model may not accept images: retry with text only
                text = call(cfg, build_messages(question, hits, with_images=False))
                text += "\n\n_(Model could not read images; answered from text only.)_"
            return Answer(text, cfg["provider"], cfg["model"], skipped)
        except FALLBACK_ERRORS as err:
            skipped.append(_why(cfg, err))
    tried = "\n".join(f"- {s}" for s in skipped) or "- none configured"
    raise RuntimeError(f"{SETUP_HELP}\n\nTried:\n{tried}")
