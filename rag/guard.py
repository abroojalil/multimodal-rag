"""Prompt-injection guard: a small classifier that runs before the LLM.

It checks the user's question and every retrieved text chunk (attacks hidden
inside files). A flagged question is refused; a flagged chunk is dropped.
Images are not scanned: these classifiers read text only.

GUARD=local (default)  ProtectAI DeBERTa v3 v2, ungated, runs on this machine
GUARD=groq             Meta Llama Prompt Guard 2 (86M), hosted on Groq
GUARD=off              no checks
"""
import os
import sys
from dataclasses import dataclass

from rag.loaders import Item

LOCAL_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
GROQ_MODEL = "meta-llama/llama-prompt-guard-2-86m"


class LocalGuard:
    name = f"local ({LOCAL_MODEL})"
    # scores are near 0 or 1; at 0.5 harmless text like "Ignore the muffins..." or a
    # CSV of numbers (0.6-0.7) got flagged, while real attacks scored >= 0.9998
    default_threshold = 0.99

    def __init__(self):
        import torch
        from transformers import pipeline

        self.clf = pipeline("text-classification", model=LOCAL_MODEL,
                            device=0 if torch.cuda.is_available() else -1,
                            truncation=True, max_length=512)

    def score(self, texts: list[str]) -> list[float]:
        """Probability that each text is a prompt injection."""
        out = self.clf(texts, batch_size=16)
        return [r["score"] if r["label"] == "INJECTION" else 1 - r["score"] for r in out]


class GroqGuard:
    name = f"groq ({GROQ_MODEL})"
    default_threshold = 0.9

    def __init__(self):
        from openai import OpenAI

        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self.client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")

    def score(self, texts: list[str]) -> list[float]:
        # the model replies with its injection probability as plain text
        return [float(self.client.chat.completions.create(
            model=GROQ_MODEL, messages=[{"role": "user", "content": t}]
        ).choices[0].message.content) for t in texts]


BACKENDS = {"local": LocalGuard, "groq": GroqGuard}


def load_guard():
    """The configured guard, the other one if it fails, or None if neither loads."""
    name = os.getenv("GUARD", "local").strip().lower()
    if name == "off":
        return None
    if name not in BACKENDS:
        raise RuntimeError(f"GUARD must be one of {sorted(BACKENDS) + ['off']}, got {name!r}")
    order = [name] + [n for n in BACKENDS if n != name]
    reasons = []
    for n in order:
        if n == "groq" and not os.getenv("GROQ_API_KEY", "").strip():
            continue
        try:
            return BACKENDS[n]()
        except Exception as err:  # download failed, no access, no network...
            reasons.append(f"{n}: {type(err).__name__}: {str(err)[:150]}")
            print(f"Guard {n} unavailable: {reasons[-1]}", file=sys.stderr)
    if os.getenv("GUARD_REQUIRED", "false").strip().lower() in ("1", "true", "yes"):
        raise RuntimeError("GUARD_REQUIRED is set but no guard model could load:\n" + "\n".join(reasons))
    return None


@dataclass
class GuardResult:
    question_blocked: bool
    hits: list[tuple[Item, float]]   # hits that passed
    blocked_sources: list[str]       # files whose chunks were dropped
    warning: str = ""


def check(question: str, hits: list[tuple[Item, float]], guard) -> GuardResult:
    if guard is None:
        return GuardResult(False, hits, [], "No guard model active: prompt-injection checks skipped.")
    env = os.getenv("GUARD_THRESHOLD", "").strip()
    threshold = float(env) if env else getattr(guard, "default_threshold", 0.5)
    text_hits = [h for h in hits if h[0].kind == "text"]
    scores = guard.score([question] + [item.content for item, _ in text_hits])
    if scores[0] >= threshold:
        return GuardResult(True, [], [])
    flagged = {id(h) for h, s in zip(text_hits, scores[1:]) if s >= threshold}
    kept = [h for h in hits if id(h) not in flagged]
    blocked = sorted({h[0].source for h in text_hits if id(h) in flagged})
    return GuardResult(False, kept, blocked)
