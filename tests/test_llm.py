import pytest
from PIL import Image

from rag.llm import build_messages, provider_config
from rag.loaders import Item


def test_text_hits_go_into_context_with_source_names():
    hits = [(Item("a.docx", "text", "Staff get 25% off."), 0.9)]
    msgs = build_messages("discount?", hits)
    user = msgs[-1]["content"]
    text = " ".join(p["text"] for p in user if p["type"] == "text")
    assert "[a.docx]" in text and "25% off" in text and "discount?" in text


def test_image_hits_become_base64_image_parts(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (4, 4)).save(p)
    hits = [(Item("x.png", "image", str(p)), 0.5)]
    parts = build_messages("q", hits)[-1]["content"]
    imgs = [x for x in parts if x["type"] == "image_url"]
    assert imgs and imgs[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_text_only_mode_drops_images(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (4, 4)).save(p)
    hits = [(Item("x.png", "image", str(p)), 0.5)]
    parts = build_messages("q", hits, with_images=False)[-1]["content"]
    assert all(x["type"] == "text" for x in parts)


def test_provider_config_groq(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    cfg = provider_config()
    assert "groq.com" in cfg["base_url"] and cfg["api_key"] == "test-key"


def test_provider_config_missing_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        provider_config()


def test_provider_config_ollama_needs_no_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    cfg = provider_config()
    assert cfg["base_url"] == "http://localhost:11434/v1"
    assert cfg["api_key"]  # SDK needs a non-empty placeholder
    assert cfg["model"]


def test_think_blocks_are_removed():
    from rag.llm import strip_thinking
    assert strip_thinking("<think>reasoning...</think>\nThe answer is 8.") == "The answer is 8."


def test_missing_image_file_is_skipped_not_crashing(tmp_path):
    hits = [(Item("gone.png", "image", str(tmp_path / "gone.png")), 0.5),
            (Item("a.txt", "text", "hello"), 0.4)]
    parts = build_messages("q", hits)[-1]["content"]
    assert all(x["type"] == "text" for x in parts)
    assert any("hello" in x["text"] for x in parts)
