"""Provider fallback: the app must answer with whatever is available."""
import openai
import pytest

from rag.llm import answer, candidates
from rag.loaders import Item

HITS = [(Item("a.docx", "text", "Staff get 25% off."), 0.9)]


def no_keys(monkeypatch):
    for k in ["LLM_PROVIDER", "GROQ_API_KEY", "OPENAI_API_KEY", "LLM_FALLBACK"]:
        monkeypatch.delenv(k, raising=False)


def make_error(cls):
    """Build an SDK error without depending on the SDK's HTTP library."""
    err = cls.__new__(cls)
    Exception.__init__(err, "boom")
    return err


def conn_error():
    return make_error(openai.APIConnectionError)


def status_error(cls, _code):
    return make_error(cls)


def test_default_order_is_local_first(monkeypatch):
    no_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    assert [c["provider"] for c in candidates()] == ["ollama", "groq", "openai"]


def test_chosen_provider_goes_first_and_keyless_ones_are_skipped(monkeypatch):
    no_keys(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert [c["provider"] for c in candidates()] == ["groq", "ollama"]


def test_fallback_can_be_turned_off(monkeypatch):
    no_keys(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("LLM_FALLBACK", "false")
    assert [c["provider"] for c in candidates()] == ["ollama"]


def test_unknown_provider_is_a_clear_error(monkeypatch):
    no_keys(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "olama")
    with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
        candidates()


@pytest.mark.parametrize("error", [
    conn_error(),                                            # Ollama not running
    status_error(openai.NotFoundError, 404),                 # model not pulled
    status_error(openai.AuthenticationError, 401),           # bad key
    status_error(openai.RateLimitError, 429),                # rate limit
])
def test_falls_back_to_next_provider(monkeypatch, error):
    no_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    calls = []

    def fake_call(cfg, messages):
        calls.append(cfg["provider"])
        if cfg["provider"] == "ollama":
            raise error
        return "25% [a.docx]"

    result = answer("discount?", HITS, call=fake_call)
    assert result.text == "25% [a.docx]"
    assert result.provider == "groq"
    assert calls == ["ollama", "groq"]
    assert result.skipped and "ollama" in result.skipped[0]


def test_model_not_pulled_hint_mentions_ollama_pull(monkeypatch):
    no_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "g")

    def fake_call(cfg, messages):
        if cfg["provider"] == "ollama":
            raise status_error(openai.NotFoundError, 404)
        return "ok"

    assert "ollama pull" in answer("q", HITS, call=fake_call).skipped[0]


def test_nothing_available_gives_setup_help(monkeypatch):
    no_keys(monkeypatch)

    def fake_call(cfg, messages):
        raise conn_error()

    with pytest.raises(RuntimeError, match="GROQ_API_KEY|OPENAI_API_KEY|Ollama"):
        answer("q", HITS, call=fake_call)
