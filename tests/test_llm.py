"""Testes do cliente do LLM: só fala com a própria máquina, as duas perguntas e a leitura das respostas."""

import json

import pytest

from modelos.llm import (
    INTRO,
    VARIETY_HINTS,
    build_messages,
    check_local,
    emotion_schema,
    parse_intensities,
    system_prompt,
)

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434/api/chat", "http://localhost:11434"])
def test_local_addresses_are_accepted(url: str) -> None:
    check_local(url)


@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://10.0.0.5:11434", "file:///etc"])
def test_remote_addresses_are_refused(url: str) -> None:
    with pytest.raises(ValueError, match="locais"):
        check_local(url)


def test_neutral_prompt_names_no_variety() -> None:
    prompt = system_prompt("neutro")

    for word in ("Brasil", "Portugal", "Moçambique", "europeu"):
        assert word not in prompt


@pytest.mark.parametrize(("variety", "word"), [("br", "Brasil"), ("pt", "Portugal")])
def test_variety_prompt_only_adds_the_variety(variety: str, word: str) -> None:
    neutral, told = system_prompt("neutro"), system_prompt("variedade", variety)

    assert word in told
    # Fora da frase da variedade, as duas perguntas são iguais
    assert told == neutral.replace(INTRO, f"{INTRO} {VARIETY_HINTS[variety]}", 1)


def test_variety_prompt_needs_a_variety() -> None:
    with pytest.raises(ValueError):
        system_prompt("variedade")


def test_schema_requires_every_emotion_with_0_to_3() -> None:
    schema = emotion_schema(EMOTIONS)

    assert schema["required"] == EMOTIONS
    assert all(p["enum"] == [0, 1, 2, 3] for p in schema["properties"].values())


def test_valid_answer_is_parsed() -> None:
    content = json.dumps({"anger": 2, "disgust": 0, "fear": 0, "joy": 0, "sadness": 1, "surprise": 0})

    assert parse_intensities(content, EMOTIONS) == {
        "anger": 2, "disgust": 0, "fear": 0, "joy": 0, "sadness": 1, "surprise": 0}


@pytest.mark.parametrize("content", [
    "não sei",
    json.dumps({"anger": 1}),
    json.dumps(dict.fromkeys(EMOTIONS, 7)),
    json.dumps(dict.fromkeys(EMOTIONS, "alta")),
])
def test_invalid_answers_give_none(content: str) -> None:
    assert parse_intensities(content, EMOTIONS) is None


def test_messages_end_with_the_text() -> None:
    messages = build_messages("que alegria!", "variedade", "pt")

    assert messages[0]["role"] == "system" and "Portugal" in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": "que alegria!"}


def test_missing_model_gives_a_clear_message(monkeypatch) -> None:
    import urllib.error
    import urllib.request

    from modelos.llm import chat

    def not_found(*args, **kwargs):
        raise urllib.error.HTTPError("http://127.0.0.1:11434/api/chat", 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", not_found)
    cfg = {"host": "http://127.0.0.1:11434", "temperature": 0, "timeout": 5}

    with pytest.raises(SystemExit, match="ollama pull modelo-x"):
        chat(build_messages("olá"), "modelo-x", cfg)


def test_unload_asks_ollama_to_free_the_model(monkeypatch) -> None:
    import urllib.request

    from modelos.llm import unload

    sent = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        sent["url"], sent["body"] = request.full_url, json.loads(request.data)
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    unload("m", {"host": "http://127.0.0.1:11434", "timeout": 5})

    assert sent == {"url": "http://127.0.0.1:11434/api/generate", "body": {"model": "m", "keep_alive": 0}}
    with pytest.raises(ValueError, match="locais"):
        unload("m", {"host": "http://exemplo.com:11434", "timeout": 5})
