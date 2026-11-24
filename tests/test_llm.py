"""Testes do cliente do LLM: só fala com a própria máquina e lê bem as respostas."""

import json

import pytest

from llm import build_messages, check_local, emotion_schema, parse_intensities

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434/api/chat", "http://localhost:11434"])
def test_local_addresses_are_accepted(url: str) -> None:
    check_local(url)


@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://10.0.0.5:11434", "file:///etc"])
def test_remote_addresses_are_refused(url: str) -> None:
    with pytest.raises(ValueError, match="locais"):
        check_local(url)


def test_schema_requires_every_emotion_with_0_to_3() -> None:
    schema = emotion_schema(EMOTIONS)

    assert schema["required"] == EMOTIONS
    assert all(p["enum"] == [0, 1, 2, 3] for p in schema["properties"].values())


def test_valid_answer_is_parsed() -> None:
    content = json.dumps({"anger": 2, "disgust": 0, "fear": 0, "joy": 0, "sadness": 1, "surprise": 0})

    assert parse_intensities(content, EMOTIONS) == {
        "anger": 2, "disgust": 0, "fear": 0, "joy": 0, "sadness": 1, "surprise": 0}


@pytest.mark.parametrize("content", [
    "não sei",                                          # não é JSON
    json.dumps({"anger": 1}),                           # faltam emoções
    json.dumps(dict.fromkeys(EMOTIONS, 7)),             # fora de 0–3
    json.dumps(dict.fromkeys(EMOTIONS, "alta")),        # não é número
])
def test_invalid_answers_give_none(content: str) -> None:
    assert parse_intensities(content, EMOTIONS) is None


def test_messages_end_with_the_text() -> None:
    messages = build_messages("que alegria!")

    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": "que alegria!"}
