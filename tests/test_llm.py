"""Testes do cliente do LLM (sem chamar o Ollama)."""

import json

import pandas as pd
import pytest

from llm import build_messages, check_local, few_shot_examples, parse_label

LABELS = ["negative", "neutral", "positive"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434/api/chat", "http://localhost:11434"])
def test_local_addresses_are_accepted(url: str) -> None:
    check_local(url)


@pytest.mark.parametrize("url", [
    "https://api.exemplo.com/api/chat",       # serviço externo
    "http://192.168.1.20:11434/api/chat",     # outra máquina da rede
    "http://127.0.0.1.exemplo.com/api/chat",  # truque com o nome
    "file:///etc/passwd",                     # outro protocolo
])
def test_remote_addresses_are_refused(url: str) -> None:
    with pytest.raises(ValueError):
        check_local(url)


@pytest.mark.parametrize(("content", "expected"), [
    ('{"label": "positive"}', "positive"),
    ('{"label": " Negative "}', "negative"),   # maiúsculas e espaços
    ('{"label": "mixed"}', "invalid"),         # etiqueta que não existe
    ("não é JSON", "invalid"),
    ('{"sentiment": "positive"}', "invalid"),  # campo errado
    ('["positive"]', "invalid"),
])
def test_parse_label(content: str, expected: str) -> None:
    assert parse_label(content, LABELS) == expected


def test_few_shot_takes_k_per_class_and_is_reproducible() -> None:
    train = pd.DataFrame({"text": [f"t{i}" for i in range(30)],
                          "label": ["negative"] * 10 + ["neutral"] * 10 + ["positive"] * 10})

    first = few_shot_examples(train, k_per_class=2, seed=42)

    assert sorted(label for _, label in first) == ["negative"] * 2 + ["neutral"] * 2 + ["positive"] * 2
    assert first == few_shot_examples(train, k_per_class=2, seed=42)


def test_messages_alternate_examples_and_end_with_the_tweet() -> None:
    messages = build_messages("o tweet", [("bom dia", "positive")])

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert json.loads(messages[2]["content"]) == {"label": "positive"}
    assert messages[-1]["content"] == "o tweet"
