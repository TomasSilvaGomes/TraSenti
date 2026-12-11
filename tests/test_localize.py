"""Testes da leitura das adaptações PT-BR -> PT-PT."""

import json

import pytest

from nucleo.localize import parse_localized

ORIGINAL = "Você viu o jogo ontem? Tô muito feliz!!"


def answer(text: str) -> str:
    return json.dumps({"texto": text}, ensure_ascii=False)


def test_adapted_text_is_kept() -> None:
    text, state = parse_localized(answer("Viste o jogo ontem? Estou muito feliz!!"), ORIGINAL, 0.5, 2.0)

    assert (text, state) == ("Viste o jogo ontem? Estou muito feliz!!", "alterado")


def test_unchanged_text_is_marked() -> None:
    assert parse_localized(answer(ORIGINAL), ORIGINAL, 0.5, 2.0) == (ORIGINAL, "igual")


def test_text_is_normalized_like_the_original() -> None:
    text, _ = parse_localized(answer("Viste  o jogo @joao? https://x.pt/a"), ORIGINAL, 0.1, 5.0)

    assert text == "Viste o jogo @user? http"


@pytest.mark.parametrize("content", [
    "Aqui está a adaptação: ...",                     # não é JSON
    json.dumps({"outra": "coisa"}),                   # falta "texto"
    answer(""),                                       # vazio
    answer("Feliz."),                                 # demasiado curto (resumiu)
    answer(ORIGINAL + " Nota: adaptei você para tu, tô para estou e mantive os emojis e a pontuação."),
])
def test_bad_answers_fall_back_to_the_original(content: str) -> None:
    assert parse_localized(content, ORIGINAL, 0.5, 2.0) == (ORIGINAL, "falhou")


def test_localize_messages_squeeze_repeats() -> None:
    from nucleo.localize import SYSTEM_PROMPT, localize_messages

    messages = localize_messages("kkkkkkkk que vergonha")

    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1]["content"] == "kkk que vergonha"
