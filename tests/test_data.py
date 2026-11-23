"""Testes da limpeza e da leitura dos tweets."""

import pytest

from prepare_data import normalize_text, parse_jsonl, parse_tsv


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Links passam a "http" (convenção usada no pré-treino do XLM-R Twitter)
        ("vejam https://t.co/AJKapP4vJe já", "vejam http já"),
        # Menções a pessoas passam a "@user" (protege nomes de utilizador)
        ("@joao_123 obrigado", "@user obrigado"),
        # Menções já anonimizadas ficam iguais
        ("@user 🤨 bebida", "@user 🤨 bebida"),
        # Espaços repetidos e quebras de linha passam a um só espaço
        ("muito   bom\n\nmesmo ", "muito bom mesmo"),
        # Emojis e acentos mantêm-se: transportam sentimento
        ("Estou triste 😔", "Estou triste 😔"),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_parse_tsv() -> None:
    df = parse_tsv("tweet\tlabel\nEu amo meu país\tpositive\nQue dia mau\tnegative\n")

    assert list(df.columns) == ["text", "label"]
    assert df["label"].tolist() == ["positive", "negative"]


def test_parse_jsonl_maps_numbers_to_labels() -> None:
    # Na cardiffnlp: 0 = negativo, 1 = neutro, 2 = positivo
    content = (
        '{"text": "horrível", "label": "0"}\n'
        '{"text": "ok", "label": "1"}\n'
        '{"text": "adorei", "label": "2"}\n'
    )

    assert parse_jsonl(content)["label"].tolist() == ["negative", "neutral", "positive"]


def test_unknown_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="mixed"):
        parse_tsv("tweet\tlabel\nolá\tmixed\n")
