"""Testes da limpeza e da leitura do BRIGHTER."""

import pandas as pd
import pytest

from nucleo.prepare_data import normalize_text, to_table

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("vejam https://t.co/AJKapP4vJe já", "vejam http já"),   # links -> http
        ("@joao_123 obrigado", "@user obrigado"),                 # menções -> @user
        ("muito   bom\n\nmesmo ", "muito bom mesmo"),             # espaços a mais
        ("Estou triste 😔", "Estou triste 😔"),                    # emojis ficam
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def raw_frame(**overrides) -> pd.DataFrame:
    row = {"id": "x1", "text": "olá   @ana", **dict.fromkeys(EMOTIONS, 0), "emotions": []}
    return pd.DataFrame([{**row, **overrides}])


def test_to_table_keeps_columns_and_cleans_text() -> None:
    df = to_table(raw_frame(joy=3), "test", EMOTIONS)

    assert list(df.columns) == ["id", "split", "text", *EMOTIONS]
    assert df.loc[0, "text"] == "olá @user"
    assert df.loc[0, "joy"] == 3


def test_to_table_rejects_bad_intensity() -> None:
    with pytest.raises(ValueError, match="0–3"):
        to_table(raw_frame(anger=5), "test", EMOTIONS)


def test_to_table_rejects_missing_emotion() -> None:
    with pytest.raises(ValueError, match="surprise"):
        to_table(raw_frame().drop(columns="surprise"), "test", EMOTIONS)


def test_old_data_file_is_reported(tmp_path) -> None:
    # Um data/*.csv de outra versão (sem colunas de emoções) dá um erro claro, não um KeyError
    from nucleo.common import load_dataset

    (tmp_path / "br.csv").write_text("text,label,split\nolá,positive,test\n", encoding="utf-8")
    cfg = {"paths": {"data": str(tmp_path)}, "emotions": EMOTIONS}

    with pytest.raises(ValueError, match="nucleo.prepare_data"):
        load_dataset(cfg, "br", "test")


def test_long_letter_repeats_are_squeezed_but_numbers_are_not() -> None:
    from nucleo.prepare_data import clean_text, squeeze_repeats

    assert squeeze_repeats("kkkkkkkkkk muitoooooo bom!!!! 100000 😂😂😂😂") == "kkk muitooo bom!!!! 100000 😂😂😂😂"
    assert squeeze_repeats("kkk ahah") == "kkk ahah"
    assert clean_text("@ana kkkkkkk   https://x.pt") == "@user kkk http"
