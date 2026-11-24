"""Testes da lógica da app (analysis.py) e da app Streamlit, sem chamar os modelos."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from analysis import (
    analyze_texts,
    co_occurrence,
    compare_presence,
    dominant,
    dominant_counts,
    level_shares,
    parse_upload,
    split_lines,
    summarize,
    top_examples,
)
from common import ROOT, load_config

CFG = load_config()
EMOTIONS, NAMES = CFG["emotions"], CFG["emotion_names"]


def results() -> pd.DataFrame:
    rows = [
        {"text": "que raiva!", "anger": 3},
        {"text": "irritante", "anger": 1},
        {"text": "que bom", "joy": 2},
        {"text": "reunião às 10h"},
    ]
    return pd.DataFrame([{**dict.fromkeys(EMOTIONS, 0), "valid": True, **r} for r in rows])


def test_split_lines_and_upload() -> None:
    assert split_lines("a\n\n b \n", 10) == ["a", "b"]
    assert parse_upload("c.csv", "text,outra\nolá,1\nadeus,2\n".encode(), 10) == ["olá", "adeus"]
    assert parse_upload("t.txt", "um\ndois\ntrês\n".encode(), 2) == ["um", "dois"]   # respeita o limite


def test_analyze_texts_marks_invalid_answers() -> None:
    answers = {"bom": {**dict.fromkeys(EMOTIONS, 0), "joy": 2}, "???": None}

    df = analyze_texts(list(answers), CFG, ask=answers.get)

    assert df["valid"].tolist() == [True, False]
    assert df.loc[0, "joy"] == 2 and df.loc[1, EMOTIONS].sum() == 0


def test_dominant_emotion() -> None:
    row = pd.Series({**dict.fromkeys(EMOTIONS, 0), "fear": 1, "sadness": 2})
    assert dominant(row, EMOTIONS) == "sadness"
    assert dominant(pd.Series(dict.fromkeys(EMOTIONS, 0)), EMOTIONS) is None


def test_summary_numbers() -> None:
    s = summarize(results(), EMOTIONS)

    assert s["n"] == 4 and s["with_emotion"] == 0.75
    assert s["dominant"] == "anger" and s["dominant_share"] == 0.5
    assert s["mean_intensity"] == 2.0
    assert s["per_emotion"]["anger"] == {"share": 0.5, "mean_intensity": 2.0, "levels": {1: 1, 2: 0, 3: 1}}


def test_top_examples_are_the_most_intense() -> None:
    assert top_examples(results(), "anger", 1) == [("que raiva!", 3)]


def test_chart_tables() -> None:
    df = results()

    shares = level_shares(df, EMOTIONS, NAMES).set_index(["emoção", "nível"])["textos"]
    assert shares[("raiva", 3)] == 25.0 and shares[("raiva", 2)] == 0.0

    counts = dominant_counts(df, EMOTIONS, NAMES).set_index("emoção")["textos"]
    assert counts["raiva"] == 2 and counts["sem emoção"] == 1

    co = co_occurrence(df, EMOTIONS, NAMES).set_index(["emoção", "também tem"])["%"]
    assert co[("raiva", "raiva")] == 100.0 and co[("raiva", "alegria")] == 0.0

    both = compare_presence({"A": df, "B": df[["anger"]]}, EMOTIONS, NAMES)
    assert len(both) == len(EMOTIONS) + 1   # a fonte B só tem raiva


def test_polarity_magnitude_and_nss() -> None:
    from analysis import magnitude, net_sentiment_score, polarity, with_polarity

    def row(**values: int) -> pd.Series:
        return pd.Series({**dict.fromkeys(EMOTIONS, 0), **values})

    assert polarity(row(joy=2)) == "positivo"
    assert polarity(row(joy=1, sadness=3)) == "negativo"
    assert polarity(row(joy=2, anger=2)) == "misto"
    assert polarity(row(surprise=3)) == "neutro"        # a surpresa não conta para a polaridade
    assert magnitude(row(fear=1, surprise=3), EMOTIONS) == 3

    pols = with_polarity(results(), EMOTIONS)["polaridade"]
    assert pols.tolist() == ["negativo", "negativo", "positivo", "neutro"]
    assert net_sentiment_score(pols) == -25.0          # 25% positivos − 50% negativos


def test_every_page_loads_without_errors() -> None:
    # Só carrega as páginas (sem carregar modelos nem pedir nada ao LLM)
    for page in ["dados", "texto", "lote", "avaliacao"]:
        at = AppTest.from_file(str(ROOT / "app_pages" / f"{page}.py"), default_timeout=60).run()
        assert not at.exception, f"{page}: {at.exception}"
