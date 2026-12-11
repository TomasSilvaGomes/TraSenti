"""Testes das métricas da avaliação principal, do limiar do XLM-EMO e das tabelas."""

import math

import pandas as pd
import pytest

from experiencias.evaluate import intensity_confusion, intensity_scores, latex_escape, presence_scores
from experiencias.run import choose_threshold, main_table
from modelos.encoder import presence_from_probs

EMOTIONS = ["anger", "joy"]


def frame(rows: list[list[int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=EMOTIONS)


def test_presence_f1_per_emotion_and_macro() -> None:
    gold = frame([[1, 0], [1, 0], [0, 2], [0, 0]])
    pred = frame([[1, 0], [0, 0], [0, 3], [0, 1]])   # raiva: P=1, R=0.5; alegria: P=0.5, R=1

    scores = presence_scores(gold, pred, EMOTIONS)

    assert scores["per_emotion"]["anger"]["f1"] == pytest.approx(2 / 3)
    assert scores["per_emotion"]["joy"]["f1"] == pytest.approx(2 / 3)
    assert scores["macro_f1"] == pytest.approx(2 / 3)
    assert scores["per_emotion"]["anger"]["support"] == 2


def test_pearson_is_nan_when_prediction_is_constant() -> None:
    gold = frame([[0, 1], [3, 2], [1, 3]])
    pred = frame([[0, 0], [3, 0], [1, 0]])

    scores = intensity_scores(gold, pred, EMOTIONS)

    assert scores["pearson"]["anger"] == pytest.approx(1.0)
    assert math.isnan(scores["pearson"]["joy"])
    assert scores["mean_pearson"] == pytest.approx(1.0)   # a média ignora o NaN


def test_intensity_confusion_counts_all_emotions() -> None:
    matrix = intensity_confusion(frame([[0, 3]]), frame([[1, 3]]), EMOTIONS)

    assert matrix[0][1] == 1 and matrix[3][3] == 1 and sum(map(sum, matrix)) == 2


def test_xlm_emo_presence_uses_threshold() -> None:
    probs = pd.DataFrame({"anger": [0.9, 0.5], "joy": [0.1, 0.5]})

    pred = presence_from_probs(probs, ["anger", "disgust", "joy"], threshold=0.6)

    assert pred.to_dict("list") == {"anger": [1, 0], "disgust": [0, 0], "joy": [0, 0]}


def test_threshold_is_chosen_on_dev() -> None:
    # Só o 1.º texto tem emoção: um limiar alto evita o falso positivo do 2.º
    probs = pd.DataFrame({"anger": [0.95, 0.55], "joy": [0.05, 0.45]})
    gold = frame([[1, 0], [0, 0]])

    best, scores = choose_threshold(probs, gold, EMOTIONS, [0.5, 0.9])

    assert best == 0.9 and scores[0.9] > scores[0.5]


def test_main_table_shows_dash_when_metric_is_missing() -> None:
    records = [{"model": "xlm_emo", "dataset": "br", "presence_4": {"macro_f1": 0.5},
                "polarity": {"accuracy": 0.6}}]

    row = main_table(records).iloc[0]

    assert row["Modelo"] == "XLM-EMO" and row["Macro-F1 (4 emoções)"] == "0.500"
    assert row["Macro-F1 (6 emoções)"] == "—"


def test_accuracy_and_exact_match() -> None:
    gold = frame([[1, 0], [0, 1]])
    pred = frame([[1, 0], [1, 1]])   # 3 de 4 decisões certas; 1 de 2 textos todo certo

    scores = presence_scores(gold, pred, EMOTIONS)

    assert scores["accuracy"] == 0.75 and scores["exact_match"] == 0.5


def test_polarity_scores() -> None:
    from experiencias.evaluate import polarity_scores

    gold = pd.Series(["positivo", "negativo", "neutro", "negativo"])
    pred = pd.Series(["positivo", "negativo", "negativo", "negativo"])

    s = polarity_scores(gold, pred, ["positivo", "negativo", "misto", "neutro"])

    assert s["accuracy"] == 0.75
    assert set(s["f1_per_class"]) == {"positivo", "negativo", "neutro"}   # "misto" não aparece
    assert s["confusion"][3][1] == 1                                       # um neutro previsto como negativo


def test_latex_escape() -> None:
    assert latex_escape("F1 & 50% $\\pm$") == r"F1 \& 50\% $\pm$"
