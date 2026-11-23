"""Testes das métricas comuns a todas as experiências."""

import json

import pandas as pd
import pytest

from evaluate import compute_scores, save_results

LABELS = ["negative", "neutral", "positive"]


def test_perfect_predictions_score_one() -> None:
    y = ["negative", "neutral", "positive", "neutral"]

    scores = compute_scores(y, y, LABELS)

    assert scores["macro_f1"] == 1.0
    assert scores["weighted_f1"] == 1.0
    assert scores["accuracy"] == 1.0


def test_always_neutral_has_high_accuracy_but_low_macro_f1() -> None:
    # É por isto que a métrica principal é o macro-F1: dizer sempre "neutro"
    # acerta muito quando há muitos neutros, mas falha nas outras classes.
    y_true = ["neutral"] * 8 + ["negative", "positive"]
    y_pred = ["neutral"] * 10

    scores = compute_scores(y_true, y_pred, LABELS)

    assert scores["accuracy"] == pytest.approx(0.8)
    # F1 do neutro = 2·0.8·1/(0.8+1) ≈ 0.889; negativo e positivo = 0
    assert scores["macro_f1"] == pytest.approx(0.889 / 3, abs=1e-3)
    assert scores["f1_per_class"] == pytest.approx(
        {"negative": 0.0, "neutral": 0.889, "positive": 0.0}, abs=1e-3
    )


def test_confusion_rows_are_true_labels_and_columns_are_predictions() -> None:
    scores = compute_scores(["negative", "positive"], ["positive", "positive"], LABELS)

    # Linha = etiqueta verdadeira, coluna = previsão (pela ordem de LABELS)
    assert scores["confusion"] == [[0, 0, 1], [0, 0, 0], [0, 0, 1]]


def test_save_results_writes_metrics_and_predictions(tmp_path) -> None:
    records = [{"regime": "mz", "test_set": "mz", "macro_f1": 0.5}]
    predictions = pd.DataFrame({"regime": ["mz"], "test_set": ["mz"], "id": [0],
                                "label": ["neutral"], "pred": ["neutral"]})

    save_results(tmp_path, records, predictions)

    assert json.loads((tmp_path / "metrics.json").read_text()) == records
    assert pd.read_csv(tmp_path / "predictions.csv").shape == (1, 5)
