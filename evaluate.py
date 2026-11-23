"""Métricas e gravação de resultados, iguais para todas as experiências.

Cada experiência guarda na sua pasta:
    metrics.json      uma entrada por corrida e conjunto de teste, com todas as métricas
    predictions.csv   previsão de cada tweet (o "id" liga ao tweet em data/<test_set>.csv,
                      sem repetir o texto)
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# Colunas que identificam uma configuração (as que existirem nos resultados)
GROUP_KEYS = ("experiment", "model", "approach", "regime")


def compute_scores(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> dict[str, Any]:
    """Calcula as métricas usadas no relatório.

    - macro_f1:    média simples do F1 das três classes (métrica principal)
    - weighted_f1: média pesada pelo nº de tweets de cada classe (métrica oficial da SemEval)
    - accuracy:    percentagem de acertos
    - f1_per_class e confusion (linha = verdadeiro, coluna = previsto)
    Previsões fora das etiquetas (por ex. "invalid" no LLM) contam como erro.
    """
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_per_class": {label: float(f) for label, f in zip(labels, per_class)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_results(folder: Path, records: list[dict[str, Any]],
                 predictions: pd.DataFrame | None = None) -> None:
    """Grava metrics.json (e predictions.csv, se houver) na pasta da experiência."""
    (folder / "metrics.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    if predictions is not None:
        predictions.to_csv(folder / "predictions.csv", index=False)


def summary_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Tabela curta para ver no ecrã: macro-F1 por configuração e conjunto de teste.

    "mean" é a média e "std" o desvio-padrão entre corridas (sementes).
    Com uma só corrida (por ex. a baseline), o desvio fica vazio.
    """
    df = pd.DataFrame(records)
    keys = [k for k in GROUP_KEYS if k in df.columns and k != "experiment"]
    table = df.groupby(keys + ["test_set"])["macro_f1"].agg(["mean", "std"])
    return table.unstack("test_set").round(3)
