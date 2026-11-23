"""Experiência 01: baseline clássica, TF-IDF + regressão logística.

Uso:
    uv run python -m experiments.01_baseline.run

Para cada regime (br, mz, br_mz):
    1. treina um modelo por cada valor de C (config: baseline.C_grid)
    2. escolhe o C com melhor macro-F1 na validação do regime
    3. avalia esse modelo nos conjuntos de teste (mz e br)
Guarda metrics.json e predictions.csv nesta pasta.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from common import load_config, load_source, path_of, regime_data, setup_logging, split_of
from evaluate import compute_scores, save_results, summary_table

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent


def build_model(C: float, cfg: dict[str, Any]) -> Pipeline:
    """TF-IDF de palavras + TF-IDF de pedaços de letras, seguido de regressão logística.

    Os pedaços de letras (2 a 5 caracteres) apanham erros de escrita, gírias e
    variações de palavras ("lindoooo", "obg"), comuns em tweets.
    """
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                  sublinear_tf=True, lowercase=True)),
    ])
    classifier = LogisticRegression(
        C=C,
        class_weight=cfg["baseline"]["class_weight"],
        max_iter=cfg["baseline"]["max_iter"],
        random_state=cfg["seed"],
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def select_model(train: pd.DataFrame, validation: pd.DataFrame,
                 cfg: dict[str, Any]) -> tuple[Pipeline, float, dict[float, float]]:
    """Treina um modelo por cada C e fica com o que tem melhor macro-F1 na validação."""
    best_model, best_C, val_scores = None, None, {}
    for C in cfg["baseline"]["C_grid"]:
        model = build_model(C, cfg).fit(train["text"], train["label"])
        score = compute_scores(validation["label"], model.predict(validation["text"]),
                               cfg["labels"])["macro_f1"]
        val_scores[C] = round(score, 4)
        if best_C is None or score > val_scores[best_C]:
            best_model, best_C = model, C
    return best_model, best_C, val_scores


def main() -> None:
    setup_logging()
    cfg = load_config()
    data_dir = path_of(cfg, "data")
    tests = {name: split_of(load_source(data_dir, name), "test") for name in cfg["test_sets"]}

    records, predictions = [], []
    for regime_name, regime in cfg["regimes"].items():
        train, validation = regime_data(data_dir, regime)
        model, best_C, val_scores = select_model(train, validation, cfg)
        logger.info("%s · %d tweets de treino · F1 na validação por C: %s · escolhido C=%s",
                    regime_name, len(train), val_scores, best_C)

        for test_name, test in tests.items():
            pred = model.predict(test["text"])
            records.append({
                "experiment": "01_baseline",
                "regime": regime_name,
                "test_set": test_name,
                "hyperparameters": {"C": best_C},
                "validation_macro_f1": val_scores[best_C],
                **compute_scores(test["label"], pred, cfg["labels"]),
            })
            predictions.append(pd.DataFrame({
                "regime": regime_name, "test_set": test_name,
                "id": test["id"], "label": test["label"], "pred": pred,
            }))

    save_results(HERE, records, pd.concat(predictions, ignore_index=True))
    logger.info("\nResultados no teste:\n%s", summary_table(records))


if __name__ == "__main__":
    main()
