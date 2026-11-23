"""Experiência 04: curva de aprendizagem — quantos tweets de Moçambique são precisos?

Uso:
    uv run python -m experiments.04_learning_curve.run           # experiência completa
    uv run python -m experiments.04_learning_curve.run --smoke   # ensaio rápido, não grava nada

Para cada fração do treino MZ (config: learning_curve.fractions) e cada semente:
    - tira uma amostra estratificada (mantém a proporção das classes)
    - treina a baseline (TF-IDF) e o encoder com essa amostra
    - avalia no teste MZ
Guarda metrics.json nesta pasta (sem previsões, para não ocupar espaço).
"""

import argparse
import copy
import importlib
import logging
import time
from pathlib import Path

import pandas as pd

from common import (
    best_device,
    load_config,
    load_source,
    path_of,
    quiet_transformers,
    setup_logging,
    split_of,
)
from evaluate import compute_scores, save_results, summary_table

# As pastas começam por um número, por isso os imports são feitos assim
baseline = importlib.import_module("experiments.01_baseline.run")
encoder = importlib.import_module("experiments.02_encoder.run")

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent


def stratified_fraction(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Amostra uma fração de cada classe, para manter as proporções do treino completo."""
    if fraction >= 1.0:
        return df.reset_index(drop=True)
    return (df.groupby("label", group_keys=False)
              .sample(frac=fraction, random_state=seed)
              .reset_index(drop=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Curva de aprendizagem no regime mz.")
    parser.add_argument("--smoke", action="store_true",
                        help="ensaio rápido: 1 fração, 1 semente, 1 época, não grava nada")
    args = parser.parse_args()

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    fractions = cfg["learning_curve"]["fractions"]
    if args.smoke:
        cfg = copy.deepcopy(cfg)
        cfg["encoder"].update(epochs=1, seeds=cfg["encoder"]["seeds"][:1])
        fractions = [0.05]

    data_dir = path_of(cfg, "data")
    device = best_device()
    labels = cfg["labels"]
    mz = load_source(data_dir, "mz")
    train_full, validation = split_of(mz, "train"), split_of(mz, "validation")
    test_name = cfg["learning_curve"]["test_set"]
    test = split_of(load_source(data_dir, test_name), "test")
    if args.smoke:
        validation = validation.sample(100, random_state=0)
        test = test.sample(100, random_state=0)
    model_name = cfg["encoder"]["models"][0]
    model_dir = path_of(cfg, "models") / model_name

    records = []
    for fraction in fractions:
        for seed in cfg["encoder"]["seeds"]:
            train = stratified_fraction(train_full, fraction, seed)
            regime = f"mz_{round(fraction * 100)}pct"
            common_fields = {"experiment": "04_learning_curve", "regime": regime,
                             "fraction": fraction, "n_train": len(train),
                             "test_set": test_name, "seed": seed}

            # Baseline (rápida)
            model, best_C, _ = baseline.select_model(train, validation, cfg)
            records.append({**common_fields, "approach": "baseline", "hyperparameters": {"C": best_C},
                            **compute_scores(test["label"], model.predict(test["text"]), labels)})

            # Encoder
            start = time.perf_counter()
            model, tokenizer, best_epoch, _ = encoder.train_one(
                train, validation, seed, cfg, model_dir, device
            )
            loader = encoder.make_loader(test, tokenizer, labels, cfg["encoder"]["max_length"],
                                         cfg["encoder"]["batch_size"] * 2, shuffle=False)
            pred = encoder.predict(model, loader, device, labels)
            records.append({**common_fields, "approach": model_name,
                            "hyperparameters": {"best_epoch": best_epoch},
                            **compute_scores(test["label"], pred, labels)})
            logger.info("%s · semente %d · %d tweets · baseline %.3f · encoder %.3f · %.0f s",
                        regime, seed, len(train), records[-2]["macro_f1"],
                        records[-1]["macro_f1"], time.perf_counter() - start)
            del model
            encoder.free_memory(device)

    logger.info("\nMacro-F1 no teste %s:\n%s", test_name, summary_table(records))
    if args.smoke:
        logger.info("Ensaio rápido: resultados não gravados.")
        return
    save_results(HERE, records)


if __name__ == "__main__":
    main()
