"""Experiência 00: análise exploratória dos dados (EDA).

Uso:
    uv run python -m experiments.00_eda.run

Mostra no ecrã e guarda nesta pasta:
    - classes_<fonte>.csv       quantos tweets há de cada classe, por partição
    - comprimentos_<fonte>.csv  comprimento dos tweets em palavras
e no ecrã os tweets repetidos (dentro de cada fonte e entre fontes).
"""

import logging
from pathlib import Path

import pandas as pd

from common import load_config, load_source, path_of, setup_logging

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
SPLITS = ["train", "validation", "test"]


def label_distribution(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Contagem e percentagem de cada classe, por partição."""
    counts = pd.crosstab(df["split"], df["label"]).reindex(index=SPLITS, columns=labels, fill_value=0)
    percent = counts.div(counts.sum(axis=1), axis=0).mul(100).round(1)
    return pd.concat([counts, percent.add_suffix(" %")], axis=1)


def length_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Comprimento dos tweets em palavras (média, mediana, máximo), por partição."""
    words = df["text"].str.split().str.len()
    return words.groupby(df["split"]).agg(["mean", "median", "max"]).reindex(SPLITS).round(1)


def duplicates_report(df: pd.DataFrame) -> dict[str, int]:
    """Conta tweets repetidos. Repetidos entre treino e teste inflacionariam os resultados."""
    texts = {split: set(df.loc[df["split"] == split, "text"]) for split in SPLITS}
    return {
        "repetidos": int(df["text"].duplicated().sum()),
        "treino ∩ teste": len(texts["train"] & texts["test"]),
        "treino ∩ validação": len(texts["train"] & texts["validation"]),
        "mesmo texto, etiquetas diferentes": int(df.groupby("text")["label"].nunique().gt(1).sum()),
    }


def main() -> None:
    setup_logging()
    pd.set_option("display.width", 140)
    cfg = load_config()
    data_dir = path_of(cfg, "data")
    frames = {name: load_source(data_dir, name) for name in cfg["datasets"]}

    for name, df in frames.items():
        dist = label_distribution(df, cfg["labels"])
        lengths = length_stats(df)
        dist.to_csv(HERE / f"classes_{name}.csv")
        lengths.to_csv(HERE / f"comprimentos_{name}.csv")

        logger.info("\n=== %s ===\nClasses por partição:\n%s", name.upper(), dist)
        logger.info("Comprimento (palavras):\n%s", lengths)
        logger.info("Repetidos: %s", duplicates_report(df))

    # Tweets iguais nas duas fontes contaminariam a experiência de transferência
    overlap = set(frames["mz"]["text"]) & set(frames["br"]["text"])
    logger.info("\nTweets iguais entre MZ e BR: %d", len(overlap))


if __name__ == "__main__":
    main()
