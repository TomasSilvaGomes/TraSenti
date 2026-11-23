"""Descarregar os tweets, limpá-los e guardá-los em data/.

Uso:
    uv run python prepare_data.py           # só descarrega o que ainda não existe
    uv run python prepare_data.py --force   # volta a descarregar tudo

Resultado: data/mz.csv e data/br.csv, com as colunas text, label, split.
"""

import argparse
import io
import json
import logging
import re
import urllib.request

import pandas as pd

from common import load_config, path_of, setup_logging

logger = logging.getLogger(__name__)

LABELS = ("negative", "neutral", "positive")

# Na cardiffnlp as etiquetas vêm como números
BR_LABEL_MAP = {"0": "negative", "1": "neutral", "2": "positive"}

# Padrões para a limpeza do texto
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
SPACES_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Limpa um tweet sem lhe tirar o sentimento.

    - links -> "http"    (assim fazia o pré-treino do XLM-R Twitter)
    - @alguem -> "@user" (esconde nomes de utilizador)
    - espaços repetidos -> um só espaço
    Emojis, pontuação e maiúsculas ficam: ajudam a perceber o sentimento.
    """
    text = URL_RE.sub("http", text)
    text = MENTION_RE.sub("@user", text)
    return SPACES_RE.sub(" ", text).strip()


def check_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Garante que só aparecem as três etiquetas esperadas."""
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Etiquetas desconhecidas: {sorted(unknown)}")
    return df


def parse_tsv(content: str) -> pd.DataFrame:
    """Lê o formato do AfriSenti: TSV com as colunas tweet e label."""
    # quoting=3 desliga o tratamento de aspas: há tweets com aspas soltas
    df = pd.read_csv(io.StringIO(content), sep="\t", quoting=3, dtype=str, keep_default_na=False)
    df = df.rename(columns={"tweet": "text"})[["text", "label"]]
    df["label"] = df["label"].str.strip()
    return check_labels(df)


def parse_jsonl(content: str) -> pd.DataFrame:
    """Lê o formato da cardiffnlp: uma linha JSON por tweet, etiqueta como número."""
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    df = pd.DataFrame(
        {
            "text": [r["text"] for r in rows],
            "label": [BR_LABEL_MAP.get(str(r["label"]), str(r["label"])) for r in rows],
        }
    )
    return check_labels(df)


PARSERS = {"tsv": parse_tsv, "jsonl": parse_jsonl}


def download_text(url: str) -> str:
    """Descarrega um ficheiro de texto (só aceita ligações https)."""
    if not url.startswith("https://"):
        raise ValueError(f"Só aceito ligações https: {url}")
    logger.info("A descarregar %s", url)
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def build_source(spec: dict) -> pd.DataFrame:
    """Junta as três partições (train/validation/test) de uma fonte numa só tabela."""
    parse = PARSERS[spec["format"]]
    parts = []
    for split, file_stem in spec["files"].items():
        part = parse(download_text(spec["url_template"].format(file=file_stem)))
        part["split"] = split
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)
    df["text"] = df["text"].map(normalize_text)

    # Tweets que ficaram vazios depois da limpeza não servem para nada
    empty = df["text"].eq("")
    if empty.any():
        logger.warning("Removidos %d tweets vazios", int(empty.sum()))
    return df[~empty].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarrega e limpa os tweets.")
    parser.add_argument("--force", action="store_true", help="volta a descarregar tudo")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()
    data_dir = path_of(cfg, "data")

    for name, spec in cfg["datasets"].items():
        out = data_dir / f"{name}.csv"
        if out.exists() and not args.force:
            logger.info("%s já existe, não descarrego (usa --force para repetir)", out.name)
            continue
        df = build_source(spec)
        df.to_csv(out, index=False)
        logger.info("%s guardado · %s", out.name, df.groupby("split").size().to_dict())


if __name__ == "__main__":
    main()
