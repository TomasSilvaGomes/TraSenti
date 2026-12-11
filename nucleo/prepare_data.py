"""Descarregar o BRIGHTER do Brasil (intensidades 0–3), limpar e guardar em data/.

Uso:
    uv run python -m nucleo.prepare_data           # só descarrega o que ainda não existe
    uv run python -m nucleo.prepare_data --force   # volta a descarregar tudo

Resultado: data/br.csv, com as colunas id, split, text e uma por emoção (intensidade 0–3).
"""

import argparse
import logging
import re

import pandas as pd
from huggingface_hub import hf_hub_download

from nucleo.common import load_config, path_of, setup_logging

logger = logging.getLogger(__name__)

# Padrões para a limpeza do texto
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
SPACES_RE = re.compile(r"\s+")
REPEATS_RE = re.compile(r"([^\W\d_])\1{3,}")   # uma letra repetida 4+ vezes (não mexe em números)


def normalize_text(text: str) -> str:
    """Limpa um texto sem lhe tirar a emoção.

    - links -> "http"    (convenção do pré-treino do XLM-R de Twitter)
    - @alguem -> "@user" (esconde nomes de utilizador)
    - espaços repetidos -> um só espaço
    Emojis, pontuação e maiúsculas ficam: ajudam a perceber a emoção.
    """
    text = URL_RE.sub("http", str(text))
    text = MENTION_RE.sub("@user", text)
    return SPACES_RE.sub(" ", text).strip()


def squeeze_repeats(text: str) -> str:
    """Letras repetidas mais de 3 vezes ficam só 3: "kkkkkkkk" -> "kkk", "nãooooo" -> "nãooo".

    A emoção não muda, e os LLM entram em ciclo a copiar repetições longas (o Ollama corta a
    resposta com o erro "token repeat limit reached").
    """
    return REPEATS_RE.sub(lambda m: m.group(1) * 3, text)


def clean_text(text: str) -> str:
    """A limpeza dos textos do BRIGHTER: normalize_text e squeeze_repeats."""
    return squeeze_repeats(normalize_text(text))


def to_table(raw: pd.DataFrame, split: str, emotions: list[str]) -> pd.DataFrame:
    """Passa uma partição do BRIGHTER ao formato do projeto e verifica os valores."""
    missing = set(emotions) - set(raw.columns)
    if missing:
        raise ValueError(f"Faltam colunas de emoções: {sorted(missing)}")
    df = raw[["id", "text", *emotions]].copy()
    df.insert(1, "split", split)
    df["text"] = df["text"].map(clean_text)
    df[emotions] = df[emotions].astype(int)
    if not df[emotions].isin([0, 1, 2, 3]).all().all():
        raise ValueError("Há intensidades fora de 0–3")
    return df[df["text"] != ""].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarrega e limpa o BRIGHTER.")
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
        parts = []
        for split in cfg["splits"]:
            path = hf_hub_download(spec["repo"], f"{spec['folder']}/{split}-00000-of-00001.parquet",
                                   repo_type="dataset", revision=spec["revision"])
            parts.append(to_table(pd.read_parquet(path), split, cfg["emotions"]))
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(out, index=False)
        logger.info("%s guardado · %s", out.name, df.groupby("split").size().to_dict())


if __name__ == "__main__":
    main()
