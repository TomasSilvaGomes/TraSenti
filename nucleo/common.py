"""Peças partilhadas por todos os scripts: configuração, caminhos, dados e dispositivo."""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

# Pasta do projeto = a pasta acima de nucleo/, onde está este ficheiro
ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Lê o config.yaml e devolve um dicionário."""
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(cfg: dict[str, Any], key: str) -> Path:
    """Caminho absoluto de uma pasta da configuração (data, models, results). Cria-a se faltar."""
    folder = ROOT / cfg["paths"][key]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_dataset(cfg: dict[str, Any], name: str, split: str) -> pd.DataFrame:
    """Lê uma partição de data/<nome>.csv (colunas: id, split, text e uma coluna por emoção)."""
    path = path_of(cfg, "data") / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}. Corre primeiro: uv run python -m nucleo.prepare_data")
    # keep_default_na=False: um texto que diga só "NA" continua a ser texto
    df = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in ["id", "split", "text", *cfg["emotions"]] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} é de outra versão (faltam {missing}). "
                         "Corre de novo: uv run python -m nucleo.prepare_data")
    return df[df["split"] == split].reset_index(drop=True)


def best_device() -> torch.device:
    """GPU NVIDIA (cuda), GPU do Mac (mps) ou, se não houver nenhuma, o CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_logging() -> None:
    """Mensagens simples no ecrã, sem o ruído das bibliotecas."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def quiet_transformers() -> None:
    """Esconde as barras de progresso e os avisos do transformers."""
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
