"""Peças partilhadas por todos os scripts: configuração, caminhos e dispositivo."""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

# Pasta do projeto = a pasta onde está este ficheiro
ROOT = Path(__file__).resolve().parent


def load_config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Lê o config.yaml e devolve um dicionário."""
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(cfg: dict[str, Any], key: str) -> Path:
    """Caminho absoluto de uma pasta da configuração (data, models, results). Cria-a se faltar."""
    folder = ROOT / cfg["paths"][key]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_source(data_dir: Path, source: str) -> pd.DataFrame:
    """Lê data/<fonte>.csv. A coluna "id" é a linha no ficheiro: serve para ligar previsões ao tweet."""
    # keep_default_na=False: um tweet que diga só "NA" continua a ser texto
    df = pd.read_csv(data_dir / f"{source}.csv", keep_default_na=False)
    return df.rename_axis("id").reset_index()


def split_of(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Só as linhas de uma partição (train, validation ou test)."""
    return df[df["split"] == split].reset_index(drop=True)


def regime_data(data_dir: Path, regime: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve (treino, validação) de um regime, por ex. {train: [br, mz], validation: mz}."""
    train = pd.concat(
        [split_of(load_source(data_dir, s), "train") for s in regime["train"]], ignore_index=True
    )
    validation = split_of(load_source(data_dir, regime["validation"]), "validation")
    return train, validation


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
    logging.getLogger("httpx").setLevel(logging.WARNING)  # esconde os pedidos HTTP um a um


def quiet_transformers() -> None:
    """Esconde as barras de progresso e o relatório de pesos do transformers.

    O aviso da "cabeça" nova de classificação é esperado: é ela que se treina.
    """
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
