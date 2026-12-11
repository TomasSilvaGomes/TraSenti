"""XLM-EMO: um XLM-R de Twitter já treinado para 4 emoções (raiva, medo, alegria, tristeza).

Não é treinado neste projeto: só se usa para prever (inferência).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nucleo.common import best_device


@dataclass
class EmotionEncoder:
    """O modelo pronto a usar: devolve a probabilidade de cada uma das suas emoções."""

    tokenizer: Any
    model: Any
    device: torch.device
    labels: list[str]
    batch_size: int = 64
    max_length: int = 128

    @classmethod
    def load(cls, model_dir: Path, batch_size: int = 64, max_length: int = 128,
             device: torch.device | None = None) -> "EmotionEncoder":
        """Carrega do disco. Sem `device`, usa a GPU se houver (best_device)."""
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Não encontrei o modelo em {model_dir}. Corre primeiro: uv run python -m modelos.download_models"
            )
        device = device or best_device()
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        return cls(tokenizer, model.to(device).eval(), device, labels, batch_size, max_length)

    @torch.no_grad()
    def predict_proba(self, texts: list[str]) -> pd.DataFrame:
        """Uma linha por texto, uma coluna por emoção do modelo (as probabilidades somam 1)."""
        rows = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(texts[start:start + self.batch_size], truncation=True,
                                   max_length=self.max_length, padding=True,
                                   return_tensors="pt").to(self.device)
            rows.extend(torch.softmax(self.model(**batch).logits, dim=-1).cpu().tolist())
        return pd.DataFrame(rows, columns=self.labels)


def presence_from_probs(probs: pd.DataFrame, emotions: list[str], threshold: float) -> pd.DataFrame:
    """Passa probabilidades a presença (0/1) de cada emoção.

    O XLM-EMO escolhe sempre uma só emoção e não tem a opção "nenhuma". Por isso a
    emoção escolhida só conta como presente se a confiança chegar ao limiar.
    As emoções que o modelo não conhece (nojo, surpresa) ficam sempre a 0.
    """
    best = probs.idxmax(axis=1)
    confident = probs.max(axis=1) >= threshold
    return pd.DataFrame({e: ((best == e) & confident).astype(int) for e in emotions})
