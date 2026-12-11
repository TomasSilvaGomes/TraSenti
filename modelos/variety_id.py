"""PtVId: diz se um texto está em português de Portugal (PT-PT) ou do Brasil (PT-BR).

É um BERT-large português afinado para identificar a variedade (Sousa et al., AAAI 2025).
Aqui só se usa para prever (inferência), para confirmar que a adaptação ficou em PT-PT.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nucleo.common import best_device


@dataclass
class VarietyIdentifier:
    tokenizer: Any
    model: Any
    device: torch.device
    batch_size: int = 32
    max_length: int = 256

    @classmethod
    def load(cls, model_dir: Path, batch_size: int = 32, max_length: int = 256,
             device: torch.device | None = None) -> "VarietyIdentifier":
        """Carrega do disco. Sem `device`, usa a GPU se houver (best_device)."""
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Não encontrei o PtVId em {model_dir}. Corre primeiro: uv run python -m modelos.download_models")
        device = device or best_device()
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        return cls(tokenizer, model.to(device).eval(), device, batch_size, max_length)

    @torch.no_grad()
    def predict(self, texts: list[str]) -> pd.DataFrame:
        """Uma linha por texto: "variedade" (PT-PT ou PT-BR) e "p_pt" (probabilidade de PT-PT)."""
        labels = self.model.config.id2label
        pt_index = next(i for i, name in labels.items() if name == "PT-PT")
        probs = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(texts[start:start + self.batch_size], truncation=True,
                                   max_length=self.max_length, padding=True,
                                   return_tensors="pt").to(self.device)
            probs.extend(torch.softmax(self.model(**batch).logits, dim=-1)[:, pt_index].cpu().tolist())
        p_pt = pd.Series(probs, dtype=float)
        return pd.DataFrame({"variedade": p_pt.map(lambda p: "PT-PT" if p >= 0.5 else "PT-BR"), "p_pt": p_pt})
