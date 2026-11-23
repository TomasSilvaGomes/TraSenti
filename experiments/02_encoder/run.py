"""Experiência 02: fine-tuning de encoders (por defeito, o XLM-R Twitter).

Uso:
    uv run python -m experiments.02_encoder.run           # experiência completa
    uv run python -m experiments.02_encoder.run --smoke   # ensaio rápido, não grava resultados

Para cada encoder (config: encoder.models), regime (br, mz, br_mz) e semente:
    1. treina o modelo durante algumas épocas
    2. no fim de cada época mede o macro-F1 na validação e guarda a melhor época
    3. avalia a melhor época nos conjuntos de teste (mz e br)
Guarda metrics.json e predictions.csv nesta pasta.
Só um modelo treinado é gravado: o melhor (pela validação) do regime da app,
em models/sentimz_best (cada modelo tem ~1 GB).
"""

import argparse
import copy
import logging
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from common import (
    ROOT,
    best_device,
    load_config,
    load_source,
    path_of,
    quiet_transformers,
    regime_data,
    setup_logging,
    split_of,
)
from evaluate import compute_scores, save_results, summary_table

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent


def set_seed(seed: int) -> None:
    """Fixa todas as fontes de aleatoriedade, para a corrida poder ser repetida."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # também fixa a semente da GPU (cuda e mps)


def class_weights(labels: list[str], label_list: list[str], mode: str | None) -> torch.Tensor | None:
    """Pesos por classe para a função de perda ("balanced" = igual ao scikit-learn).

    Uma classe com poucos tweets recebe um peso maior, para o modelo não a ignorar.
    """
    if mode != "balanced":
        return None
    counts = np.array([labels.count(label) for label in label_list], dtype=float)
    counts = np.maximum(counts, 1)  # evita dividir por zero se faltar uma classe
    return torch.tensor(len(labels) / (len(label_list) * counts), dtype=torch.float)


def make_loader(df: pd.DataFrame, tokenizer, labels: list[str], max_length: int,
                batch_size: int, shuffle: bool) -> DataLoader:
    """Transforma os tweets em lotes de números (tokens) que o modelo percebe."""
    label_ids = {label: i for i, label in enumerate(labels)}
    encoded = tokenizer(df["text"].tolist(), truncation=True, max_length=max_length)
    items = [
        {"input_ids": ids, "attention_mask": mask, "labels": label_ids[label]}
        for ids, mask, label in zip(encoded["input_ids"], encoded["attention_mask"], df["label"])
    ]
    # O "collator" acrescenta enchimento (padding) só até ao tweet mais comprido de cada lote
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=DataCollatorWithPadding(tokenizer))


@torch.no_grad()
def predict(model, loader: DataLoader, device: torch.device, labels: list[str]) -> list[str]:
    """Classifica todos os tweets de um DataLoader e devolve as etiquetas previstas."""
    model.eval()
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        preds.extend(model(**batch).logits.argmax(dim=-1).tolist())
    return [labels[i] for i in preds]


def train_one(train: pd.DataFrame, validation: pd.DataFrame, seed: int, cfg: dict[str, Any],
              model_dir: Path, device: torch.device):
    """Treina um modelo e devolve (modelo na melhor época, tokenizer, melhor época, F1 por época)."""
    params, labels = cfg["encoder"], cfg["labels"]
    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=len(labels), local_files_only=True,
        # Os nomes das etiquetas ficam gravados no modelo (a app lê-os daqui)
        id2label=dict(enumerate(labels)), label2id={lb: i for i, lb in enumerate(labels)},
    ).to(device)

    train_loader = make_loader(train, tokenizer, labels, params["max_length"],
                               params["batch_size"], shuffle=True)
    val_loader = make_loader(validation, tokenizer, labels, params["max_length"],
                             params["batch_size"] * 2, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])
    total_steps = len(train_loader) * params["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(params["warmup_ratio"] * total_steps), total_steps
    )
    weights = class_weights(train["label"].tolist(), labels, params["class_weight"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)

    best_state, best_epoch, val_history = None, 0, []
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            targets = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # evita passos exagerados
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        score = compute_scores(validation["label"], predict(model, val_loader, device, labels),
                               labels)["macro_f1"]
        val_history.append(round(score, 4))
        if score > max(val_history[:-1], default=-1):
            # Guarda uma cópia dos pesos desta época (no CPU, para não gastar memória da GPU)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    model.load_state_dict(best_state)
    return model, tokenizer, best_epoch, val_history


def free_memory(device: torch.device) -> None:
    """Liberta a memória da GPU entre corridas."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def save_for_app(model, tokenizer, dest: Path, info: dict[str, Any]) -> None:
    """Grava o modelo treinado para a app (formato normal do Hugging Face)."""
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    (dest / "sentimz_info.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in info.items()), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning dos encoders.")
    parser.add_argument("--smoke", action="store_true",
                        help="ensaio rápido: 200 tweets, 1 época, 1 semente, não grava resultados")
    args = parser.parse_args()

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    if args.smoke:
        cfg = copy.deepcopy(cfg)
        cfg["encoder"].update(epochs=1, seeds=cfg["encoder"]["seeds"][:1],
                              models=cfg["encoder"]["models"][:1])

    data_dir = path_of(cfg, "data")
    device = best_device()
    labels = cfg["labels"]
    tests = {name: split_of(load_source(data_dir, name), "test") for name in cfg["test_sets"]}
    if args.smoke:
        # Amostras ao acaso: os ficheiros não estão baralhados (os neutros vêm no fim)
        tests = {name: t.sample(100, random_state=0) for name, t in tests.items()}

    # O modelo da app vai para uma pasta temporária no ensaio, para não estragar o verdadeiro
    smoke_dir = tempfile.TemporaryDirectory() if args.smoke else None
    app_dir = Path(smoke_dir.name) if smoke_dir else ROOT / cfg["app"]["model_dir"]
    app_best_f1 = -1.0
    logger.info("Dispositivo: %s", device)

    records, predictions = [], []
    for model_name in cfg["encoder"]["models"]:
        model_dir = path_of(cfg, "models") / model_name
        for regime_name, regime in cfg["regimes"].items():
            train, validation = regime_data(data_dir, regime)
            if args.smoke:
                train = train.sample(200, random_state=0)
                validation = validation.sample(100, random_state=0)

            for seed in cfg["encoder"]["seeds"]:
                start = time.perf_counter()
                model, tokenizer, best_epoch, val_history = train_one(
                    train, validation, seed, cfg, model_dir, device
                )
                val_f1 = val_history[best_epoch - 1]
                logger.info("%s · %s · semente %d · F1 validação por época %s · melhor %d · %.0f s",
                            model_name, regime_name, seed, val_history, best_epoch,
                            time.perf_counter() - start)

                for test_name, test in tests.items():
                    loader = make_loader(test, tokenizer, labels, cfg["encoder"]["max_length"],
                                         cfg["encoder"]["batch_size"] * 2, shuffle=False)
                    pred = predict(model, loader, device, labels)
                    records.append({
                        "experiment": "02_encoder",
                        "model": model_name,
                        "regime": regime_name,
                        "test_set": test_name,
                        "seed": seed,
                        "hyperparameters": {"best_epoch": best_epoch, **cfg["encoder"]},
                        "validation_macro_f1": val_f1,
                        **compute_scores(test["label"], pred, labels),
                    })
                    predictions.append(pd.DataFrame({
                        "model": model_name, "regime": regime_name, "test_set": test_name,
                        "seed": seed, "id": test["id"], "label": test["label"], "pred": pred,
                    }))

                # A app usa o melhor modelo do regime escolhido, decidido pela VALIDAÇÃO
                is_app_model = model_name == cfg["encoder"]["models"][0]
                if is_app_model and regime_name == cfg["app"]["regime"] and val_f1 > app_best_f1:
                    app_best_f1 = val_f1
                    save_for_app(model, tokenizer, app_dir, {
                        "model": model_name, "regime": regime_name, "seed": seed,
                        "best_epoch": best_epoch, "validation_macro_f1": val_f1,
                    })
                    logger.info("Modelo da app atualizado (F1 validação %.4f)", val_f1)

                del model
                free_memory(device)

    logger.info("\nResultados no teste (média e desvio entre sementes):\n%s", summary_table(records))
    if args.smoke:
        # Confirma que o modelo gravado para a app volta a carregar
        AutoModelForSequenceClassification.from_pretrained(app_dir, local_files_only=True)
        smoke_dir.cleanup()
        logger.info("Ensaio rápido: modelo da app grava e carrega bem. Resultados não gravados.")
        return
    save_results(HERE, records, pd.concat(predictions, ignore_index=True))


if __name__ == "__main__":
    main()
