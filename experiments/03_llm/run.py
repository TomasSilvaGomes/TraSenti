"""Experiência 03: LLM local (Ollama), sem treino.

Uso:
    uv run python -m experiments.03_llm.run           # experiência completa
    uv run python -m experiments.03_llm.run --smoke   # 10 tweets por teste, não grava nada

Dois modos:
    zero_shot   só as instruções
    few_shot    instruções + k exemplos por classe, tirados do treino MZ
A resposta é obrigada a ser JSON com uma das três etiquetas; respostas inválidas
contam como erro e a taxa fica registada.

As respostas vão sendo gravadas em raw_responses.jsonl. Se a corrida for interrompida,
ao voltar a correr continua de onde parou (não repete pedidos já feitos).
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from common import load_config, load_source, path_of, setup_logging, split_of
from evaluate import compute_scores, save_results, summary_table
from llm import build_messages, chat, few_shot_examples, label_schema, parse_label

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
CACHE = HERE / "raw_responses.jsonl"


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    """Lê as respostas já obtidas (uma linha JSON por pedido)."""
    if not path.exists():
        return {}
    entries = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {entry["key"]: entry for entry in entries}


def cache_key(model: str, mode: str, test_set: str, tweet_id: int) -> str:
    """Identifica um pedido. Mudar de modelo invalida as respostas antigas."""
    return f"{model}|{mode}|{test_set}|{tweet_id}"


def classify_all(test: pd.DataFrame, mode: str, test_name: str, examples: list[tuple[str, str]],
                 llm_cfg: dict[str, Any], labels: list[str],
                 cache: dict[str, dict[str, Any]] | None) -> tuple[list[str], list[float]]:
    """Classifica todos os tweets de um teste; devolve (etiquetas, segundos por pedido)."""
    schema = label_schema(labels)
    preds, seconds = [], []
    for i, (tweet_id, text) in enumerate(zip(test["id"], test["text"]), start=1):
        key = cache_key(llm_cfg["ollama_model"], mode, test_name, int(tweet_id))
        if cache is not None and key in cache:
            entry = cache[key]
        else:
            start = time.perf_counter()
            content = chat(build_messages(text, examples), llm_cfg, schema)
            entry = {"key": key, "content": content, "seconds": time.perf_counter() - start}
            if cache is not None:  # grava logo, para poder continuar se parar a meio
                with CACHE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cache[key] = entry
        preds.append(parse_label(entry["content"], labels))
        seconds.append(entry["seconds"])
        if i % 200 == 0:
            logger.info("  %s · %s · %d/%d tweets", mode, test_name, i, len(test))
    return preds, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description="Classificação com o LLM local.")
    parser.add_argument("--smoke", action="store_true",
                        help="ensaio rápido: 10 tweets por teste, não grava nada")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()
    labels = cfg["labels"]
    llm_cfg = {**cfg["llm"], "seed": cfg["seed"]}
    data_dir = path_of(cfg, "data")

    tests = {name: split_of(load_source(data_dir, name), "test") for name in cfg["test_sets"]}
    limit = 10 if args.smoke else cfg["llm"]["max_tweets_per_test"]
    if limit:
        # Amostra ao acaso (os ficheiros não estão baralhados)
        tests = {name: t.sample(min(limit, len(t)), random_state=cfg["seed"]) for name, t in tests.items()}

    mz_train = split_of(load_source(data_dir, "mz"), "train")
    modes = {
        "zero_shot": [],
        "few_shot": few_shot_examples(mz_train, cfg["llm"]["k_per_class"], cfg["seed"]),
    }
    cache = None if args.smoke else load_cache(CACHE)
    logger.info("LLM: %s · %s", llm_cfg["ollama_model"],
                "ensaio (respostas não guardadas)" if cache is None
                else f"{len(cache)} respostas já guardadas")

    records, predictions = [], []
    for mode, examples in modes.items():
        for test_name, test in tests.items():
            preds, seconds = classify_all(test, mode, test_name, examples, llm_cfg, labels, cache)
            invalid_rate = preds.count("invalid") / len(preds)
            records.append({
                "experiment": "03_llm",
                "model": llm_cfg["ollama_model"],
                "regime": mode,
                "test_set": test_name,
                "hyperparameters": {"k_per_class": len(examples) // len(labels),
                                    "temperature": llm_cfg["temperature"]},
                "n_tweets": len(test),
                "invalid_rate": invalid_rate,
                "seconds_per_tweet": sum(seconds) / len(seconds),
                **compute_scores(test["label"], preds, labels),
            })
            predictions.append(pd.DataFrame({
                "model": llm_cfg["ollama_model"], "regime": mode, "test_set": test_name,
                "id": test["id"], "label": test["label"], "pred": preds,
            }))
            logger.info("%s · %s · %d tweets · %.2f s/tweet · respostas inválidas %.1f %%",
                        mode, test_name, len(test), records[-1]["seconds_per_tweet"],
                        100 * invalid_rate)

    logger.info("\nResultados no teste:\n%s", summary_table(records))
    if args.smoke:
        logger.info("Ensaio rápido: resultados não gravados.")
        return
    save_results(HERE, records, pd.concat(predictions, ignore_index=True))


if __name__ == "__main__":
    main()
