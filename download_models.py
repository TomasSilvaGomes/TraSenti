"""Descarregar os modelos para models/ e verificar que funcionam sem Internet.

Uso:
    uv run python download_models.py          # só os modelos do núcleo
    uv run python download_models.py --all    # também os extras (BERTimbau)
"""

import argparse
import json
import logging
import shutil
import subprocess
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import best_device, load_config, path_of, quiet_transformers, setup_logging

logger = logging.getLogger(__name__)

# Só os ficheiros que o PyTorch precisa (ignora as versões TensorFlow e Flax, que pesam GBs)
NEEDED_FILES = [
    "config.json",
    "pytorch_model.bin",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "sentencepiece.bpe.model",
    "vocab.txt",
]


def download_encoder(repo: str, dest: Path) -> str:
    """Descarrega um modelo do Hugging Face e devolve a versão exata (commit) usada."""
    revision = HfApi().model_info(repo).sha  # fixa a versão, para ser reproduzível
    logger.info("A descarregar %s (versão %s)", repo, revision[:8])
    snapshot_download(repo_id=repo, revision=revision, local_dir=dest, allow_patterns=NEEDED_FILES)
    return revision


def check_encoder(model_dir: Path, n_labels: int) -> None:
    """Carrega o modelo só a partir do disco e passa-lhe uma frase de teste."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    # A "cabeça" de classificação (3 saídas) ainda não está treinada: é normal
    # aparecer um aviso a dizer que alguns pesos foram inicializados ao acaso.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=n_labels, local_files_only=True
    )
    device = best_device()
    model.to(device).eval()

    batch = tokenizer(["Eu amo meu país"], return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**batch).logits

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info("OK %s · %.0fM parâmetros · %s · saída %s",
                model_dir.name, n_params, device, tuple(logits.shape))


def check_ollama(model_name: str) -> None:
    """Confirma que o Ollama está instalado e que o LLM já foi descarregado."""
    if shutil.which("ollama") is None:
        logger.warning("Ollama não encontrado. Instala-o em https://ollama.com")
        return
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.warning("O Ollama não respondeu. Está a correr? (ollama serve)")
        return
    installed = {line.split()[0] for line in result.stdout.splitlines()[1:] if line.strip()}
    if model_name in installed:
        logger.info("OK LLM %s já está no Ollama", model_name)
    else:
        logger.warning("Falta o LLM %s. Para o descarregar: ollama pull %s", model_name, model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarrega e verifica os modelos.")
    parser.add_argument("--all", action="store_true", help="inclui os modelos extra")
    args = parser.parse_args()

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    models_dir = path_of(cfg, "models")
    manifest_path = models_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for key, spec in cfg["encoders"].items():
        if not spec["core"] and not args.all:
            logger.info("A saltar %s (extra; usa --all para o incluir)", key)
            continue
        dest = models_dir / key
        manifest[key] = {"repo": spec["repo"], "revision": download_encoder(spec["repo"], dest)}
        check_encoder(dest, n_labels=len(cfg["labels"]))

    # O manifesto regista a versão exata de cada modelo (vai para o relatório)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    check_ollama(cfg["llm"]["ollama_model"])


if __name__ == "__main__":
    main()
