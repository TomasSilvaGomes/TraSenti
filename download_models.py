"""Descarregar o XLM-EMO para models/ e confirmar que o LLM está no Ollama.

Uso:
    uv run python download_models.py
Depois disto (e do prepare_data.py) o projeto funciona sem Internet.
"""

import logging
import shutil
import subprocess

from huggingface_hub import snapshot_download

from common import load_config, path_of, quiet_transformers, setup_logging
from encoder import EmotionEncoder

logger = logging.getLogger(__name__)

# Só os ficheiros que o PyTorch precisa
NEEDED_FILES = ["config.json", "pytorch_model.bin", "model.safetensors", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"]


def check_ollama(model_name: str) -> None:
    """Confirma que o Ollama está instalado e que o LLM já foi descarregado."""
    if shutil.which("ollama") is None:
        logger.warning("Ollama não encontrado. Instala-o em https://ollama.com")
        return
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.warning("O Ollama não respondeu. Está a correr? (abre a app Ollama ou: ollama serve)")
        return
    installed = {line.split()[0] for line in result.stdout.splitlines()[1:] if line.strip()}
    if model_name in installed:
        logger.info("OK LLM %s já está no Ollama", model_name)
    else:
        logger.warning("Falta o LLM %s. Para o descarregar: ollama pull %s", model_name, model_name)


def main() -> None:
    setup_logging()
    quiet_transformers()
    cfg = load_config()
    spec = cfg["encoder"]
    dest = path_of(cfg, "models") / spec["folder"]

    logger.info("A descarregar %s (versão %s)", spec["repo"], spec["revision"][:8])
    snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=dest,
                      allow_patterns=NEEDED_FILES)

    # Carrega só a partir do disco e testa com uma frase
    encoder = EmotionEncoder.load(dest)
    probs = encoder.predict_proba(["Estou tão feliz com esta notícia!"]).iloc[0]
    logger.info("OK %s · %s · %s · emoções %s · teste: %s (%.2f)", spec["folder"], encoder.device,
                f"{sum(p.numel() for p in encoder.model.parameters()) / 1e6:.0f}M parâmetros",
                encoder.labels, probs.idxmax(), probs.max())
    check_ollama(cfg["llm"]["ollama_model"])


if __name__ == "__main__":
    main()
