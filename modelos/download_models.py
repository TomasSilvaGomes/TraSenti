"""Descarregar o XLM-EMO e o PtVId para modelos/pesos/ e confirmar que os LLM estão no Ollama.

Uso:
    uv run python -m modelos.download_models
Depois disto (e do nucleo/prepare_data.py) a experiência funciona sem Internet.
"""

import logging
import shutil
import subprocess

from huggingface_hub import snapshot_download

from modelos.encoder import EmotionEncoder
from modelos.variety_id import VarietyIdentifier
from nucleo.common import load_config, path_of, quiet_transformers, setup_logging

logger = logging.getLogger(__name__)

# Só os ficheiros que o PyTorch precisa (XLM-R usa sentencepiece; BERT usa vocab.txt)
NEEDED_FILES = ["config.json", "pytorch_model.bin", "model.safetensors", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model", "vocab.txt"]


def check_ollama(models: list[str]) -> None:
    """Confirma que o Ollama está instalado e que os LLM já foram descarregados."""
    if shutil.which("ollama") is None:
        logger.warning("Ollama não encontrado. Instala-o: curl -fsSL https://ollama.com/install.sh | sh")
        return
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.warning("O Ollama não respondeu. Está a correr? (ollama serve)")
        return
    installed = {line.split()[0] for line in result.stdout.splitlines()[1:] if line.strip()}
    for model in models:
        if model in installed:
            logger.info("OK LLM %s já está no Ollama", model)
        else:
            logger.warning("Falta o LLM %s. Para o descarregar: ollama pull %s", model, model)


def download(spec: dict, models_dir) -> None:
    dest = models_dir / spec["folder"]
    logger.info("A descarregar %s (versão %s)", spec["repo"], spec["revision"][:8])
    snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=dest,
                      allow_patterns=NEEDED_FILES)


def main() -> None:
    setup_logging()
    quiet_transformers()
    cfg = load_config()
    models_dir = path_of(cfg, "models")

    download(cfg["encoder"], models_dir)
    encoder = EmotionEncoder.load(models_dir / cfg["encoder"]["folder"])
    probs = encoder.predict_proba(["Estou tão feliz com esta notícia!"]).iloc[0]
    logger.info("OK XLM-EMO · %s · teste: %s (%.2f)", encoder.device, probs.idxmax(), probs.max())

    download(cfg["variety_id"], models_dir)
    vid = VarietyIdentifier.load(models_dir / cfg["variety_id"]["folder"])
    probe = vid.predict(["Estou a fazer o trabalho, liga-me mais tarde.",
                         "Tô fazendo o trabalho, me liga mais tarde."])
    logger.info("OK PtVId · %s · teste PT-PT: %s · teste PT-BR: %s",
                vid.device, probe.loc[0, "variedade"], probe.loc[1, "variedade"])

    check_ollama(sorted({*cfg["llm"]["models"].values(), cfg["localize"]["model"]}))


if __name__ == "__main__":
    main()
