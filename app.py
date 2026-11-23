"""SentiMZ: aplicação local para analisar o sentimento de comentários.

Uso:
    uv run python app.py            # abre a app em http://127.0.0.1:7860
    uv run python app.py --check    # testa o modelo e o LLM sem abrir a app

Usa o modelo gravado pela experiência 02 (models/sentimz_best) e o LLM local
(Ollama) para resumir os temas. Tudo corre nesta máquina: nada sai para a Internet.
"""

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import ROOT, best_device, load_config, quiet_transformers, setup_logging
from llm import build_summary_messages, chat
from prepare_data import normalize_text

logger = logging.getLogger(__name__)

LABEL_NAMES = {"negative": "negativo", "neutral": "neutro", "positive": "positivo"}
MAX_COMMENTS = 5000  # limite por ficheiro, para a app responder depressa


@dataclass
class Classifier:
    """O modelo treinado, pronto a classificar textos."""

    tokenizer: Any
    model: Any
    device: torch.device
    labels: list[str]

    @classmethod
    def load(cls, model_dir: Path) -> "Classifier":
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Não encontrei o modelo em {model_dir}. "
                "Corre primeiro: uv run python -m experiments.02_encoder.run"
            )
        device = best_device()
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        return cls(tokenizer, model.to(device).eval(), device, labels)

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 64) -> pd.DataFrame:
        """Classifica vários textos; devolve texto, sentimento, confiança e probabilidades."""
        rows = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            # A mesma limpeza usada no treino (links -> http, @nome -> @user)
            batch = self.tokenizer([normalize_text(t) for t in chunk], truncation=True,
                                   max_length=128, padding=True, return_tensors="pt").to(self.device)
            probs = torch.softmax(self.model(**batch).logits, dim=-1).cpu()
            for text, p in zip(chunk, probs):
                best = int(p.argmax())
                rows.append({"text": text, "label": self.labels[best],
                             "confidence": float(p[best]),
                             **{f"p_{lb}": float(v) for lb, v in zip(self.labels, p)}})
        return pd.DataFrame(rows)


def read_comments(path: Path) -> list[str]:
    """Lê comentários de um .csv (coluna "text", ou a primeira coluna) ou de um .txt (1 por linha)."""
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        column = "text" if "text" in df.columns else df.columns[0]
        comments = df[column].tolist()
    else:
        comments = path.read_text(encoding="utf-8").splitlines()
    comments = [c.strip() for c in comments if c.strip()]
    return comments[:MAX_COMMENTS]


def distribution(results: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Quantos comentários há de cada sentimento, em número e percentagem."""
    counts = results["label"].value_counts().reindex(labels, fill_value=0)
    return pd.DataFrame({
        "sentimento": [LABEL_NAMES.get(lb, lb) for lb in labels],
        "comentários": counts.to_numpy(),
        "percentagem": (100 * counts / max(len(results), 1)).round(1).to_numpy(),
    })


def summarize(results: pd.DataFrame, cfg: dict[str, Any]) -> str:
    """Pede ao LLM local um resumo dos temas (usa os comentários com mais confiança)."""
    n = cfg["app"]["max_comments_in_summary"]
    by_label = {
        LABEL_NAMES.get(lb, lb): group.nlargest(n, "confidence")["text"].tolist()
        for lb, group in results.groupby("label")
        if lb != "neutral"
    }
    try:
        return chat(build_summary_messages(by_label), {**cfg["llm"], "seed": cfg["seed"]})
    except OSError as error:  # o Ollama não está a correr ou não respondeu
        return f"Não consegui falar com o LLM local ({error}). Está a correr? (ollama serve)"


def build_ui(classifier: Classifier, cfg: dict[str, Any]):
    """Monta a interface (Gradio). Importado só aqui, para os testes não precisarem dele."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # sem estatísticas enviadas
    import gradio as gr

    def one_comment(text: str) -> dict[str, float]:
        if not text.strip():
            return {}
        row = classifier.predict([text]).iloc[0]
        return {LABEL_NAMES[lb]: row[f"p_{lb}"] for lb in classifier.labels}

    def many_comments(file_path: str | None):
        if not file_path:
            return None, None, None, "Carrega um ficheiro .csv ou .txt."
        results = classifier.predict(read_comments(Path(file_path)))
        table = results[["text", "label", "confidence"]].assign(
            label=lambda d: d["label"].map(LABEL_NAMES), confidence=lambda d: d["confidence"].round(3)
        ).rename(columns={"text": "comentário", "label": "sentimento", "confidence": "confiança"})
        return results, table, distribution(results, classifier.labels), \
            f"{len(results)} comentários classificados."

    def make_summary(results: pd.DataFrame | None) -> str:
        if results is None or results.empty:
            return "Classifica primeiro alguns comentários."
        return "**Resumo automático (aproximado, gerado pelo LLM local):**\n\n" + summarize(results, cfg)

    with gr.Blocks(title="SentiMZ", analytics_enabled=False) as demo:
        gr.Markdown("# SentiMZ\nSentimento de comentários em português de Moçambique. "
                    "Corre nesta máquina, sem Internet.")
        with gr.Tab("Um comentário"):
            text = gr.Textbox(label="Comentário", lines=3, placeholder="Escreve um comentário…")
            gr.Button("Classificar", variant="primary").click(
                one_comment, text, gr.Label(label="Sentimento", num_top_classes=3))
        with gr.Tab("Vários comentários"):
            state = gr.State()
            file = gr.File(label="Ficheiro .csv (coluna 'text') ou .txt (um por linha)",
                           file_types=[".csv", ".txt"], type="filepath")
            status = gr.Markdown()
            dist = gr.BarPlot(x="sentimento", y="comentários", label="Distribuição")
            table = gr.Dataframe(label="Comentários classificados", wrap=True)
            gr.Button("Classificar ficheiro", variant="primary").click(
                many_comments, file, [state, table, dist, status])
            summary = gr.Markdown()
            gr.Button("Resumir temas com o LLM").click(make_summary, state, summary)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="App SentiMZ.")
    parser.add_argument("--check", action="store_true", help="testa o modelo e o LLM sem abrir a app")
    parser.add_argument("--model-dir", type=Path, help="outro modelo (por defeito o de config.yaml)")
    args = parser.parse_args()

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    classifier = Classifier.load(args.model_dir or ROOT / cfg["app"]["model_dir"])

    if args.check:
        examples = ["Eu amo meu país", "Estou muito triste com isto",
                    "A reunião é amanhã às 10h", "Obrigado @ana_m pelo apoio https://t.co/x"]
        results = classifier.predict(examples)
        logger.info("%s\n\n%s", results[["text", "label", "confidence"]].round(3).to_string(index=False),
                    distribution(results, classifier.labels).to_string(index=False))
        logger.info("\nResumo do LLM:\n%s", summarize(results, cfg))
        return

    app = build_ui(classifier, cfg)
    # 127.0.0.1 = só acessível nesta máquina; share=False = sem ligação pública
    app.launch(server_name=cfg["app"]["host"], server_port=cfg["app"]["port"], share=False)


if __name__ == "__main__":
    main()
