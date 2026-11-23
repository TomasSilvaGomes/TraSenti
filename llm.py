"""Cliente mínimo para o LLM local (Ollama), usado pela experiência 03 e pela app.

Por segurança só fala com endereços da própria máquina: nada sai para a Internet.
"""

import json
import random
import urllib.request
from typing import Any
from urllib.parse import urlparse

import pandas as pd

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

SYSTEM_PROMPT = (
    "És um anotador de sentimento de tweets escritos em português de Moçambique. "
    "Lê o tweet e decide o sentimento global de quem o escreveu:\n"
    "- negative: tristeza, raiva, crítica, queixa ou desânimo\n"
    "- neutral: informação, pergunta ou opinião sem emoção clara\n"
    "- positive: alegria, elogio, gratidão ou entusiasmo\n"
    "Tem atenção à ironia e aos emojis. "
    'Responde só com JSON no formato {"label": "negative" | "neutral" | "positive"}.'
)

SUMMARY_PROMPT = (
    "Recebes comentários já classificados por sentimento. Em português simples e em "
    "no máximo 6 frases, resume os principais temas dos comentários positivos e dos "
    "negativos. Não inventes nada que não esteja nos comentários."
)


def check_local(url: str) -> None:
    """Recusa qualquer endereço que não seja da própria máquina (falha fechada)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_HOSTS:
        raise ValueError(f"Só são aceites endereços locais para o LLM, recebi: {url}")


def label_schema(labels: list[str]) -> dict[str, Any]:
    """Esquema JSON que obriga o LLM a responder só com uma das etiquetas."""
    return {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": labels}},
        "required": ["label"],
    }


def chat(messages: list[dict[str, str]], llm_cfg: dict[str, Any],
         schema: dict[str, Any] | None = None) -> str:
    """Envia uma conversa ao Ollama local e devolve o texto da resposta."""
    url = llm_cfg["host"].rstrip("/") + "/api/chat"
    check_local(url)  # valida antes de qualquer ligação
    body = {
        "model": llm_cfg["ollama_model"],
        "messages": messages,
        "stream": False,
        # Temperatura 0 e semente fixa: a mesma pergunta dá a mesma resposta
        "options": {"temperature": llm_cfg["temperature"], "seed": llm_cfg.get("seed", 42)},
    }
    if schema is not None:
        body["format"] = schema
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=llm_cfg["timeout"]) as response:
        return json.loads(response.read())["message"]["content"]


def parse_label(content: str, labels: list[str]) -> str:
    """Extrai a etiqueta da resposta. Se a resposta não servir, devolve "invalid"."""
    try:
        label = json.loads(content)["label"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "invalid"
    label = str(label).strip().lower()
    return label if label in labels else "invalid"


def few_shot_examples(train: pd.DataFrame, k_per_class: int, seed: int) -> list[tuple[str, str]]:
    """Escolhe k tweets de cada classe, ao acaso, e baralha a ordem.

    Baralhar evita que o LLM veja todos os exemplos de uma classe seguidos.
    """
    picked = train.groupby("label", group_keys=False).sample(n=k_per_class, random_state=seed)
    examples = list(zip(picked["text"], picked["label"]))
    random.Random(seed).shuffle(examples)
    return examples


def build_messages(text: str, examples: list[tuple[str, str]]) -> list[dict[str, str]]:
    """Monta a conversa: instruções, exemplos (few-shot) e o tweet a classificar."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_text, example_label in examples:
        messages.append({"role": "user", "content": example_text})
        messages.append({"role": "assistant", "content": json.dumps({"label": example_label})})
    messages.append({"role": "user", "content": text})
    return messages


def build_summary_messages(comments_by_label: dict[str, list[str]]) -> list[dict[str, str]]:
    """Monta o pedido de resumo para a app: os comentários agrupados por sentimento."""
    blocks = [f"## {label}\n" + "\n".join(f"- {c}" for c in comments)
              for label, comments in comments_by_label.items() if comments]
    return [{"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": "\n\n".join(blocks)}]
