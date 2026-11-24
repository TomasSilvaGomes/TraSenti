"""LLM local (Ollama) para reconhecer emoções e a sua intensidade, sem exemplos (zero-shot).

Por segurança só fala com endereços da própria máquina: nada sai para a Internet.
"""

import json
import urllib.request
from typing import Any
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
INTENSITIES = [0, 1, 2, 3]

SYSTEM_PROMPT = (
    "És um anotador de emoções em textos curtos escritos em português "
    "(de Moçambique ou do Brasil). Para cada uma das seis emoções, indica a intensidade "
    "com que a maioria das pessoas diria que o autor do texto a está a sentir:\n"
    "0 = ausente, 1 = baixa, 2 = moderada, 3 = alta.\n"
    "Um texto pode não ter nenhuma emoção (tudo a 0) ou ter várias ao mesmo tempo.\n"
    "- anger (raiva): irritação, indignação, revolta\n"
    "- disgust (nojo): repulsa, aversão\n"
    "- fear (medo): receio, ansiedade, sensação de ameaça\n"
    "- joy (alegria): felicidade, satisfação, entusiasmo, gratidão\n"
    "- sadness (tristeza): pesar, desânimo, perda\n"
    "- surprise (surpresa): espanto perante algo inesperado\n"
    "Tem atenção à ironia e aos emojis. Responde só com JSON no formato "
    '{"anger": 0, "disgust": 0, "fear": 0, "joy": 0, "sadness": 0, "surprise": 0}.'
)


def check_local(url: str) -> None:
    """Recusa qualquer endereço que não seja da própria máquina (falha fechada)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_HOSTS:
        raise ValueError(f"Só são aceites endereços locais para o LLM, recebi: {url}")


def emotion_schema(emotions: list[str]) -> dict[str, Any]:
    """Esquema JSON que obriga o LLM a dar uma intensidade 0–3 a cada emoção."""
    return {
        "type": "object",
        "properties": {e: {"type": "integer", "enum": INTENSITIES} for e in emotions},
        "required": list(emotions),
    }


def build_messages(text: str) -> list[dict[str, str]]:
    """A conversa enviada ao LLM: instruções e o texto a analisar."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def chat(messages: list[dict[str, str]], llm_cfg: dict[str, Any],
         schema: dict[str, Any] | None = None, seed: int = 42) -> str:
    """Envia uma conversa ao Ollama local e devolve o texto da resposta."""
    url = llm_cfg["host"].rstrip("/") + "/api/chat"
    check_local(url)  # valida antes de qualquer ligação
    body = {
        "model": llm_cfg["ollama_model"],
        "messages": messages,
        "stream": False,
        # Temperatura 0 e semente fixa: a mesma pergunta dá a mesma resposta
        "options": {"temperature": llm_cfg["temperature"], "seed": seed},
    }
    if schema is not None:
        body["format"] = schema
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=llm_cfg["timeout"]) as response:
        return json.loads(response.read())["message"]["content"]


def parse_intensities(content: str, emotions: list[str]) -> dict[str, int] | None:
    """Extrai as intensidades da resposta. Devolve None se a resposta não servir."""
    try:
        data = json.loads(content)
        values = {e: int(data[e]) for e in emotions}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return values if all(v in INTENSITIES for v in values.values()) else None


def analyze(text: str, emotions: list[str], llm_cfg: dict[str, Any],
            seed: int = 42) -> tuple[dict[str, int] | None, str]:
    """Pede ao LLM as intensidades de um texto. Devolve (intensidades ou None, resposta crua)."""
    content = chat(build_messages(text), llm_cfg, emotion_schema(emotions), seed)
    return parse_intensities(content, emotions), content
