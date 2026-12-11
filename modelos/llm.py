"""LLM local (Ollama): emoções e a sua intensidade, sem exemplos (zero-shot).

Duas formas de perguntar:
- "neutro": não diz em que variedade o texto está;
- "variedade": diz ao modelo se o texto é português do Brasil ou de Portugal.
Fora essa frase, as duas perguntas são iguais.

Por segurança só fala com endereços da própria máquina: nada sai para a Internet.
"""

import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
INTENSITIES = [0, 1, 2, 3]
PROMPTS = ["neutro", "variedade"]

VARIETY_HINTS = {
    "br": "O texto está escrito em português do Brasil.",
    "pt": "O texto está escrito em português de Portugal (português europeu).",
}

INTRO = "És um anotador de emoções em textos curtos escritos em português."
INSTRUCTIONS = (
    "Para cada uma das seis emoções, indica a intensidade "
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


def system_prompt(prompt: str = "neutro", variety: str | None = None) -> str:
    """As instruções. Com prompt="variedade", junta a frase que diz a variedade do texto."""
    if prompt not in PROMPTS:
        raise ValueError(f"Prompt desconhecido: {prompt} (use {PROMPTS})")
    if prompt == "neutro":
        return f"{INTRO}\n{INSTRUCTIONS}"
    if variety not in VARIETY_HINTS:
        raise ValueError(f"Com prompt='variedade' é preciso a variedade ({list(VARIETY_HINTS)})")
    return f"{INTRO} {VARIETY_HINTS[variety]}\n{INSTRUCTIONS}"


def emotion_schema(emotions: list[str]) -> dict[str, Any]:
    """Esquema JSON que obriga o LLM a dar uma intensidade 0–3 a cada emoção."""
    return {
        "type": "object",
        "properties": {e: {"type": "integer", "enum": INTENSITIES} for e in emotions},
        "required": list(emotions),
    }


def build_messages(text: str, prompt: str = "neutro", variety: str | None = None) -> list[dict[str, str]]:
    """A conversa enviada ao LLM: instruções e o texto a analisar."""
    return [{"role": "system", "content": system_prompt(prompt, variety)},
            {"role": "user", "content": text}]


def _request(messages: list[dict[str, str]], model: str, llm_cfg: dict[str, Any], schema: dict[str, Any] | None,
             seed: int, max_tokens: int | None) -> tuple[str, urllib.request.Request]:
    """O pedido ao Ollama (/api/chat): temperatura 0 e semente fixa, a mesma pergunta dá a mesma resposta."""
    url = llm_cfg["host"].rstrip("/") + "/api/chat"
    check_local(url)  # valida antes de qualquer ligação
    options: dict[str, Any] = {"temperature": llm_cfg["temperature"], "seed": seed}
    if max_tokens:
        options["num_predict"] = max_tokens
    body: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options}
    if schema is not None:
        body["format"] = schema
    return url, urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})


def _explain(error: urllib.error.URLError, model: str, url: str) -> None:
    """Troca os erros mais comuns do Ollama por uma mensagem que diz o que fazer."""
    if isinstance(error, urllib.error.HTTPError):
        if error.code == 404:   # o Ollama responde 404 quando o modelo não foi descarregado
            raise SystemExit(f"O Ollama não tem o modelo {model}. Descarrega-o com: ollama pull {model}") from None
        return
    raise SystemExit(f"Não consegui falar com o Ollama em {url} ({error.reason}). "
                     "Está a correr? (ollama serve)") from None


def chat(messages: list[dict[str, str]], model: str, llm_cfg: dict[str, Any],
         schema: dict[str, Any] | None = None, seed: int = 42, max_tokens: int | None = None) -> str:
    """Envia uma conversa ao Ollama local e devolve o texto da resposta."""
    url, request = _request(messages, model, llm_cfg, schema, seed, max_tokens)
    try:
        with urllib.request.urlopen(request, timeout=llm_cfg["timeout"]) as response:
            return json.loads(response.read())["message"]["content"]
    except urllib.error.URLError as error:
        _explain(error, model, url)
        raise


def unload(model: str, llm_cfg: dict[str, Any]) -> None:
    """Pede ao Ollama para tirar já o modelo da memória da GPU (keep_alive = 0).

    Sem isto, o modelo fica carregado mais 5 minutos e o seguinte pode não caber todo na GPU
    (com 16 GB, o Ollama põe parte do Qwen no CPU e cada resposta fica cerca de 2,5× mais lenta).
    """
    url = llm_cfg["host"].rstrip("/") + "/api/generate"
    check_local(url)
    request = urllib.request.Request(url, data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=llm_cfg["timeout"]):
            pass
    except urllib.error.URLError:
        pass   # se não conseguir, o Ollama descarrega-o sozinho daqui a uns minutos


def free_gpu(cfg: dict[str, Any]) -> None:
    """Tira da GPU todos os LLM do projeto (por ex. os que a app deixou carregados), antes de um script
    carregar os seus próprios modelos (XLM-EMO, PtVId)."""
    for model in {*cfg["llm"]["models"].values(), cfg["localize"]["model"]}:
        unload(model, cfg["llm"])


def parse_intensities(content: str, emotions: list[str]) -> dict[str, int] | None:
    """Extrai as intensidades da resposta. Devolve None se a resposta não servir."""
    try:
        data = json.loads(content)
        values = {e: int(data[e]) for e in emotions}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return values if all(v in INTENSITIES for v in values.values()) else None


def analyze(text: str, emotions: list[str], model: str, llm_cfg: dict[str, Any], seed: int = 42,
            prompt: str = "neutro", variety: str | None = None) -> tuple[dict[str, int] | None, str]:
    """Pede ao LLM as intensidades de um texto. Devolve (intensidades ou None, resposta crua)."""
    content = chat(build_messages(text, prompt, variety), model, llm_cfg, emotion_schema(emotions), seed)
    return parse_intensities(content, emotions), content
