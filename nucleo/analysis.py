"""Lógica da app, sem interface: ler textos, pedir emoções ao LLM e resumir os resultados.

Uso (verificação rápida, sem abrir a app):
    uv run python -m nucleo.analysis --check
"""

import argparse
import difflib
import functools
import html
import io
import logging
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from modelos.llm import analyze
from nucleo.common import ROOT, load_config, quiet_transformers, setup_logging
from nucleo.prepare_data import clean_text

logger = logging.getLogger(__name__)

# Uma cor por emoção, a mesma em toda a app. Tons suaves, validados para daltonismo
# (protanopia/deuteranopia) entre emoções vizinhas.
EMOTION_COLORS = {"anger": "#ea7268", "disgust": "#56802b", "fear": "#8e6fd0",
                  "joy": "#e3a032", "sadness": "#3f86d6", "surprise": "#2fa89a"}
NONE_COLOR = "#cfcac2"
LEVEL_NAMES = {0: "ausente", 1: "baixa", 2: "moderada", 3: "alta"}

EXAMPLES = [
    "Finalmente asfaltaram a estrada para o nosso distrito, que alegria para toda a comunidade!",
    "Mais um corte de energia, três dias sem luz no bairro. Já não aguentamos isto!",
    "Faleceu o nosso professor da primária. Descanse em paz, mestre, nunca o vamos esquecer.",
    "Tenho medo de voltar para casa à noite com tantos assaltos na zona.",
    "Ninguém esperava que o campeonato acabasse assim, ainda estou em choque!",
    "A reunião do conselho municipal foi adiada para quinta-feira às 10h.",
    "Que nojo, deixaram o lixo todo espalhado à porta do mercado outra vez.",
    "Obrigado a todos pelas mensagens de apoio, estou muito grato a cada um de vocês.",
]

# Textos em português do Brasil para o modo "PT-BR → PT-PT". Inventados: nenhum vem do BRIGHTER
# nem dos exemplos do prompt de adaptação (localize.py), e nenhum tem palavrões.
BR_EXAMPLES = [
    "Você não vai acreditar, passei na prova de direção!! tô muito feliz cara 😭",
    "Que chato, o ônibus atrasou de novo e vou chegar atrasado no trabalho, tô muito bravo",
    "Minha cachorrinha morreu hoje de manhã, tô arrasada, não consigo parar de chorar",
    "gente to morrendo de medo, tem um barulho estranho no quintal e tô sozinha em casa",
    "nossa a galera fez uma festa surpresa pra mim, nem acredito kkkk",
    "Que nojo, achei um cabelo na minha comida do restaurante, nunca mais volto lá",
]


def main_model(cfg: dict[str, Any]) -> str:
    """A etiqueta do Ollama do LLM que a app usa para as emoções (llm.main)."""
    return cfg["llm"]["models"][cfg["llm"]["main"]]


# --- Ler textos ----------------------------------------------------------------

def split_lines(raw: str | None, limit: int) -> list[str]:
    """Textos colados, um por linha (linhas vazias são ignoradas)."""
    return [t.strip() for t in (raw or "").splitlines() if t.strip()][:limit]


def parse_upload(name: str, data: bytes, limit: int) -> list[str]:
    """Textos de um ficheiro .csv (coluna "text", ou a 1.ª) ou .txt (um por linha)."""
    if Path(name).suffix.lower() == ".csv":
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        lines = df["text" if "text" in df.columns else df.columns[0]].tolist()
    else:
        lines = data.decode("utf-8", errors="replace").splitlines()
    return [t.strip() for t in lines if t.strip()][:limit]


# --- Pedir emoções ao LLM -----------------------------------------------------

def analyze_texts(texts: list[str], cfg: dict[str, Any],
                  progress: Callable[[int, int], None] | None = None,
                  ask: Callable[[str], dict[str, int] | None] | None = None) -> pd.DataFrame:
    """Intensidade 0–3 de cada emoção para cada texto. Coluna "valid" = o LLM deu resposta útil.

    `ask` permite trocar a chamada ao LLM (por ex. por uma versão em cache na app).
    """
    emotions = cfg["emotions"]
    if ask is None:
        def ask(text: str) -> dict[str, int] | None:
            return analyze(clean_text(text), emotions, main_model(cfg), cfg["llm"], cfg["seed"])[0]
    rows = []
    for i, text in enumerate(texts, start=1):
        values = ask(text)
        rows.append({"text": text, "valid": values is not None,
                     **(values or dict.fromkeys(emotions, 0))})
        if progress:
            progress(i, len(texts))
    return pd.DataFrame(rows, columns=["text", "valid", *emotions])


# --- Resumir ------------------------------------------------------------------

def dominant(row: pd.Series, emotions: list[str]) -> str | None:
    """A emoção mais intensa de um texto (em empate, a primeira da lista); None se não houver."""
    best = max(emotions, key=lambda e: row[e])
    return best if row[best] > 0 else None


def summarize(df: pd.DataFrame, emotions: list[str]) -> dict[str, Any]:
    """Números do painel: quantos textos têm cada emoção, com que intensidade, e a predominante."""
    n = len(df)
    present = df[emotions] > 0
    per_emotion = {
        e: {
            "share": float(present[e].mean()) if n else 0.0,
            "mean_intensity": float(df.loc[present[e], e].mean()) if present[e].any() else 0.0,
            "levels": {lvl: int((df[e] == lvl).sum()) for lvl in (1, 2, 3)},
        }
        for e in emotions
    }
    counts = df.apply(lambda r: dominant(r, emotions), axis=1).value_counts() if n else pd.Series()
    values = df[emotions].to_numpy()
    return {
        "n": n,
        "with_emotion": float(present.any(axis=1).mean()) if n else 0.0,
        "invalid": int((~df["valid"]).sum()) if "valid" in df else 0,
        "mean_intensity": float(values[values > 0].mean()) if (values > 0).any() else 0.0,
        "per_emotion": per_emotion,
        "dominant": counts.index[0] if len(counts) else None,
        "dominant_share": float(counts.iloc[0] / n) if len(counts) else 0.0,
    }


def top_examples(df: pd.DataFrame, emotion: str, k: int) -> list[tuple[str, int]]:
    """Os k textos com a emoção mais intensa."""
    hits = df[df[emotion] > 0].sort_values(emotion, ascending=False, kind="stable").head(k)
    return list(zip(hits["text"], hits[emotion].astype(int)))


# --- Polaridade, magnitude e Net Sentiment Score ----------------------------------
# Polaridade a partir das emoções: alegria é positiva; raiva, nojo, medo e tristeza são
# negativas; a surpresa pode ser boa ou má e não conta para a polaridade.
POSITIVE, NEGATIVE = ["joy"], ["anger", "disgust", "fear", "sadness"]
POLARITIES = ["positivo", "negativo", "misto", "neutro"]
POLARITY_COLORS = {"positivo": "#4cb38f", "negativo": "#c2455a", "misto": "#e3a032", "neutro": "#cfcac2"}


def polarity(row: pd.Series) -> str:
    """O lado mais forte (positivo ou negativo); "misto" se empatam com emoção; "neutro" se nenhum."""
    pos = max(row[e] for e in POSITIVE)
    neg = max(row[e] for e in NEGATIVE)
    if pos == neg:
        return "neutro" if pos == 0 else "misto"
    return "positivo" if pos > neg else "negativo"


ARTICLES = {"anger": "a", "disgust": "o", "fear": "o", "joy": "a", "sadness": "a", "surprise": "a"}
POLARITY_TEXT = {"positivo": "Positiva", "negativo": "Negativa", "misto": "Mista", "neutro": "Neutra"}


def polarity_score(row: pd.Series) -> int:
    """De −3 a +3: a alegria menos a emoção negativa mais forte (o que decide a polaridade)."""
    return int(max(row[e] for e in POSITIVE) - max(row[e] for e in NEGATIVE))


def polarity_reason(row: pd.Series, names: dict[str, str]) -> str:
    """Uma frase que explica a polaridade de um texto a partir das suas emoções."""
    pos = int(max(row[e] for e in POSITIVE))
    top_neg = max(NEGATIVE, key=lambda e: row[e])
    neg = int(row[top_neg])
    level = LEVEL_NAMES
    the = f"{ARTICLES[top_neg]} {names[top_neg]}"     # "a raiva", "o nojo"
    match polarity(row):
        case "neutro":
            extra = " (a surpresa não conta)" if row.get("surprise", 0) else ""
            return f"Não há alegria nem emoções negativas{extra}"
        case "misto":
            return f"A alegria e {the} têm a mesma força ({level[pos]})"
        case "positivo":
            return ("Há alegria e nenhuma emoção negativa" if neg == 0 else
                    f"A alegria ({level[pos]}) é mais forte do que {the} ({level[neg]})")
        case _:
            return (f"Há {names[top_neg]} e não há alegria" if pos == 0 else
                    f"{the.capitalize()} ({level[neg]}) é mais forte do que a alegria ({level[pos]})")


def magnitude(row: pd.Series, emotions: list[str]) -> int:
    """Força da carga emocional do texto: a maior intensidade entre todas as emoções (0–3)."""
    return int(max(row[e] for e in emotions))


def with_polarity(df: pd.DataFrame, emotions: list[str]) -> pd.DataFrame:
    """Acrescenta as colunas "polaridade" e "magnitude"."""
    return df.assign(polaridade=df.apply(polarity, axis=1),
                     magnitude=df.apply(lambda r: magnitude(r, emotions), axis=1))


def net_sentiment_score(polarities: pd.Series) -> float:
    """Net Sentiment Score: % de textos positivos − % de negativos (de −100 a +100)."""
    if not len(polarities):
        return 0.0
    return float(100 * ((polarities == "positivo").mean() - (polarities == "negativo").mean()))


# --- Tabelas para os gráficos (formato "longo") ----------------------------------

# --- Palavrões: a app não os mostra ------------------------------------------------------
# O LLM recebe sempre o texto original (um palavrão pesa na intensidade da emoção); só o que a app
# mostra no ecrã fica mascarado: "merda" -> "m••••". Palavrões e insultos de Portugal e do Brasil.
PROFANITY = [
    "porra", "porras", "merda", "merdas", "caralho", "caralhos", "caralhinho", "crl", "krl", "carai",
    "foda", "fodas", "fodase", "fodasse", "foder", "fodido", "fodida", "fodidos", "fodidas", "fodeu",
    "fuder", "fudeu", "fudido", "fudida", "pqp", "puta", "putas", "puto", "putos", "putaria", "fdp",
    "cu", "cú", "cuzão", "cuzao", "bosta", "bostas", "cacete", "buceta", "piroca", "cona", "conas",
    "cabrão", "cabrões", "cabrao", "corno", "cornos", "arrombado", "arrombada", "viado", "paneleiro",
    "babaca", "otário", "otária", "otario", "vsf", "vtnc", "tnc", "pnc", "xota", "xoxota",
]
PROFANITY_RE = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, PROFANITY)) + r")(?!\w)", re.IGNORECASE)


def mask_profanity(text: str) -> str:
    """Mascara os palavrões para mostrar no ecrã: fica a 1.ª letra ("porra" -> "p••••")."""
    return PROFANITY_RE.sub(lambda m: m.group(0)[0] + "•" * (len(m.group(0)) - 1), text)


# --- Só português: os modelos só recebem textos em português, de qualquer país -------------
# Regra estrita: um texto só vai para os modelos se der para confirmar que está em português, do Brasil ou
# de Portugal. Chega uma de duas provas:
#   1. uma marca que só existe em português: palavras sobretudo do escrito informal ("não", "você", "vc",
#      "tô", "pra", "kkk", "obrigado", "saudade", "fixe", "bué"), um pronome ligado por hífen ("amo-te",
#      "diz-me") ou qualquer palavra com ã ou õ;
#   2. com duas palavras ou mais, um detetor de língua local (py3langid, 97 línguas) dá ao português pelo
#      menos 10% de probabilidade e pelo menos 30% da da língua mais provável, lendo o texto como está ou
#      em minúsculas (é sensível a maiúsculas). Sem a 2.ª condição, "hola amigo, qué tal" passava: o
#      português tinha 10%, mas o espanhol tinha 43%.
# O detetor sozinho recusava textos curtos e informais ("morri de rir aqui" passava por galego), e com uma
# palavra só não distingue nada ("saudade" saía hauçá); as marcas sozinhas não chegam para textos sem elas.
# Juntas, recusam 105 das 106 frases de teste noutras línguas (passa "qué rabia me da"), 9 dos 2426 textos
# do BRIGHTER PT-BR (dois estão mesmo em galego e em inglês) e 5 dos 800 em PT-PT, todos muito curtos ou
# estranhos ("1850 Lei de Terras", "joga no lixo"). Uma palavra que também existe noutras línguas
# ("triste", "amor") não prova nada sozinha: a app pede uma frase.
PORTUGUESE_MIN_PROBABILITY = 0.1
PORTUGUESE_VS_TOP = 0.3   # e o português tem de ter pelo menos 30% da probabilidade da língua mais provável
FOREIGN_SURE = 0.5   # só se diz a língua quando o detetor tem esta confiança nela
ONE_WORD = "Uma palavra sozinha não chega para confirmar que está em português: escreve uma frase"
PORTUGUESE_ONLY_WORDS = (
    "não", "nao", "você", "voce", "vocês", "voces", "vc", "vcs", "tô", "tá", "pra", "né", "muito",
    "mto", "mt", "tb", "tbm", "também", "tambem", "hj", "hoje", "obg", "obrigado", "obrigada",
    "obrigados", "obrigadas", "isso", "então", "entao", "são", "q", "qm", "pq", "msm", "vdd", "blz",
    "pqp", "vsf", "porra", "caralho", "carai", "krl", "crl", "parabéns", "parabens", "valeu", "oxe", "eita",
    "uai", "mano", "cara", "gente", "legal", "kkk", "bom", "boa", "olá", "oi", "tchau", "adeus",
    "beijo", "beijos", "beijinhos", "saudade", "saudades", "fixe", "bué", "porreiro", "nossa", "raiva",
    "nojo", "medo", "surpresa", "deus", "minha", "estou", "tou", "tenho", "vou", "nós", "ainda", "acho",
    "cadê", "pois", "gajo", "gaja", "chato", "chata", "bacana", "maneiro", "foda", "fiquei", "coisa",
)
PORTUGUESE_MARKS_RE = re.compile(
    r"(?<!\w)(" + "|".join(map(re.escape, PORTUGUESE_ONLY_WORDS)) + r"|k{3,}\w*|(rs){2,})(?!\w)"
    r"|\w-(me|te|se|lhes?|nos|vos|os?|as?|l[oa]s?)(?!\w)|[ãõ]", re.IGNORECASE)
WORDS_RE = re.compile(r"[^\W\d_]{2,}")
LANGUAGE_NAMES = {   # para dizer em que língua o texto parece estar
    "en": "inglês", "es": "espanhol", "fr": "francês", "it": "italiano", "de": "alemão", "gl": "galego",
    "ca": "catalão", "ro": "romeno", "nl": "neerlandês", "sv": "sueco", "da": "dinamarquês",
    "no": "norueguês", "pl": "polaco", "tr": "turco", "id": "indonésio", "ms": "malaio", "tl": "tagalo",
    "sw": "suaíli", "eo": "esperanto", "la": "latim", "ru": "russo", "uk": "ucraniano", "el": "grego",
    "ar": "árabe", "he": "hebraico", "hi": "hindi", "zh": "chinês", "ja": "japonês", "ko": "coreano",
}


@functools.cache
def _language_identifier(names_only: bool = False) -> Any:
    """O detetor com as 97 línguas, ou só com as de LANGUAGE_NAMES (para dizer qual é, num texto curto)."""
    from py3langid.langid import MODEL_FILE, LanguageIdentifier

    identifier = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
    if names_only:
        identifier.set_languages([code for code in LANGUAGE_NAMES if code in identifier.nb_classes])
    return identifier


def why_not_portuguese(text: str) -> str | None:
    """Porque é que o texto não pode ir para os modelos; None se está em português (de qualquer país).

    Um texto sem palavras (só emojis ou números) passa: não está noutra língua.
    """
    words = WORDS_RE.findall(text)
    if not words or PORTUGUESE_MARKS_RE.search(text):
        return None
    if len(words) < 2 and "LATIN" in unicodedata.name(words[0][0], ""):   # o chinês não separa palavras
        return ONE_WORD
    readings = (text, text.lower())
    for reading in readings:
        probabilities = dict(_language_identifier().rank(reading))
        portuguese = probabilities.get("pt", 0.0)
        if portuguese >= max(PORTUGUESE_MIN_PROBABILITY, PORTUGUESE_VS_TOP * max(probabilities.values())):
            return None
    # Não é português. Que língua é? Com as 97 línguas, num texto curto ganham línguas raras ("hola amigo"
    # saía zulu), por isso a pergunta faz-se só entre as línguas com nome em LANGUAGE_NAMES.
    confidence, language = max(_language_identifier(names_only=True).classify(t)[::-1] for t in readings)
    if confidence >= FOREIGN_SURE:
        return f"Este texto parece estar em {LANGUAGE_NAMES[language]}"
    return "Este texto não parece estar em português"


# --- Do Brasil para Portugal: só se traduzem textos do Brasil ---------------------------------------
# Traduzir para PT-PT um texto que já está em PT-PT não faz sentido. O PtVId sozinho não chega para o
# recusar: vê 18% dos textos do BRIGHTER PT-BR como PT-PT, alguns com 99% e cheios de marcas do Brasil
# ("vdd", "mano"). Por isso um texto só é recusado com três provas juntas: o PtVId dá PT-PT com 80% ou
# mais, há uma marca de Portugal ("estou a fazer", "tens", "fixe", "telemóvel", "ganhámos", "diz-me") e
# não há nenhuma do Brasil ("você", "tô", "kkk", "estou fazendo"). Um texto neutro, que se escreve igual
# nos dois países ("que dia lindo"), passa. Recusa 6 dos 800 textos BRIGHTER do estudo (todos parecem mesmo de
# Portugal: "nunca comeste", "quando tens alguém", "não tiverem cá"), 17 de 20 frases PT-PT escritas
# para o teste (as 3 que passam são quase neutras) e nenhuma de 20 frases PT-BR.
PT_PT_SURE = 0.8
ALREADY_EUROPEAN = "Este texto já parece estar em português de Portugal: escreve um texto do Brasil"
BRAZIL_MARKS_RE = re.compile(
    r"(?<!\w)(você|voce|vocês|voces|vc|vcs|tô|to|né|pra|vdd|pqp|vsf|mds|oq|k{3,}\w*|a gente|te amo|ônibus|"
    r"onibus|celular|bacana|maneiro|uai|oxe|eita|valeu|blz|tbm|moleque|bagulho|gostoso|gostosa)(?!\w)"
    r"|(?<!\w)(est(ou|á|amos|ão|ava|ive)|fic(o|a|ou)|and(o|a))\s+\w+ndo(?!\w)",   # gerúndio: "estou fazendo"
    re.IGNORECASE)
PORTUGAL_MARKS_RE = re.compile(
    r"(?<!\w)(est(ou|ás|á|amos|ão|ava|avas|ive|eve)|fic(o|as|a|ou|aste)|and(o|as|a)|continu(o|as|a))"
    r"\s+a\s+\w+r(?!\w)"                                                        # "estou a fazer"
    r"|(?<!\w)(cá|pá|fixe|fixes|bué|buéda|gajo|gaja|gajos|gajas|miúdo|miúda|miúdos|miúdas|telemóvel|"
    r"telemóveis|autocarro|comboio|pequeno-almoço|casa de banho|apetece|malta|rapariga|raparigas|porreiro|"
    r"imenso|giro|gira|tou|tás|connosco|facto|equipa|ecrã|conduzir|chávena|sumo|frigorífico|ficheiro|"
    r"tens|estás|podes|queres|sabes|vais|fazes|dizes|percebes|ficaste|disseste|fizeste|foste|viste|"
    r"tiveste|estiveste|comeste|deste|tinhas|estavas|querias)(?!\w)"
    r"|\wámos(?!\w)"                                                              # "ganhámos", "falámos"
    r"|\w-(me|te|se|lhes?|vos|nos)(?!\w)",                                        # "diz-me", "foi-se"
    re.IGNORECASE)


def looks_european(text: str, p_pt: float) -> bool:
    """O texto já está em PT-PT: o PtVId dá PT-PT (`p_pt`) com 0,8 ou mais, e há marca de Portugal e nenhuma
    do Brasil."""
    return p_pt >= PT_PT_SURE and bool(PORTUGAL_MARKS_RE.search(text)) and not BRAZIL_MARKS_RE.search(text)


# --- Comparar duas versões do mesmo texto (PT-BR e PT-PT) ---------------------------

TOKENS_RE = re.compile(r"\s+|[^\s]+")


def diff_html(before: str, after: str) -> str:
    """O texto `after` em HTML, com as palavras que mudaram em relação a `before` realçadas (<mark>)."""
    a, b = TOKENS_RE.findall(before), TOKENS_RE.findall(after)
    parts = []
    for op, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        chunk = html.escape("".join(b[j1:j2]))
        parts.append(chunk if op == "equal" or not chunk.strip() else f"<mark>{chunk}</mark>")
    return "".join(parts)


def present_emotions(values: dict[str, int] | None, emotions: list[str]) -> set[str]:
    """As emoções com intensidade acima de 0 (nenhuma se o LLM não respondeu)."""
    return {e for e in emotions if values and values[e] > 0}


# --- Verificação rápida ------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Lógica da app TP_NLP.")
    parser.add_argument("--check", action="store_true", help="testa os dois modelos em 4 exemplos")
    args = parser.parse_args()
    if not args.check:
        parser.print_help()
        return

    from modelos.encoder import EmotionEncoder

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    encoder = EmotionEncoder.load(ROOT / cfg["paths"]["models"] / cfg["encoder"]["folder"])
    texts = EXAMPLES[:4]
    probs = encoder.predict_proba([clean_text(t) for t in texts])
    df = analyze_texts(texts, cfg)
    logger.info("%s", df[["text", *cfg["emotions"]]].assign(xlm_emo=probs.idxmax(axis=1).to_numpy())
                .to_string(index=False))
    s = summarize(df, cfg["emotions"])
    logger.info("\nPredominante: %s · com alguma emoção: %.0f%% · inválidas: %d",
                s["dominant"], 100 * s["with_emotion"], s["invalid"])


if __name__ == "__main__":
    main()
