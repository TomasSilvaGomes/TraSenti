"""Lógica da app, sem interface: ler textos, pedir emoções ao LLM e resumir os resultados.

Uso (verificação rápida, sem abrir a app):
    uv run python analysis.py --check
"""

import argparse
import io
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from common import ROOT, load_config, quiet_transformers, setup_logging
from llm import analyze
from prepare_data import normalize_text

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
            return analyze(normalize_text(text), emotions, cfg["llm"], cfg["seed"])[0]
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


def polarity_shares(sources: dict[str, pd.Series]) -> pd.DataFrame:
    """% de textos de cada polaridade, por fonte (por ex. anotadores vs. LLM)."""
    rows = [{"fonte": source, "polaridade": p, "textos": 100 * float((pol == p).mean()),
             "ordem": POLARITIES.index(p)}
            for source, pol in sources.items() for p in POLARITIES]
    return pd.DataFrame(rows)


# --- Tabelas para os gráficos (formato "longo") ----------------------------------

def level_shares(df: pd.DataFrame, emotions: list[str], names: dict[str, str]) -> pd.DataFrame:
    """% de textos com cada emoção, separado por intensidade (baixa, moderada, alta)."""
    rows = [{"emoção": names[e], "intensidade": f"{lvl} · {LEVEL_NAMES[lvl]}", "nível": lvl,
             "textos": 100 * float((df[e] == lvl).mean())}
            for e in emotions for lvl in (1, 2, 3)]
    return pd.DataFrame(rows)


def dominant_counts(df: pd.DataFrame, emotions: list[str], names: dict[str, str]) -> pd.DataFrame:
    """Quantos textos têm cada emoção como a mais forte (inclui "sem emoção")."""
    labels = df.apply(lambda r: dominant(r, emotions), axis=1)
    # Sem emoção, o pandas guarda o None como NaN: tudo o que não é texto é "sem emoção"
    counts = labels.map(lambda e: names[e] if isinstance(e, str) else "sem emoção").value_counts()
    order = [names[e] for e in emotions] + ["sem emoção"]
    return pd.DataFrame({"emoção": order, "textos": [int(counts.get(o, 0)) for o in order]})


def co_occurrence(df: pd.DataFrame, emotions: list[str], names: dict[str, str]) -> pd.DataFrame:
    """Em % dos textos com a emoção da linha, quantos têm também a emoção da coluna."""
    present = df[emotions] > 0
    rows = []
    for a in emotions:
        base = present[a]
        for b in emotions:
            share = float(present.loc[base, b].mean()) if base.any() else 0.0
            rows.append({"emoção": names[a], "também tem": names[b], "%": 100 * share})
    return pd.DataFrame(rows)


def compare_presence(sources: dict[str, pd.DataFrame], emotions: list[str],
                     names: dict[str, str]) -> pd.DataFrame:
    """% de textos com cada emoção segundo várias fontes (por ex. anotadores vs. LLM)."""
    rows = [{"emoção": names[e], "fonte": source, "textos": 100 * float((df[e] > 0).mean())}
            for source, df in sources.items() for e in emotions if e in df.columns]
    return pd.DataFrame(rows)


# --- Verificação rápida ------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Lógica da app SentiMZ.")
    parser.add_argument("--check", action="store_true", help="testa os dois modelos em 4 exemplos")
    args = parser.parse_args()
    if not args.check:
        parser.print_help()
        return

    from encoder import EmotionEncoder

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    encoder = EmotionEncoder.load(ROOT / cfg["paths"]["models"] / cfg["encoder"]["folder"])
    texts = EXAMPLES[:4]
    probs = encoder.predict_proba([normalize_text(t) for t in texts])
    df = analyze_texts(texts, cfg)
    logger.info("%s", df[["text", *cfg["emotions"]]].assign(xlm_emo=probs.idxmax(axis=1).to_numpy())
                .to_string(index=False))
    s = summarize(df, cfg["emotions"])
    logger.info("\nPredominante: %s · com alguma emoção: %.0f%% · inválidas: %d",
                s["dominant"], 100 * s["with_emotion"], s["invalid"])


if __name__ == "__main__":
    main()
