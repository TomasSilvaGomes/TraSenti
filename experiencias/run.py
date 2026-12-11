"""Avaliação do TraSenti: modelos já prontos (sem treino) a reconhecer emoções e a sua intensidade.

Uso:
    uv run python -m experiencias.run                     # as duas partes, por ordem
    uv run python -m experiencias.run --parte brasil      # só a 1.ª parte (≈40 min com GPU na 1.ª vez)
    uv run python -m experiencias.run --parte variedade   # só a 2.ª parte (≈1 h na 1.ª vez; depois do nucleo.localize)
    uv run python -m experiencias.run --smoke             # ensaio rápido com poucos textos, não grava nada
    uv run python -m experiencias.run --revisao           # resume a folha de revisão manual, depois de preenchida

1. Brasil: os 2 226 textos de teste do BRIGHTER do Brasil (redes sociais, intensidade 0–3 anotada).
   O XLM-EMO (4 emoções, limiar escolhido na partição dev) e os LLM de llm.models (Qwen, o da app,
   e AMALIA, o português), com a pergunta "neutro" da app: intensidade 0–3 das seis emoções.
2. Variedade: os mesmos textos adaptados a PT-PT pelo AMALIA (data/pares.csv, do nucleo/localize.py).
   O PtVId confirma a variedade de cada versão; os modelos são avaliados nas duas versões, também
   com a pergunta "variedade" (que diz ao LLM se o texto é do Brasil ou de Portugal). Só entram os
   pares que a adaptação mudou ("alterados"); os "validados" são os que o PtVId vê como PT-BR no
   original e PT-PT na adaptação.

As respostas dos LLM ficam em llm_raw.jsonl (uma por parte): se for interrompida, continua de onde parou.
A 1.ª parte também aproveita as respostas que a 2.ª já pediu para os mesmos textos (mesma chave).
Todas as métricas ficam em metrics.json; as tabelas e figuras são só as do relatório.

Grava em results/:
    metrics.json · predictions_br.csv
    tabela_principal.csv / .tex   as métricas principais de cada modelo
    f1_por_emocao.pdf             F1 de cada emoção, por modelo
    prevalencia.pdf               % de textos com cada emoção: anotadores vs. cada modelo
    intensidades.pdf              intensidade verdadeira vs. prevista por cada LLM
    polaridade.pdf                distribuição da polaridade e Net Sentiment Score
Grava em results/variedade/:
    metrics.json · predictions.csv · ptvid.csv (a variedade segundo o PtVId, texto a texto)
    ptvid_resumo.csv / .tex       % de textos vistos como PT-PT, antes e depois da adaptação
    tabela_variedade.csv / .tex   macro-F1 em PT-BR e PT-PT e a diferença, com IC 95%
    tabela_consistencia.csv / .tex em quantos textos o modelo muda de resposta com a variedade
    tabela_pergunta.csv / .tex    efeito de dizer a variedade ao LLM
    modelos_variedade.pdf         macro-F1 e Pearson do Qwen e do AMALIA em PT-BR e PT-PT
    exemplos_adaptacao.csv / .tex pares PT-BR / PT-PT para o relatório (validados, sem palavrões)
    revisao_manual.csv            folha para rever à mão (só é criada se ainda não existir)
"""

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure  # desenha para ficheiro, sem abrir janelas

from experiencias.evaluate import (
    consistency,
    intensity_confusion,
    intensity_scores,
    paired_bootstrap,
    pearson,
    polarity_scores,
    presence_scores,
    to_latex,
)
from modelos.encoder import EmotionEncoder, presence_from_probs
from modelos.llm import analyze, free_gpu, parse_intensities, unload
from modelos.variety_id import VarietyIdentifier
from nucleo.analysis import POLARITIES, POLARITY_COLORS, mask_profanity, net_sentiment_score, with_polarity
from nucleo.common import ROOT, load_config, load_dataset, path_of, quiet_transformers, setup_logging

logger = logging.getLogger(__name__)

MODEL_NAMES = {"xlm_emo": "XLM-EMO", "qwen": "Qwen", "amalia": "AMALIA"}
DATASET_NAMES = {"br": "Brasil"}
VARIETY_NAMES = {"br": "PT-BR", "pt": "PT-PT"}
SUBSET_NAMES = {"alterados": "Alterados", "validados": "Validados (PtVId)"}
PROMPT = "neutro"   # a pergunta da app, que não diz a variedade do texto

# Cores (paleta categórica validada) e tinta do texto
COLORS = {"gold": "#8a8985", "xlm_emo": "#2a78d6", "qwen": "#1baf7a", "amalia": "#eb6834"}
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list(
    "azuis", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


# --- Modelos (as duas partes) -------------------------------------------------------------

def choose_threshold(probs: pd.DataFrame, gold: pd.DataFrame, emotions: list[str],
                     thresholds: list[float]) -> tuple[float, dict[float, float]]:
    """Limiar do XLM-EMO com melhor macro-F1 na partição dev (em caso de empate, o menor)."""
    scores = {t: presence_scores(gold, presence_from_probs(probs, emotions, t), emotions)["macro_f1"]
              for t in thresholds}
    best = max(thresholds, key=lambda t: (scores[t], -t))
    return best, scores


def load_encoder(cfg: dict[str, Any]) -> tuple[EmotionEncoder, list[str], float, dict[float, float]]:
    """O XLM-EMO, as emoções que conhece (4 das 6) e o limiar escolhido na partição dev do Brasil."""
    spec = cfg["encoder"]
    encoder = EmotionEncoder.load(ROOT / cfg["paths"]["models"] / spec["folder"], spec["batch_size"],
                                  spec["max_length"])
    common = [e for e in cfg["emotions"] if e in encoder.labels]
    dev = load_dataset(cfg, "br", "dev")
    threshold, by_threshold = choose_threshold(encoder.predict_proba(dev["text"].tolist()), dev, common,
                                               spec["thresholds"])
    logger.info("XLM-EMO · %s · emoções %s · limiar %.1f (dev do Brasil)", encoder.device, common, threshold)
    return encoder, common, threshold, by_threshold


def load_cache(*paths: Path | None) -> dict[str, str]:
    """Respostas do LLM já recebidas (chave -> resposta crua), de um ou mais ficheiros."""
    cache: dict[str, str] = {}
    for path in paths:
        if path is not None and path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            cache |= {r["key"]: r["content"] for r in map(json.loads, lines) if r}
    return cache


def run_llm(ids: pd.Series, texts: pd.Series, model: str, prompt: str, variety: str, cfg: dict[str, Any],
            cache_path: Path | None, extra_cache: Path | None = None) -> tuple[pd.DataFrame, float, float]:
    """Intensidades do LLM para cada texto. Devolve (previsões, % inválidas, segundos/texto pedido).

    A chave da cache é modelo|pergunta|variedade|id, a mesma nas duas partes: `extra_cache` serve para
    os textos que a outra parte já pediu. Uma resposta inválida conta como "nenhuma emoção" (tudo a 0)
    e entra na taxa de inválidas. O tempo só conta os textos pedidos ao LLM (NaN se vieram da cache).
    """
    emotions = cfg["emotions"]
    cache = load_cache(cache_path, extra_cache) if cache_path else {}
    rows, invalid, asked, start = [], 0, 0, time.perf_counter()
    out = cache_path.open("a", encoding="utf-8") if cache_path else None
    try:
        for i, (tweet_id, text) in enumerate(zip(ids, texts), start=1):
            key = f"{model}|{prompt}|{variety}|{tweet_id}"
            if key in cache:
                values = parse_intensities(cache[key], emotions)
            else:
                values, content = analyze(text, emotions, model, cfg["llm"], cfg["seed"], prompt, variety)
                asked += 1
                if out:
                    out.write(json.dumps({"key": key, "content": content}, ensure_ascii=False) + "\n")
                    out.flush()
            if values is None:
                invalid += 1
                values = dict.fromkeys(emotions, 0)
            rows.append(values)
            if i % 250 == 0:
                logger.info("  %s · %s · %s · %d/%d textos (%d pedidos ao LLM)", model, prompt, variety, i,
                            len(texts), asked)
    finally:
        if out:
            out.close()
    seconds = (time.perf_counter() - start) / asked if asked else math.nan
    return pd.DataFrame(rows, columns=emotions), invalid / max(len(texts), 1), seconds


def sentiment_record(gold: pd.DataFrame, pred: pd.DataFrame, emotions: list[str]) -> dict[str, Any]:
    """Polaridade, Net Sentiment Score e magnitude previstos, comparados com os anotadores."""
    g, p = with_polarity(gold[emotions], emotions), with_polarity(pred[emotions].reset_index(drop=True), emotions)
    return {
        "polarity": polarity_scores(g["polaridade"], p["polaridade"], POLARITIES),
        "nss_gold": net_sentiment_score(g["polaridade"]),
        "nss_pred": net_sentiment_score(p["polaridade"]),
        "polarity_share_pred": {k: float((p["polaridade"] == k).mean()) for k in POLARITIES},
        "polarity_share_gold": {k: float((g["polaridade"] == k).mean()) for k in POLARITIES},
        "magnitude": {"gold_mean": float(g["magnitude"].mean()), "pred_mean": float(p["magnitude"].mean()),
                      "pearson": pearson(g["magnitude"].to_numpy(float), p["magnitude"].to_numpy(float))},
    }


# --- Tabelas e figuras (as duas partes) ---------------------------------------------------

def fmt(value: float | None, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def save_tables(tables: dict[str, tuple[pd.DataFrame, str]], out_dir: Path, text_columns: set[str]) -> None:
    """Cada tabela em .csv e em .tex (booktabs, pronta para o relatório)."""
    for name, (table, caption) in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
        (out_dir / f"{name}.tex").write_text(to_latex(table, caption, f"tab:{name}", text_columns),
                                             encoding="utf-8")


def style_axes(ax, grid: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bottom_legend(fig: Figure, ax) -> None:
    """Uma só legenda por baixo dos painéis, para não tapar as barras."""
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=len(unique), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))


# --- 1.ª parte: Brasil ------------------------------------------------------------------------

def main_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """A tabela principal do relatório: uma linha por modelo, só as métricas que contam a história.

    Presença das emoções (macro-F1), intensidade (Pearson), polaridade (accuracy) e magnitude média,
    que se lê contra a dos anotadores (na legenda). O F1 por emoção está na figura f1_por_emocao e o
    Net Sentiment Score na figura polaridade, por isso não se repetem aqui.
    """
    return pd.DataFrame([{
        "Modelo": MODEL_NAMES[r["model"]],
        "Macro-F1 (4 emoções)": fmt(r["presence_4"]["macro_f1"]),
        "Macro-F1 (6 emoções)": fmt(r.get("presence_6", {}).get("macro_f1")),
        "Pearson intensidade": fmt(r.get("intensity", {}).get("mean_pearson")),
        "Accuracy polaridade": fmt(r["polarity"]["accuracy"]),
        "Magnitude média": fmt(r.get("magnitude", {}).get("pred_mean")),
    } for r in records])


def plot_polarity(records: list[dict[str, Any]], path: Path) -> None:
    """Distribuição da polaridade (barras empilhadas) e Net Sentiment Score, anotadores vs. modelos."""
    fig = Figure(figsize=(5.2, 3.0))
    ax = fig.subplots()
    bars = [("Anotadores", records[0]["polarity_share_gold"], records[0]["nss_gold"])]
    bars += [(MODEL_NAMES[r["model"]], r["polarity_share_pred"], r["nss_pred"]) for r in records]
    for y, (label, shares, nss) in enumerate(reversed(bars)):
        left = 0.0
        for p in POLARITIES:
            width = 100 * shares[p]
            ax.barh(y, width, left=left, color=POLARITY_COLORS[p], height=0.6, label=p if y == 0 else None)
            if width >= 8:
                ax.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center", fontsize=7, color="white")
            left += width
        ax.text(102, y, f"NSS {nss:+.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)], fontsize=9, color=INK)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(colors=INK_SOFT, labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("% dos textos", fontsize=9, color=INK_SOFT)
    ax.set_title(DATASET_NAMES["br"], fontsize=10, color=INK)
    bottom_legend(fig, ax)
    fig.savefig(path)


def plot_f1(records: list[dict[str, Any]], cfg: dict[str, Any], path: Path) -> None:
    """F1 por emoção, uma barra por modelo."""
    emotions = cfg["emotions"]
    fig = Figure(figsize=(4.6, 3.4))
    ax = fig.subplots()
    style_axes(ax)
    width = 0.8 / len(records)
    for k, r in enumerate(records):
        scores = r.get("presence_6", r["presence_4"])["per_emotion"]
        xs = [i + (k - (len(records) - 1) / 2) * width for i, e in enumerate(emotions) if e in scores]
        ax.bar(xs, [scores[e]["f1"] for e in emotions if e in scores], width=width, color=COLORS[r["model"]],
               label=MODEL_NAMES[r["model"]])
    ax.set_xticks(range(len(emotions)), [cfg["emotion_names"][e] for e in emotions], fontsize=9, color=INK_SOFT)
    ax.set_title(DATASET_NAMES["br"], fontsize=10, color=INK)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 no teste", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def plot_prevalence(records: list[dict[str, Any]], test: pd.DataFrame, cfg: dict[str, Any], path: Path) -> None:
    """% de textos com cada emoção segundo os anotadores e segundo cada modelo."""
    emotions = cfg["emotions"]
    fig = Figure(figsize=(4.6, 3.4))
    ax = fig.subplots()
    style_axes(ax)
    series = [("gold", "Anotadores", {e: float((test[e] > 0).mean()) for e in emotions})]
    series += [(r["model"], MODEL_NAMES[r["model"]], r["predicted_share"]) for r in records]
    width = 0.8 / len(series)
    for k, (key, label, share) in enumerate(series):
        xs = [i + (k - (len(series) - 1) / 2) * width for i, e in enumerate(emotions) if e in share]
        ax.bar(xs, [100 * share[e] for e in emotions if e in share], width=width, color=COLORS[key], label=label)
    ax.set_xticks(range(len(emotions)), [cfg["emotion_names"][e] for e in emotions], fontsize=9, color=INK_SOFT)
    ax.set_title(DATASET_NAMES["br"], fontsize=10, color=INK)
    ax.set_ylabel("% dos textos com a emoção", fontsize=10, color=INK)
    bottom_legend(fig, ax)
    fig.savefig(path)


def plot_intensity(matrices: dict[str, list[list[int]]], path: Path) -> None:
    """Intensidade verdadeira (linhas) vs. prevista (colunas), em % de cada linha, um painel por LLM."""
    import numpy as np

    names = ["0 ausente", "1 baixa", "2 moderada", "3 alta"]
    fig = Figure(figsize=(3.8 * len(matrices), 3.6))
    axes = fig.subplots(1, len(matrices), squeeze=False)[0]
    for ax, (key, matrix) in zip(axes, matrices.items()):
        counts = np.array(matrix, dtype=float)
        rates = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(rates, cmap=BLUES, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100 * rates[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if rates[i, j] > 0.55 else INK)
        ax.set_xticks(range(4), names, fontsize=8, color=INK_SOFT, rotation=20)
        ax.set_yticks(range(4), names, fontsize=8, color=INK_SOFT)
        ax.set_xlabel(f"Prevista pelo {MODEL_NAMES[key]}", fontsize=9, color=INK_SOFT)
        ax.set_title(f"Intensidade · Brasil · {MODEL_NAMES[key]}", fontsize=10, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Verdadeira", fontsize=9, color=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path)


def run_brazil(cfg: dict[str, Any], xlm: tuple, smoke: bool) -> None:
    """Os modelos nos textos de teste do Brasil → results/."""
    emotions = cfg["emotions"]
    encoder, common, threshold, by_threshold = xlm
    out_dir = path_of(cfg, "results")
    test = load_dataset(cfg, "br", "test")
    if smoke:
        test = test.sample(30, random_state=0)
    predictions = test[["id", *emotions]].rename(columns={e: f"gold_{e}" for e in emotions})

    # Modelo 1: XLM-EMO
    start = time.perf_counter()
    probs = encoder.predict_proba(test["text"].tolist())
    enc_pred = presence_from_probs(probs, emotions, threshold)
    records: list[dict[str, Any]] = [{
        "model": "xlm_emo", "dataset": "br", "n_test": len(test), "threshold": threshold,
        "dev_macro_f1_by_threshold": by_threshold,
        "seconds_per_text": (time.perf_counter() - start) / len(test),
        "presence_4": presence_scores(test, enc_pred, common),
        "predicted_share": {e: float(enc_pred[e].mean()) for e in common},
        **sentiment_record(test, enc_pred, emotions),
    }]
    for label in encoder.labels:
        predictions[f"xlm_emo_p_{label}"] = probs[label].round(4).to_numpy()
    for e in common:
        predictions[f"xlm_emo_{e}"] = enc_pred[e].to_numpy()
    logger.info("XLM-EMO · Brasil · macro-F1 (4) %.3f", records[0]["presence_4"]["macro_f1"])

    # Modelo 2: os LLM locais, um de cada vez, todos com a mesma pergunta
    intensity_matrices = {}
    study_cache = path_of(cfg, "study") / "llm_raw.jsonl"
    for key, tag in cfg["llm"]["models"].items():
        llm_pred, invalid, seconds = run_llm(test["id"], test["text"], tag, PROMPT, "br", cfg,
                                             None if smoke else out_dir / "llm_raw.jsonl", study_cache)
        unload(tag, cfg["llm"])   # liberta a GPU para o LLM seguinte
        record: dict[str, Any] = {
            "model": key, "ollama_model": tag, "prompt": PROMPT, "dataset": "br",
            "n_test": len(test), "invalid_rate": invalid, "seconds_per_text": seconds,
            "presence_4": presence_scores(test, llm_pred, common),
            "presence_6": presence_scores(test, llm_pred, emotions),
            "predicted_share": {e: float((llm_pred[e] > 0).mean()) for e in emotions},
            **sentiment_record(test, llm_pred, emotions),
            "intensity": intensity_scores(test, llm_pred, emotions),
            "intensity_confusion": intensity_confusion(test, llm_pred, emotions),
        }
        intensity_matrices[key] = record["intensity_confusion"]
        records.append(record)
        for e in emotions:
            predictions[f"{key}_{e}"] = llm_pred[e].to_numpy()
        logger.info("%s · Brasil · macro-F1 (4) %.3f · (6) %.3f · Pearson %.3f · inválidas %.1f%% · %s s/texto",
                    MODEL_NAMES[key], record["presence_4"]["macro_f1"], record["presence_6"]["macro_f1"],
                    record["intensity"]["mean_pearson"], 100 * invalid, fmt(seconds))

    table = main_table(records)
    logger.info("\ntabela_principal:\n%s", table.to_string(index=False))
    if smoke:
        logger.info("Ensaio rápido: resultados não gravados.")
        return
    predictions.to_csv(out_dir / "predictions_br.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    save_tables({"tabela_principal": (table, (
        f"Resultados nos {len(test)} textos de teste do BRIGHTER do Brasil: macro-F1 da presença das emoções, "
        "Pearson médio da intensidade, accuracy da polaridade derivada das emoções e magnitude média prevista "
        f"(0 a 3; nos anotadores é {records[0]['magnitude']['gold_mean']:.2f})."))}, out_dir, {"Modelo"})
    plot_f1(records, cfg, out_dir / "f1_por_emocao.pdf")
    plot_prevalence(records, test, cfg, out_dir / "prevalencia.pdf")
    plot_polarity(records, out_dir / "polaridade.pdf")
    plot_intensity(intensity_matrices, out_dir / "intensidades.pdf")
    logger.info("Ficheiros gravados em %s", out_dir)


# --- 2.ª parte: a mesma coisa em PT-BR e em PT-PT -----------------------------------------------

def load_pairs(cfg: dict[str, Any]) -> pd.DataFrame:
    path = path_of(cfg, "data") / "pares.csv"
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}. Corre primeiro: uv run python -m nucleo.localize")
    return pd.read_csv(path, keep_default_na=False)


def check_variety(cfg: dict[str, Any], pairs: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """O PtVId nas duas versões de cada par → ptvid.csv, ptvid_resumo e a folha de revisão manual."""
    spec = cfg["variety_id"]
    vid = VarietyIdentifier.load(ROOT / cfg["paths"]["models"] / spec["folder"], spec["batch_size"],
                                 spec["max_length"])
    br, pt = vid.predict(pairs["text_br"].tolist()), vid.predict(pairs["text_pt"].tolist())
    pred = pd.DataFrame({"id": pairs["id"], "estado": pairs["estado"],
                         "ptvid_br": br["variedade"], "p_pt_br": br["p_pt"].round(4),
                         "ptvid_pt": pt["variedade"], "p_pt_pt": pt["p_pt"].round(4)})
    changed = pairs["estado"] == "alterado"
    ok_pair = (pred["ptvid_br"] == "PT-BR") & (pred["ptvid_pt"] == "PT-PT")
    summary = pd.DataFrame([{
        "Pares": name, "N": int(pairs.loc[subset].shape[0]),
        "Originais vistos como PT-PT": pct((pred.loc[subset, "ptvid_br"] == "PT-PT").mean()),
        "Adaptados vistos como PT-PT": pct((pred.loc[subset, "ptvid_pt"] == "PT-PT").mean()),
        "Original PT-BR e adaptado PT-PT": pct(ok_pair[subset].mean()),
    } for name, subset in [("Todos os pares", slice(None)), ("Só os alterados", changed)]])
    logger.info("\nptvid_resumo:\n%s", summary.to_string(index=False))
    pred.to_csv(out_dir / "ptvid.csv", index=False)
    save_tables({"ptvid_resumo": (summary, "Variedade segundo o PtVId, antes e depois da adaptação.")},
                out_dir, {"Pares"})

    review_path = out_dir / "revisao_manual.csv"
    if not review_path.exists():   # se já existe, pode já estar preenchida
        sheet = pairs[changed].sample(min(cfg["review_size"], int(changed.sum())), random_state=cfg["seed"])
        sheet[["id", "text_br", "text_pt"]].assign(pt_ok="", emocao_igual="", notas="").to_csv(review_path,
                                                                                                index=False)
        logger.info("Folha de revisão: %s. Preenche pt_ok e emocao_igual com s/n e corre: "
                    "uv run python -m experiencias.run --revisao", review_path)
    return pred


def review_summary(path: Path) -> None:
    """Resume a folha de revisão manual já preenchida."""
    sheet = pd.read_csv(path, keep_default_na=False)
    for column in ["pt_ok", "emocao_igual"]:
        answers = sheet[column].str.strip().str.lower().str[:1]
        filled = answers.isin(["s", "n"])
        if not filled.any():
            logger.info("%s: ainda por preencher", column)
            continue
        logger.info("%s: %.0f%% sim (%d de %d preenchidos)", column,
                    100 * (answers[filled] == "s").mean(), filled.sum(), len(sheet))


def variety_table(comparisons: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Pares": SUBSET_NAMES[c["subset"]], "N": c["n"],
        "Modelo": MODEL_NAMES[c["model"]], "Pergunta": c["prompt"],
        "Macro-F1 PT-BR": fmt(c["macro_f1"]["br"]), "Macro-F1 PT-PT": fmt(c["macro_f1"]["pt"]),
        "PT-PT menos PT-BR": fmt(c["bootstrap"]["delta"], signed=True),
        "IC 95%": f"[{c['bootstrap']['ci_low']:+.3f}, {c['bootstrap']['ci_high']:+.3f}]",
        "Significativa": "sim" if c["bootstrap"]["significant"] else "não",
        "Pearson PT-BR": fmt(c["pearson"]["br"]), "Pearson PT-PT": fmt(c["pearson"]["pt"]),
    } for c in comparisons])


def consistency_table(comparisons: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Pares": SUBSET_NAMES[c["subset"]],
        "Modelo": MODEL_NAMES[c["model"]], "Pergunta": c["prompt"],
        "Mesmas emoções": pct(c["consistency"]["same_presence"]),
        "Mesmas intensidades": "—" if c["model"] == "xlm_emo" else pct(c["consistency"]["same_intensity"]),
        "Emoções/texto PT-BR": f"{c['consistency']['emotions_per_text']['a']:.2f}",
        "Emoções/texto PT-PT": f"{c['consistency']['emotions_per_text']['b']:.2f}",
    } for c in comparisons])


def prompt_table(effects: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Pares": SUBSET_NAMES[e["subset"]],
        "Modelo": MODEL_NAMES[e["model"]], "Variedade": VARIETY_NAMES[e["variety"]],
        "Macro-F1 neutro": fmt(e["macro_f1"]["neutro"]), "Macro-F1 variedade": fmt(e["macro_f1"]["variedade"]),
        "Diferença": fmt(e["bootstrap"]["delta"], signed=True),
        "IC 95%": f"[{e['bootstrap']['ci_low']:+.3f}, {e['bootstrap']['ci_high']:+.3f}]",
        "Significativa": "sim" if e["bootstrap"]["significant"] else "não",
    } for e in effects])


def plot_models(comparisons: list[dict[str, Any]], path: Path) -> None:
    """Português vs. genérico: macro-F1 e Pearson de cada LLM em PT-BR e PT-PT (pergunta neutra)."""
    llms = [c for c in comparisons if c["prompt"] == "neutro"]
    fig = Figure(figsize=(6.4, 3.0))
    axes = fig.subplots(1, 2, sharey=True)
    shades = {"br": 0.45, "pt": 1.0}   # PT-BR mais claro, PT-PT na cor cheia do modelo
    for ax, (metric, title) in zip(axes, [("macro_f1", "Macro-F1 (6 emoções)"), ("pearson", "Pearson da intensidade")]):
        style_axes(ax)
        for i, c in enumerate(llms):
            for k, v in enumerate(("br", "pt")):
                value = c[metric][v]
                ax.bar(i + (k - 0.5) * 0.38, value, width=0.36, color=COLORS[c["model"]], alpha=shades[v],
                       label=VARIETY_NAMES[v] if i == 0 else None)
                ax.text(i + (k - 0.5) * 0.38, value + 0.01, f"{value:.3f}", ha="center", va="bottom",
                        fontsize=7, color=INK_SOFT)
        ax.set_xticks(range(len(llms)), [MODEL_NAMES[c["model"]] for c in llms], fontsize=9, color=INK)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_ylim(0, 0.7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)


def example_pairs(pairs: pd.DataFrame, mask: pd.Series, n: int, seed: int) -> pd.DataFrame:
    """Pares adaptados para mostrar no relatório: do subconjunto pedido, curtos e sem palavrões."""
    clean = pairs["text_br"].map(lambda t: mask_profanity(t) == t) & pairs["text_pt"].map(
        lambda t: mask_profanity(t) == t)
    short = pairs["text_br"].str.len().between(30, 140)
    chosen = pairs[mask.to_numpy() & clean & short]
    chosen = chosen.sample(min(n, len(chosen)), random_state=seed)
    return chosen[["text_br", "text_pt"]].rename(columns={"text_br": "PT-BR (original)", "text_pt": "PT-PT (AMALIA)"})


def run_variety(cfg: dict[str, Any], xlm: tuple, smoke: bool) -> None:
    """Os modelos nas duas versões dos mesmos textos → results/variedade/."""
    emotions = cfg["emotions"]
    encoder, common, threshold, _ = xlm
    out_dir = path_of(cfg, "study")
    all_pairs = load_pairs(cfg)
    ptvid = None if smoke else check_variety(cfg, all_pairs, out_dir)

    pairs = all_pairs[all_pairs["estado"] == "alterado"].reset_index(drop=True)
    subsets = {"alterados": pd.Series(True, index=pairs.index)}
    if ptvid is not None:
        found = pairs[["id"]].merge(ptvid, on="id", how="left")
        subsets["validados"] = (found["ptvid_br"] == "PT-BR") & (found["ptvid_pt"] == "PT-PT")
    if smoke:
        pairs = pairs.head(20)
        subsets = {k: m.head(20) for k, m in subsets.items()}
    cache_path = None if smoke else out_dir / "llm_raw.jsonl"
    texts = {"br": pairs["text_br"], "pt": pairs["text_pt"]}
    gold = pairs[emotions]
    logger.info("%d pares alterados · subconjuntos: %s", len(pairs), {k: int(m.sum()) for k, m in subsets.items()})

    # Previsões: preds[(modelo, pergunta)][variedade]. O XLM-EMO não tem pergunta ("-").
    preds = {("xlm_emo", "-"): {v: presence_from_probs(encoder.predict_proba(t.tolist()), emotions, threshold)
                                for v, t in texts.items()}}
    runs: list[dict[str, Any]] = [{"model": "xlm_emo", "threshold": threshold}]
    model_emotions = {"xlm_emo": common}
    for key, tag in cfg["llm"]["models"].items():   # um LLM de cada vez: o Ollama não troca de modelo a meio
        model_emotions[key] = emotions
        for prompt in cfg["llm"]["prompts"]:
            preds[(key, prompt)] = {}
            for variety, variety_texts in texts.items():
                pred, invalid, seconds = run_llm(pairs["id"], variety_texts, tag, prompt, variety, cfg, cache_path)
                preds[(key, prompt)][variety] = pred
                runs.append({"model": key, "ollama_model": tag, "prompt": prompt, "variety": variety,
                             "invalid_rate": invalid, "seconds_per_text": seconds})
                logger.info("%s · %s · %s · inválidas %.1f%% · %s s/texto", MODEL_NAMES[key], prompt,
                            VARIETY_NAMES[variety], 100 * invalid, fmt(seconds))
        unload(tag, cfg["llm"])   # liberta a GPU para o LLM seguinte

    # Comparações, em cada subconjunto
    comparisons, effects = [], []
    for subset, mask in subsets.items():
        g = gold[mask.to_numpy()].reset_index(drop=True)
        if len(g) < 10:
            logger.warning("Subconjunto %s com só %d pares: ignorado", subset, len(g))
            continue
        for (model, prompt), by_variety in preds.items():
            p = {v: df[mask.to_numpy()].reset_index(drop=True) for v, df in by_variety.items()}
            em = model_emotions[model]
            scores = {v: presence_scores(g, p[v], em) for v in p}
            comparisons.append({
                "subset": subset, "n": len(g), "model": model, "prompt": prompt, "emotions": em,
                "macro_f1": {v: s["macro_f1"] for v, s in scores.items()},
                "per_emotion": {v: s["per_emotion"] for v, s in scores.items()},
                "pearson": {v: (intensity_scores(g, p[v], em)["mean_pearson"] if model != "xlm_emo" else math.nan)
                            for v in p},
                "bootstrap": paired_bootstrap(g, p["br"], p["pt"], em, seed=cfg["seed"]),
                "consistency": consistency(p["br"], p["pt"], em),
            })
        for model in cfg["llm"]["models"]:
            for variety in texts:
                a = preds[(model, "neutro")][variety][mask.to_numpy()].reset_index(drop=True)
                b = preds[(model, "variedade")][variety][mask.to_numpy()].reset_index(drop=True)
                effects.append({
                    "subset": subset, "model": model, "variety": variety,
                    "macro_f1": {"neutro": presence_scores(g, a, emotions)["macro_f1"],
                                 "variedade": presence_scores(g, b, emotions)["macro_f1"]},
                    "bootstrap": paired_bootstrap(g, a, b, emotions, seed=cfg["seed"]),
                })

    main_subset = "validados" if any(c["subset"] == "validados" for c in comparisons) else "alterados"
    tables = {
        "tabela_variedade": (variety_table(comparisons), (
            "Macro-F1 da presença das emoções nas duas versões dos mesmos textos (XLM-EMO: 4 emoções; "
            "LLM: 6) e diferença PT-PT menos PT-BR, com intervalo de confiança de 95\\% (bootstrap emparelhado).")),
        "tabela_consistencia": (consistency_table(comparisons), (
            "Consistência entre as duas versões: \\% de textos com as mesmas emoções (e intensidades) "
            "e nº médio de emoções por texto.")),
        "tabela_pergunta": (prompt_table(effects), (
            "Efeito de dizer a variedade ao LLM: macro-F1 com a pergunta neutra e com a pergunta que "
            "indica a variedade.")),
    }
    for name, (table, _) in tables.items():
        logger.info("\n%s:\n%s", name, table.to_string(index=False))
    if smoke:
        logger.info("Ensaio rápido: resultados não gravados.")
        return

    predictions = pairs[["id", *emotions]].rename(columns={e: f"gold_{e}" for e in emotions})
    for (model, prompt), by_variety in preds.items():
        for variety, df in by_variety.items():
            prefix = f"{model}_{variety}" if prompt == "-" else f"{model}_{prompt}_{variety}"
            for e in model_emotions[model]:
                predictions[f"{prefix}_{e}"] = df[e].to_numpy()
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(
        {"runs": runs, "comparisons": comparisons, "prompt_effects": effects, "main_subset": main_subset},
        indent=2, ensure_ascii=False, default=float))
    save_tables(tables, out_dir, {"Pares", "Modelo", "Pergunta", "Variedade", "Significativa", "IC 95%"})
    plot_models([c for c in comparisons if c["subset"] == main_subset], out_dir / "modelos_variedade.pdf")
    examples = example_pairs(pairs, subsets[main_subset], 8, cfg["seed"])
    save_tables({"exemplos_adaptacao": (examples, (
        f"Exemplos de adaptação de PT-BR para PT-PT feita pelo AMALIA "
        f"(pares {SUBSET_NAMES[main_subset].lower()})."))}, out_dir, set(examples.columns))
    logger.info("Ficheiros gravados em %s (subconjunto principal: %s)", out_dir, main_subset)


# --- Principal --------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia o XLM-EMO e os LLM no BRIGHTER do Brasil e em PT-PT.")
    parser.add_argument("--parte", choices=["brasil", "variedade"], help="só uma das partes (por omissão, as duas)")
    parser.add_argument("--smoke", action="store_true", help="ensaio rápido com poucos textos, não grava nada")
    parser.add_argument("--revisao", action="store_true", help="resume a folha de revisão manual preenchida")
    args = parser.parse_args()

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    if args.revisao:
        review_summary(path_of(cfg, "study") / "revisao_manual.csv")
        return
    free_gpu(cfg)   # a GPU fica para o XLM-EMO e o PtVId, e depois para um LLM de cada vez
    xlm = load_encoder(cfg)
    if args.parte in (None, "brasil"):
        run_brazil(cfg, xlm, args.smoke)
    if args.parte in (None, "variedade"):
        run_variety(cfg, xlm, args.smoke)


if __name__ == "__main__":
    main()
