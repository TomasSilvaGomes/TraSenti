"""A experiência: dois modelos já prontos (sem treino) a reconhecer emoções em português.

Uso:
    uv run python run.py           # experiência completa (~20 min com GPU)
    uv run python run.py --smoke   # ensaio rápido com 30 textos, não grava nada

Para cada conjunto (mz = notícias de Moçambique, br = redes sociais do Brasil):
    1. XLM-EMO: escolhe o limiar de confiança na partição dev e avalia no teste
    2. LLM local (Qwen, o principal): dá a intensidade 0–3 das seis emoções a cada texto do teste
    3. Outros LLM de llm.other_models (por ex. a AMALIA), com o mesmo prompt, só para comparar
O LLM pode ser interrompido: as respostas ficam em results/llm_raw.jsonl e, ao voltar a
correr, continua de onde parou.

Grava em results/:
    metrics.json                 todas as métricas
    predictions_<conjunto>.csv   previsões de cada texto (o "id" liga ao texto em data/)
    dados.csv / .tex             tamanho dos conjuntos e frequência de cada emoção
    tabela_principal.csv / .tex  macro-F1 e Pearson de cada modelo em cada conjunto
    tabela_emocoes.csv / .tex    F1 por emoção
    f1_por_emocao.pdf            figura do F1 por emoção
    precisao_recall.pdf          precisão vs. recall de cada emoção (quem marca emoções a mais)
    prevalencia.pdf              % de textos com cada emoção: anotadores vs. cada modelo
    tabela_polaridade.csv / .tex polaridade (accuracy, macro-F1), Net Sentiment Score e magnitude
    polaridade.pdf               distribuição da polaridade e Net Sentiment Score
    intensidades.pdf             intensidade verdadeira vs. prevista por cada LLM (Brasil)
"""

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure  # desenha para ficheiro, sem abrir janelas

from analysis import POLARITIES, POLARITY_COLORS, net_sentiment_score, with_polarity
from common import ROOT, load_config, load_dataset, path_of, quiet_transformers, setup_logging
from encoder import EmotionEncoder, presence_from_probs
from evaluate import (
    intensity_confusion,
    intensity_scores,
    pearson,
    polarity_scores,
    presence_scores,
    to_latex,
)
from llm import analyze, parse_intensities

logger = logging.getLogger(__name__)

MODEL_NAMES = {"xlm_emo": "XLM-EMO", "llm": "Qwen", "amalia": "AMALIA"}
DATASET_NAMES = {"mz": "Moçambique", "br": "Brasil"}

# Cores (paleta categórica validada) e tinta do texto
COLORS = {"gold": "#8a8985", "xlm_emo": "#2a78d6", "llm": "#1baf7a", "amalia": "#eb6834"}
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list(
    "azuis", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


# --- Modelos ------------------------------------------------------------------

def choose_threshold(probs: pd.DataFrame, gold: pd.DataFrame, emotions: list[str],
                     thresholds: list[float]) -> tuple[float, dict[float, float]]:
    """Limiar do XLM-EMO com melhor macro-F1 na partição dev (em caso de empate, o menor)."""
    scores = {t: presence_scores(gold, presence_from_probs(probs, emotions, t), emotions)["macro_f1"]
              for t in thresholds}
    best = max(thresholds, key=lambda t: (scores[t], -t))
    return best, scores


def load_cache(path: Path) -> dict[str, str]:
    """Respostas do LLM já recebidas (chave -> resposta crua)."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["key"]: r["content"] for r in map(json.loads, lines) if r}


def run_llm(test: pd.DataFrame, dataset: str, cfg: dict[str, Any], cache_path: Path | None,
            ) -> tuple[pd.DataFrame, float, float]:
    """Intensidades do LLM para cada texto. Devolve (previsões, % inválidas, segundos/texto).

    Uma resposta inválida conta como "nenhuma emoção" (tudo a 0) e entra na taxa de inválidas.
    """
    emotions, model = cfg["emotions"], cfg["llm"]["ollama_model"]
    cache = load_cache(cache_path) if cache_path else {}
    rows, invalid, asked, start = [], 0, 0, time.perf_counter()
    out = cache_path.open("a", encoding="utf-8") if cache_path else None
    try:
        for i, (tweet_id, text) in enumerate(zip(test["id"], test["text"]), start=1):
            key = f"{model}|{dataset}|{tweet_id}"
            if key in cache:
                values = parse_intensities(cache[key], emotions)
            else:
                values, content = analyze(text, emotions, cfg["llm"], cfg["seed"])
                asked += 1
                if out:
                    out.write(json.dumps({"key": key, "content": content}, ensure_ascii=False) + "\n")
                    out.flush()
            if values is None:
                invalid += 1
                values = dict.fromkeys(emotions, 0)
            rows.append(values)
            if i % 250 == 0:
                logger.info("  LLM · %s · %d/%d textos", dataset, i, len(test))
    finally:
        if out:
            out.close()
    seconds = (time.perf_counter() - start) / max(asked, 1)
    return pd.DataFrame(rows, columns=emotions), invalid / max(len(test), 1), seconds


def sentiment_record(gold: pd.DataFrame, pred: pd.DataFrame, emotions: list[str],
                     has_intensity: bool) -> dict[str, Any]:
    """Polaridade, Net Sentiment Score e magnitude previstos, comparados com os anotadores.

    Sem intensidades nos anotadores (Moçambique), as previsões passam a 0/1 antes de calcular a
    polaridade, para os dois lados seguirem a mesma regra.
    """
    pred = pred[emotions] if has_intensity else (pred[emotions] > 0).astype(int)
    g, p = with_polarity(gold[emotions], emotions), with_polarity(pred.reset_index(drop=True), emotions)
    record = {
        "polarity": polarity_scores(g["polaridade"], p["polaridade"], POLARITIES),
        "nss_gold": net_sentiment_score(g["polaridade"]),
        "nss_pred": net_sentiment_score(p["polaridade"]),
        "polarity_share_pred": {k: float((p["polaridade"] == k).mean()) for k in POLARITIES},
        "polarity_share_gold": {k: float((g["polaridade"] == k).mean()) for k in POLARITIES},
    }
    if has_intensity:
        record["magnitude"] = {"gold_mean": float(g["magnitude"].mean()), "pred_mean": float(p["magnitude"].mean()),
                               "pearson": pearson(g["magnitude"].to_numpy(float), p["magnitude"].to_numpy(float))}
    return record


def llm_configs(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Uma configuração por LLM a avaliar: "llm" (o principal) e os de llm.other_models."""
    configs = {"llm": cfg}
    for key, model in (cfg["llm"].get("other_models") or {}).items():
        configs[key] = copy.deepcopy(cfg)
        configs[key]["llm"]["ollama_model"] = model
    return configs


# --- Tabelas e figuras --------------------------------------------------------

def fmt(value: float | None) -> str:
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.3f}"


def data_table(cfg: dict[str, Any], tests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tamanho de cada conjunto de teste e % de textos com cada emoção."""
    rows = []
    for name, test in tests.items():
        present = test[cfg["emotions"]] > 0
        row = {"Conjunto": DATASET_NAMES[name], "Textos": len(test),
               "Sem emoção": f"{100 * (~present.any(axis=1)).mean():.0f}%"}
        row |= {cfg["emotion_names"][e].capitalize(): f"{100 * present[e].mean():.0f}%"
                for e in cfg["emotions"]}
        rows.append(row)
    return pd.DataFrame(rows)


def main_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Uma linha por conjunto e modelo."""
    rows = []
    for r in records:
        rows.append({
            "Conjunto": DATASET_NAMES[r["dataset"]],
            "Modelo": MODEL_NAMES[r["model"]],
            "Macro-F1 (4 emoções)": fmt(r["presence_4"]["macro_f1"]),
            "Macro-F1 (6 emoções)": fmt(r.get("presence_6", {}).get("macro_f1")),
            "Pearson intensidade": fmt(r.get("intensity", {}).get("mean_pearson")),
        })
    return pd.DataFrame(rows)


def emotion_table(records: list[dict[str, Any]], cfg: dict[str, Any]) -> pd.DataFrame:
    """F1 por emoção: uma coluna por conjunto e modelo."""
    table = pd.DataFrame({"Emoção": [cfg["emotion_names"][e] for e in cfg["emotions"]]})
    for r in records:
        scores = r.get("presence_6", r["presence_4"])["per_emotion"]
        column = f"{DATASET_NAMES[r['dataset']]} · {MODEL_NAMES[r['model']]}"
        table[column] = [fmt(scores[e]["f1"]) if e in scores else "—" for e in cfg["emotions"]]
    return table


def polarity_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Polaridade (accuracy, macro-F1), Net Sentiment Score e magnitude, por conjunto e modelo."""
    rows = []
    for r in records:
        mag = r.get("magnitude", {})
        rows.append({
            "Conjunto": DATASET_NAMES[r["dataset"]],
            "Modelo": MODEL_NAMES[r["model"]],
            "Accuracy polaridade": fmt(r["polarity"]["accuracy"]),
            "Macro-F1 polaridade": fmt(r["polarity"]["macro_f1"]),
            "NSS anotadores": f"{r['nss_gold']:+.0f}",
            "NSS modelo": f"{r['nss_pred']:+.0f}",
            "Magnitude real": fmt(mag.get("gold_mean")),
            "Magnitude prevista": fmt(mag.get("pred_mean")),
        })
    return pd.DataFrame(rows)


def plot_polarity(records: list[dict[str, Any]], path: Path) -> None:
    """Distribuição da polaridade (barras empilhadas) e Net Sentiment Score, anotadores vs. modelos."""
    datasets = list(dict.fromkeys(r["dataset"] for r in records))
    fig = Figure(figsize=(5.2 * len(datasets), 3.0))
    axes = fig.subplots(1, len(datasets), squeeze=False)[0]
    for ax, dataset in zip(axes, datasets):
        group = [r for r in records if r["dataset"] == dataset]
        bars = [("Anotadores", group[0]["polarity_share_gold"], group[0]["nss_gold"])]
        bars += [(MODEL_NAMES[r["model"]], r["polarity_share_pred"], r["nss_pred"]) for r in group]
        for y, (label, shares, nss) in enumerate(reversed(bars)):
            left = 0.0
            for p in POLARITIES:
                width = 100 * shares[p]
                ax.barh(y, width, left=left, color=POLARITY_COLORS[p], height=0.6,
                        label=p if y == 0 else None)
                if width >= 8:
                    ax.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center", fontsize=7,
                            color="white")
                left += width
            ax.text(102, y, f"NSS {nss:+.0f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)], fontsize=9, color=INK)
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(colors=INK_SOFT, labelsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel("% dos textos", fontsize=9, color=INK_SOFT)
        ax.set_title(DATASET_NAMES[dataset], fontsize=10, color=INK)
    bottom_legend(fig, axes[0])
    fig.savefig(path)


def bottom_legend(fig: Figure, ax) -> None:
    """Uma só legenda por baixo dos painéis, para não tapar as barras."""
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=len(unique), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_f1(records: list[dict[str, Any]], cfg: dict[str, Any], path: Path) -> None:
    """F1 por emoção, um painel por conjunto, uma barra por modelo."""
    emotions = cfg["emotions"]
    datasets = list(dict.fromkeys(r["dataset"] for r in records))
    fig = Figure(figsize=(4.6 * len(datasets), 3.4))
    axes = fig.subplots(1, len(datasets), squeeze=False, sharey=True)[0]
    for ax, dataset in zip(axes, datasets):
        style_axes(ax)
        group = [x for x in records if x["dataset"] == dataset]
        width = 0.8 / len(group)
        for k, r in enumerate(group):
            scores = r.get("presence_6", r["presence_4"])["per_emotion"]
            xs = [i + (k - (len(group) - 1) / 2) * width for i, e in enumerate(emotions) if e in scores]
            ys = [scores[e]["f1"] for e in emotions if e in scores]
            ax.bar(xs, ys, width=width, color=COLORS[r["model"]], label=MODEL_NAMES[r["model"]])
        ax.set_xticks(range(len(emotions)), [cfg["emotion_names"][e] for e in emotions],
                      fontsize=9, color=INK_SOFT)
        ax.set_title(DATASET_NAMES[dataset], fontsize=10, color=INK)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("F1 no teste", fontsize=10, color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def plot_precision_recall(records: list[dict[str, Any]], cfg: dict[str, Any], path: Path) -> None:
    """Precisão vs. recall de cada emoção: em cima à esquerda = marca pouco e acerta; em baixo
    à direita = marca muito e erra muito (vê emoções a mais). Linhas cinzentas = F1 constante."""
    import numpy as np

    datasets = list(dict.fromkeys(r["dataset"] for r in records))
    fig = Figure(figsize=(4.4 * len(datasets), 4.2))
    axes = fig.subplots(1, len(datasets), squeeze=False, sharey=True)[0]
    grid = np.linspace(0.01, 1, 200)
    for ax, dataset in zip(axes, datasets):
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for f1 in (0.2, 0.4, 0.6, 0.8):   # curvas de F1 constante: P = F1·R / (2R − F1)
            recall = grid[grid > f1 / 2 + 1e-3]
            ax.plot(recall, f1 * recall / (2 * recall - f1), color=GRID, linewidth=0.8, zorder=0)
            ax.text(1.0, f1 / (2 - f1), f"F1={f1}", fontsize=7, color=INK_SOFT, ha="right", va="bottom")
        for r in (x for x in records if x["dataset"] == dataset):
            scores = r.get("presence_6", r["presence_4"])["per_emotion"]
            for e, s in scores.items():
                ax.scatter(s["recall"], s["precision"], s=36, color=COLORS[r["model"]], zorder=3,
                           label=MODEL_NAMES[r["model"]])
                ax.annotate(cfg["emotion_names"][e], (s["recall"], s["precision"]), xytext=(4, 3),
                            textcoords="offset points", fontsize=7, color=INK_SOFT)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall (das emoções reais, quantas apanha)", fontsize=9, color=INK)
        ax.set_title(DATASET_NAMES[dataset], fontsize=10, color=INK)
    axes[0].set_ylabel("Precisão (das que marca, quantas estão certas)", fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)


def plot_prevalence(records: list[dict[str, Any]], tests: dict[str, pd.DataFrame], cfg: dict[str, Any],
                    path: Path) -> None:
    """% de textos com cada emoção segundo os anotadores e segundo cada modelo."""
    emotions = cfg["emotions"]
    fig = Figure(figsize=(4.6 * len(tests), 3.4))
    axes = fig.subplots(1, len(tests), squeeze=False, sharey=True)[0]
    for ax, (dataset, test) in zip(axes, tests.items()):
        style_axes(ax)
        series = [("gold", "Anotadores", {e: float((test[e] > 0).mean()) for e in emotions})]
        series += [(r["model"], MODEL_NAMES[r["model"]], r["predicted_share"])
                   for r in records if r["dataset"] == dataset and "predicted_share" in r]
        width = 0.8 / len(series)
        for k, (key, label, share) in enumerate(series):
            xs = [i + (k - (len(series) - 1) / 2) * width for i, e in enumerate(emotions) if e in share]
            ax.bar(xs, [100 * share[e] for e in emotions if e in share], width=width, color=COLORS[key],
                   label=label)
        ax.set_xticks(range(len(emotions)), [cfg["emotion_names"][e] for e in emotions],
                      fontsize=9, color=INK_SOFT)
        ax.set_title(DATASET_NAMES[dataset], fontsize=10, color=INK)
    axes[0].set_ylabel("% dos textos com a emoção", fontsize=10, color=INK)
    bottom_legend(fig, axes[0])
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


# --- Principal ----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia o XLM-EMO e o LLM no BRIGHTER.")
    parser.add_argument("--smoke", action="store_true", help="ensaio rápido, 30 textos, não grava nada")
    args = parser.parse_args()

    setup_logging()
    quiet_transformers()
    cfg = load_config()
    emotions = cfg["emotions"]
    out_dir = path_of(cfg, "results")
    encoder = EmotionEncoder.load(ROOT / cfg["paths"]["models"] / cfg["encoder"]["folder"],
                                  cfg["encoder"]["batch_size"], cfg["encoder"]["max_length"])
    common = [e for e in emotions if e in encoder.labels]  # as 4 que os dois modelos conhecem
    logger.info("Dispositivo: %s · LLM: %s · emoções do XLM-EMO: %s",
                encoder.device, cfg["llm"]["ollama_model"], common)

    records, tests, intensity_matrices = [], {}, {}
    for name, spec in cfg["datasets"].items():
        dev, test = load_dataset(cfg, name, "dev"), load_dataset(cfg, name, "test")
        if args.smoke:
            dev, test = dev.sample(30, random_state=0), test.sample(30, random_state=0)
        tests[name] = test
        predictions = test[["id", *emotions]].rename(columns={e: f"gold_{e}" for e in emotions})

        # Modelo 1: XLM-EMO
        start = time.perf_counter()
        threshold, by_threshold = choose_threshold(
            encoder.predict_proba(dev["text"].tolist()), dev, common, cfg["encoder"]["thresholds"])
        probs = encoder.predict_proba(test["text"].tolist())
        enc_pred = presence_from_probs(probs, emotions, threshold)
        records.append({
            "model": "xlm_emo", "dataset": name, "n_test": len(test), "threshold": threshold,
            "dev_macro_f1_by_threshold": by_threshold,
            "seconds_per_text": (time.perf_counter() - start) / (len(dev) + len(test)),
            "presence_4": presence_scores(test, enc_pred, common),
        })
        for label in encoder.labels:
            predictions[f"xlm_emo_p_{label}"] = probs[label].round(4).to_numpy()
        for e in common:
            predictions[f"xlm_emo_{e}"] = enc_pred[e].to_numpy()
        logger.info("XLM-EMO · %s · limiar %.1f · macro-F1 (4) %.3f",
                    name, threshold, records[-1]["presence_4"]["macro_f1"])

        records[-1]["predicted_share"] = {e: float(enc_pred[e].mean()) for e in common}
        records[-1] |= sentiment_record(test, enc_pred, emotions, spec["has_intensity"])

        # Modelo 2: LLM local (o principal e os outros, todos com o mesmo prompt)
        for key, model_cfg in llm_configs(cfg).items():
            llm_pred, invalid, seconds = run_llm(
                test, name, model_cfg, None if args.smoke else out_dir / "llm_raw.jsonl")
            record = {
                "model": key, "ollama_model": model_cfg["llm"]["ollama_model"], "dataset": name,
                "n_test": len(test), "invalid_rate": invalid, "seconds_per_text": seconds,
                "presence_4": presence_scores(test, llm_pred, common),
                "presence_6": presence_scores(test, llm_pred, emotions),
                "predicted_share": {e: float((llm_pred[e] > 0).mean()) for e in emotions},
                **sentiment_record(test, llm_pred, emotions, spec["has_intensity"]),
            }
            if spec["has_intensity"]:
                record["intensity"] = intensity_scores(test, llm_pred, emotions)
                record["intensity_confusion"] = intensity_confusion(test, llm_pred, emotions)
                intensity_matrices[key] = record["intensity_confusion"]
            records.append(record)
            for e in emotions:
                predictions[f"{key}_{e}"] = llm_pred[e].to_numpy()
            logger.info("%s · %s · macro-F1 (4) %.3f · (6) %.3f · inválidas %.1f%% · %.2f s/texto%s",
                        MODEL_NAMES[key], name, record["presence_4"]["macro_f1"],
                        record["presence_6"]["macro_f1"], 100 * invalid, seconds,
                        f" · Pearson {record['intensity']['mean_pearson']:.3f}" if "intensity" in record else "")
        if not args.smoke:
            predictions.to_csv(out_dir / f"predictions_{name}.csv", index=False)

    tables = {
        "dados": (data_table(cfg, tests), "Conjuntos de teste: tamanho e % de textos com cada emoção."),
        "tabela_principal": (main_table(records), ("Resultados no teste (macro-F1 da presença das "
                                                   "emoções e Pearson médio da intensidade).")),
        "tabela_emocoes": (emotion_table(records, cfg), "F1 da presença de cada emoção no teste."),
        "tabela_polaridade": (polarity_table(records), ("Polaridade derivada das emoções (accuracy e "
                                                        "macro-F1), Net Sentiment Score e magnitude média.")),
    }
    for name, (table, _) in tables.items():
        logger.info("\n%s:\n%s", name, table.to_string(index=False))
    if args.smoke:
        logger.info("\nEnsaio rápido: resultados não gravados.")
        return

    (out_dir / "metrics.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    for name, (table, caption) in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
        (out_dir / f"{name}.tex").write_text(
            to_latex(table, caption, f"tab:{name}", {"Conjunto", "Modelo", "Emoção"}), encoding="utf-8")
    plot_f1(records, cfg, out_dir / "f1_por_emocao.pdf")
    plot_precision_recall(records, cfg, out_dir / "precisao_recall.pdf")
    plot_prevalence(records, tests, cfg, out_dir / "prevalencia.pdf")
    plot_polarity(records, out_dir / "polaridade.pdf")
    if intensity_matrices:
        plot_intensity(intensity_matrices, out_dir / "intensidades.pdf")
    logger.info("\nFicheiros gravados em %s", out_dir.relative_to(ROOT))


if __name__ == "__main__":
    main()
