"""Experiência 05: junta os resultados de todas as experiências para o relatório.

Uso:
    uv run python -m experiments.05_compare.run

Lê os metrics.json das experiências 01 a 04 (as que já existirem) e grava nesta pasta:
    tabela_principal.csv / .tex     macro-F1 e F1 ponderado de cada abordagem e regime
    custo_variedade.csv / .tex      quanto se perde ao treinar com dados do Brasil
    matrizes_confusao.pdf           melhor configuração de cada abordagem, no teste MZ
    curva_aprendizagem.pdf          macro-F1 conforme a quantidade de dados de Moçambique
Os .tex usam o pacote booktabs (\\usepackage{booktabs}).
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure  # desenha para ficheiro, sem abrir janelas

from common import ROOT, load_config, setup_logging

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
EXPERIMENTS = ROOT / "experiments"
MAIN_EXPERIMENTS = ["01_baseline", "02_encoder", "03_llm"]

# Nomes legíveis para as tabelas e figuras
MODEL_NAMES = {"xlmr_twitter": "XLM-R Twitter", "bertimbau": "BERTimbau"}
REGIME_NAMES = {
    "br": "Treino BR", "mz": "Treino MZ", "br_mz": "Treino BR+MZ",
    "zero_shot": "Zero-shot", "few_shot": "Few-shot",
}
TEXT_COLUMNS = {"Abordagem", "Regime"}
LABEL_NAMES = {"negative": "negativo", "neutral": "neutro", "positive": "positivo"}

# Cores (paleta categórica validada) e tinta do texto
COLORS = {"baseline": "#2a78d6", "encoder": "#eb6834", "llm": "#1baf7a"}
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list(
    "azuis", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


# --- Ler resultados -----------------------------------------------------------

def load_records(names: list[str]) -> list[dict[str, Any]]:
    """Lê os metrics.json das experiências indicadas; avisa das que faltam."""
    records = []
    for name in names:
        path = EXPERIMENTS / name / "metrics.json"
        if path.exists():
            records.extend(json.loads(path.read_text(encoding="utf-8")))
        else:
            logger.warning("Falta %s: corre  uv run python -m experiments.%s.run", name, name)
    return records


def approach_name(record: dict[str, Any]) -> str:
    """Nome curto da abordagem de uma corrida."""
    if record["experiment"] == "01_baseline":
        return "TF-IDF + RL"
    if record["experiment"] == "02_encoder":
        return MODEL_NAMES.get(record["model"], record["model"])
    return f"LLM ({record['model']})"


def approach_family(record: dict[str, Any]) -> str:
    """Família da abordagem, para escolher a cor nas figuras."""
    return {"01_baseline": "baseline", "02_encoder": "encoder", "03_llm": "llm"}[record["experiment"]]


# --- Tabelas ------------------------------------------------------------------

def fmt(mean: float, std: float, latex: bool = False) -> str:
    """'0.545 ± 0.012' (ou só '0.545' quando há uma corrida e o desvio não existe)."""
    if pd.isna(std):
        return f"{mean:.3f}"
    sep = r" $\pm$ " if latex else " ± "
    return f"{mean:.3f}{sep}{std:.3f}"


def main_table(records: list[dict[str, Any]], latex: bool = False) -> pd.DataFrame:
    """Uma linha por abordagem e regime; colunas com as métricas nos dois testes."""
    df = pd.DataFrame(records)
    df["Abordagem"] = [approach_name(r) for r in records]
    df["Regime"] = df["regime"].map(REGIME_NAMES).fillna(df["regime"])
    stats = (df.groupby(["Abordagem", "Regime", "test_set"], sort=False)
               .agg(macro=("macro_f1", "mean"), macro_std=("macro_f1", "std"),
                    weighted=("weighted_f1", "mean"), runs=("macro_f1", "size"))
               .reset_index())

    rows = []
    for (approach, regime), group in stats.groupby(["Abordagem", "Regime"], sort=False):
        by_test = group.set_index("test_set")
        row = {"Abordagem": approach, "Regime": regime, "Corridas": int(by_test["runs"].iloc[0])}
        if "mz" in by_test.index:
            row["Macro-F1 (MZ)"] = fmt(by_test.at["mz", "macro"], by_test.at["mz", "macro_std"], latex)
            row["F1 ponderado (MZ)"] = f"{by_test.at['mz', 'weighted']:.3f}"
        if "br" in by_test.index:
            row["Macro-F1 (BR)"] = fmt(by_test.at["br", "macro"], by_test.at["br", "macro_std"], latex)
        rows.append(row)
    return pd.DataFrame(rows)


def variety_cost(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Diferença de macro-F1 no teste MZ entre regimes de treino, por abordagem.

    - custo da variedade = F1(treino MZ) − F1(treino BR)
    - ganho de juntar BR  = F1(treino BR+MZ) − F1(treino MZ)
    """
    df = pd.DataFrame(records)
    df["Abordagem"] = [approach_name(r) for r in records]
    mz_test = df[(df["test_set"] == "mz") & df["regime"].isin(["br", "mz", "br_mz"])]
    means = (mz_test.groupby(["Abordagem", "regime"], sort=False)["macro_f1"].mean()
                    .unstack("regime").reindex(columns=["br", "mz", "br_mz"]))
    result = pd.DataFrame({
        "Treino BR": means["br"],
        "Treino MZ": means["mz"],
        "Custo da variedade": means["mz"] - means["br"],
        "Ganho de juntar BR": means["br_mz"] - means["mz"],
    })
    return result.round(3).reset_index()


LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_",
                 "#": r"\#", "{": r"\{", "}": r"\}"}


def latex_escape(text: str) -> str:
    """Escapa os caracteres especiais do LaTeX, letra a letra.

    O que está entre $...$ é matemática (por ex. $\\pm$) e fica intacto.
    """
    parts = str(text).split("$")
    parts[::2] = ["".join(LATEX_SPECIAL.get(ch, ch) for ch in part) for part in parts[::2]]
    return "$".join(parts)


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Tabela LaTeX simples com booktabs, pronta a colar no relatório."""
    # Texto à esquerda, números (mesmo já formatados como texto) à direita
    align = "".join("l" if c in TEXT_COLUMNS else "r" for c in df.columns)
    header = " & ".join(latex_escape(c) for c in df.columns) + r" \\"
    body = [" & ".join("--" if pd.isna(v) else latex_escape(v) for v in row) + r" \\"
            for row in df.itertuples(index=False)]
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}", r"\toprule", header, r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


# --- Figuras ------------------------------------------------------------------

def style_axes(ax) -> None:
    """Eixos discretos: grelha clara, sem caixa à volta."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_confusions(records: list[dict[str, Any]], labels: list[str], path: Path) -> None:
    """Matriz de confusão (em % de cada classe verdadeira) da melhor configuração de cada
    abordagem no teste MZ. Com várias sementes, as matrizes são somadas."""
    df = pd.DataFrame(records)
    df = df[df["test_set"] == "mz"].copy()
    df["Abordagem"] = [approach_name(r) for r in df.to_dict("records")]
    panels = []
    for approach, group in df.groupby("Abordagem", sort=False):
        best_regime = group.groupby("regime")["macro_f1"].mean().idxmax()
        chosen = group[group["regime"] == best_regime]
        total = sum(pd.DataFrame(m).to_numpy() for m in chosen["confusion"])
        panels.append((approach, REGIME_NAMES.get(best_regime, best_regime), total,
                       chosen["macro_f1"].mean()))

    fig = Figure(figsize=(3.3 * len(panels), 3.4))
    axes = fig.subplots(1, len(panels), squeeze=False)
    names = [LABEL_NAMES.get(lb, lb) for lb in labels]
    for ax, (approach, regime, matrix, macro) in zip(axes[0], panels):
        rates = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(rates, cmap=BLUES, vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                color = "white" if rates[i, j] > 0.55 else INK
                ax.text(j, i, f"{100 * rates[i, j]:.0f}%", ha="center", va="center",
                        fontsize=10, color=color)
        ax.set_xticks(range(len(labels)), names, fontsize=9, color=INK_SOFT)
        ax.set_yticks(range(len(labels)), names, fontsize=9, color=INK_SOFT)
        ax.set_xlabel("Previsto", fontsize=9, color=INK_SOFT)
        ax.set_title(f"{approach}\n{regime} · macro-F1 {macro:.3f}", fontsize=10, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_ylabel("Verdadeiro", fontsize=9, color=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path)


def plot_learning_curve(curve: list[dict[str, Any]], reference: list[dict[str, Any]],
                        path: Path) -> None:
    """Macro-F1 no teste MZ conforme o nº de tweets de treino, com o LLM como referência."""
    df = pd.DataFrame(curve)
    fig = Figure(figsize=(6.5, 3.8))
    ax = fig.subplots()
    style_axes(ax)
    markers = {"baseline": "o", "encoder": "s"}

    stats = df.groupby(["approach", "n_train"])["macro_f1"].agg(["mean", "std"]).reset_index()
    for approach, group in stats.groupby("approach", sort=False):
        family = "baseline" if approach == "baseline" else "encoder"
        name = "TF-IDF + RL" if approach == "baseline" else MODEL_NAMES.get(approach, approach)
        ax.errorbar(group["n_train"], group["mean"], yerr=group["std"].fillna(0),
                    color=COLORS[family], marker=markers[family], markersize=6, linewidth=2,
                    capsize=3, label=name)
        last = group.iloc[-1]
        ax.annotate(name, (last["n_train"], last["mean"]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)

    # LLM (sem treino): linhas horizontais de referência
    llm = [r for r in reference if r["experiment"] == "03_llm" and r["test_set"] == "mz"]
    for record, dash in zip(sorted(llm, key=lambda r: r["regime"], reverse=True), ["--", ":"]):
        name = f"LLM {REGIME_NAMES[record['regime']].lower()}"
        ax.axhline(record["macro_f1"], color=COLORS["llm"], linestyle=dash, linewidth=2, label=name)
        ax.annotate(name, (df["n_train"].max(), record["macro_f1"]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)

    ax.set_xlabel("Tweets de treino de Moçambique", fontsize=10, color=INK)
    ax.set_ylabel("Macro-F1 no teste MZ", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


# --- Principal ----------------------------------------------------------------

def main() -> None:
    setup_logging()
    cfg = load_config()
    records = load_records(MAIN_EXPERIMENTS)
    if not records:
        logger.warning("Ainda não há resultados para comparar.")
        return

    table = main_table(records)
    table.to_csv(HERE / "tabela_principal.csv", index=False)
    (HERE / "tabela_principal.tex").write_text(to_latex(
        main_table(records, latex=True),
        "Resultados no teste (média $\\pm$ desvio entre sementes).", "tab:principal"))
    logger.info("Tabela principal:\n%s", table.to_string(index=False))

    cost = variety_cost(records)
    if not cost.empty:
        cost.to_csv(HERE / "custo_variedade.csv", index=False)
        (HERE / "custo_variedade.tex").write_text(to_latex(
            cost, "Macro-F1 no teste MZ e custo da variedade.", "tab:custo"))
        logger.info("\nCusto da variedade:\n%s", cost.to_string(index=False))

    plot_confusions(records, cfg["labels"], HERE / "matrizes_confusao.pdf")
    curve = load_records(["04_learning_curve"])
    if curve:
        plot_learning_curve(curve, records, HERE / "curva_aprendizagem.pdf")
    logger.info("\nFicheiros gravados em %s", HERE.relative_to(ROOT))


if __name__ == "__main__":
    main()
