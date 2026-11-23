"""Testes das partes das experiências 04 e 05 que não precisam de modelos."""

import importlib

import pandas as pd
import pytest

# As pastas começam por um número, por isso os imports são feitos assim
curve = importlib.import_module("experiments.04_learning_curve.run")
compare = importlib.import_module("experiments.05_compare.run")


# --- 04: curva de aprendizagem -------------------------------------------------

def test_stratified_fraction_keeps_class_proportions() -> None:
    df = pd.DataFrame({"text": [str(i) for i in range(100)],
                       "label": ["negative"] * 20 + ["neutral"] * 60 + ["positive"] * 20})

    sample = curve.stratified_fraction(df, 0.5, seed=1)

    assert sample["label"].value_counts().to_dict() == {"neutral": 30, "negative": 10, "positive": 10}


def test_stratified_fraction_full_returns_everything() -> None:
    df = pd.DataFrame({"text": ["a", "b"], "label": ["neutral", "positive"]})
    assert len(curve.stratified_fraction(df, 1.0, seed=1)) == 2


# --- 05: comparação ------------------------------------------------------------

def record(experiment: str, regime: str, test_set: str, macro: float, **extra) -> dict:
    return {"experiment": experiment, "regime": regime, "test_set": test_set,
            "macro_f1": macro, "weighted_f1": macro, **extra}


RECORDS = [
    record("01_baseline", "br", "mz", 0.40),
    record("01_baseline", "mz", "mz", 0.55),
    record("01_baseline", "br_mz", "mz", 0.56),
    record("02_encoder", "mz", "mz", 0.60, model="xlmr_twitter", seed=1),
    record("02_encoder", "mz", "mz", 0.64, model="xlmr_twitter", seed=2),
    record("03_llm", "zero_shot", "mz", 0.50, model="qwen"),
]


def test_main_table_shows_mean_and_std_across_seeds() -> None:
    table = compare.main_table(RECORDS).set_index(["Abordagem", "Regime"])

    assert table.at[("XLM-R Twitter", "Treino MZ"), "Macro-F1 (MZ)"] == "0.620 ± 0.028"
    assert table.at[("XLM-R Twitter", "Treino MZ"), "Corridas"] == 2
    # Uma só corrida: sem desvio
    assert table.at[("TF-IDF + RL", "Treino BR"), "Macro-F1 (MZ)"] == "0.400"
    assert table.at[("LLM (qwen)", "Zero-shot"), "Macro-F1 (MZ)"] == "0.500"


def test_variety_cost_is_mz_minus_br() -> None:
    cost = compare.variety_cost(RECORDS).set_index("Abordagem")

    assert cost.at["TF-IDF + RL", "Custo da variedade"] == pytest.approx(0.15)
    assert cost.at["TF-IDF + RL", "Ganho de juntar BR"] == pytest.approx(0.01)


@pytest.mark.parametrize(("text", "expected"), [
    ("TF-IDF + RL", "TF-IDF + RL"),
    ("br_mz & 50%", r"br\_mz \& 50\%"),
    (r"0.5 $\pm$ 0.1", r"0.5 $\pm$ 0.1"),   # matemática fica intacta
    ("a\\b", r"a\textbackslash{}b"),
])
def test_latex_escape(text: str, expected: str) -> None:
    assert compare.latex_escape(text) == expected


def test_to_latex_builds_a_booktabs_table() -> None:
    latex = compare.to_latex(pd.DataFrame({"Regime": ["br_mz"], "F1": [0.5]}), "Legenda", "tab:x")

    assert r"\toprule" in latex and r"\bottomrule" in latex
    assert r"br\_mz & 0.5 \\" in latex
    assert r"\begin{tabular}{lr}" in latex
