"""Métricas usadas no relatório (as mesmas da SemEval-2025 Task 11).

- Presença de cada emoção (está ou não está no texto): F1 por emoção e macro-F1
  (média simples do F1 das emoções). Também o micro-F1, que conta todas as decisões juntas.
- Intensidade (0–3): correlação de Pearson por emoção e a sua média.
- Polaridade derivada das emoções (positivo, negativo, misto, neutro): accuracy e macro-F1.

Para comparar as duas versões do mesmo texto (PT-BR e PT-PT):
- diferença de macro-F1 entre as versões, com intervalo de confiança de 95% por bootstrap
  emparelhado (os mesmos textos são reamostrados nas duas versões);
- consistência: em quantos textos o modelo dá a mesma resposta nas duas versões.
"""

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def presence_scores(gold: pd.DataFrame, pred: pd.DataFrame, emotions: list[str]) -> dict[str, Any]:
    """F1 da presença de cada emoção. Uma intensidade > 0 conta como "presente"."""
    g = (gold[emotions].to_numpy() > 0).astype(int)
    p = (pred[emotions].to_numpy() > 0).astype(int)
    per_emotion = {
        e: {
            "precision": float(precision_score(g[:, i], p[:, i], zero_division=0)),
            "recall": float(recall_score(g[:, i], p[:, i], zero_division=0)),
            "f1": float(f1_score(g[:, i], p[:, i], zero_division=0)),
            "support": int(g[:, i].sum()),
        }
        for i, e in enumerate(emotions)
    }
    return {
        "macro_f1": float(np.mean([s["f1"] for s in per_emotion.values()])),
        "micro_f1": float(f1_score(g.ravel(), p.ravel(), zero_division=0)),
        # Accuracy de cada decisão (emoção × texto) e do texto inteiro (todas as emoções certas)
        "accuracy": float((g == p).mean()),
        "exact_match": float((g == p).all(axis=1).mean()),
        "per_emotion": per_emotion,
    }


def polarity_scores(gold: pd.Series, pred: pd.Series, labels: list[str]) -> dict[str, Any]:
    """Accuracy, macro-F1 e matriz de confusão da polaridade (positivo, negativo, misto, neutro)."""
    present = [lb for lb in labels if lb in set(gold) | set(pred)]
    per_class = f1_score(gold, pred, labels=present, average=None, zero_division=0)
    return {
        "accuracy": float((gold.to_numpy() == pred.to_numpy()).mean()),
        "macro_f1": float(np.mean(per_class)),
        "f1_per_class": {lb: float(f) for lb, f in zip(present, per_class)},
        "confusion": confusion_matrix(gold, pred, labels=labels).tolist(),
    }


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Correlação de Pearson; NaN se uma das séries for constante (a correlação não existe)."""
    if np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def intensity_scores(gold: pd.DataFrame, pred: pd.DataFrame, emotions: list[str]) -> dict[str, Any]:
    """Pearson entre a intensidade verdadeira e a prevista, por emoção, e a média."""
    per_emotion = {e: pearson(gold[e].to_numpy(float), pred[e].to_numpy(float)) for e in emotions}
    valid = [r for r in per_emotion.values() if not math.isnan(r)]
    return {"mean_pearson": float(np.mean(valid)) if valid else math.nan, "pearson": per_emotion}


def intensity_confusion(gold: pd.DataFrame, pred: pd.DataFrame, emotions: list[str]) -> list[list[int]]:
    """Matriz 4×4 (linha = intensidade verdadeira 0–3, coluna = prevista), todas as emoções juntas."""
    matrix = np.zeros((4, 4), dtype=int)
    for e in emotions:
        for t, p in zip(gold[e].astype(int), pred[e].astype(int)):
            matrix[t, p] += 1
    return matrix.tolist()


LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_",
                 "#": r"\#", "{": r"\{", "}": r"\}"}


def latex_escape(text: Any) -> str:
    """Escapa os caracteres especiais do LaTeX (o que está entre $...$ fica intacto)."""
    parts = str(text).split("$")
    parts[::2] = ["".join(LATEX_SPECIAL.get(ch, ch) for ch in part) for part in parts[::2]]
    return "$".join(parts)


def to_latex(df: pd.DataFrame, caption: str, label: str, text_columns: set[str]) -> str:
    """Tabela LaTeX simples com booktabs (\\usepackage{booktabs}), pronta a colar no relatório."""
    align = "".join("l" if c in text_columns else "r" for c in df.columns)
    header = " & ".join(latex_escape(c) for c in df.columns) + r" \\"
    body = [" & ".join(latex_escape(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    return "\n".join([
        r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}", r"\toprule", header, r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


# --- Comparar as duas versões do mesmo texto --------------------------------------

def macro_f1_matrix(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Macro-F1 da presença para matrizes 0/1 (..., textos, emoções). Rápido, para o bootstrap.

    Igual ao do scikit-learn: uma emoção sem verdadeiros nem previstos positivos tem F1 = 0.
    """
    tp = (gold & pred).sum(axis=-2)
    fp = (~gold & pred).sum(axis=-2)
    fn = (gold & ~pred).sum(axis=-2)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(denom.shape, dtype=float), where=denom > 0)
    return f1.mean(axis=-1)


def paired_bootstrap(gold: pd.DataFrame, pred_a: pd.DataFrame, pred_b: pd.DataFrame, emotions: list[str],
                     n_resamples: int = 1000, seed: int = 42) -> dict[str, float]:
    """Macro-F1(b) − macro-F1(a), com intervalo de confiança de 95% por bootstrap emparelhado.

    Em cada reamostra escolhem-se os mesmos textos para as duas versões, por isso o intervalo mede
    só a diferença entre elas. Se o intervalo não contém o 0, a diferença é significativa (5%).
    """
    g = gold[emotions].to_numpy() > 0
    a = pred_a[emotions].to_numpy() > 0
    b = pred_b[emotions].to_numpy() > 0
    delta = float(macro_f1_matrix(g, b) - macro_f1_matrix(g, a))
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_resamples, len(g)))
    deltas = macro_f1_matrix(g[idx], b[idx]) - macro_f1_matrix(g[idx], a[idx])
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": delta, "ci_low": float(low), "ci_high": float(high),
            "significant": bool(low > 0 or high < 0)}


def consistency(pred_a: pd.DataFrame, pred_b: pd.DataFrame, emotions: list[str]) -> dict[str, Any]:
    """Quanto muda a resposta de um modelo entre as duas versões do mesmo texto.

    - same_presence: % de textos com exatamente as mesmas emoções presentes;
    - same_intensity: % de textos com exatamente as mesmas intensidades;
    - flip_rate: por emoção, % de textos em que a emoção aparece numa versão e não na outra;
    - mean_abs_diff: diferença média de intensidade (0–3) por emoção e texto;
    - emotions_per_text: nº médio de emoções presentes em cada versão (a vê mais ou menos emoções?).
    """
    a, b = pred_a[emotions].to_numpy(), pred_b[emotions].to_numpy()
    pa, pb = a > 0, b > 0
    return {
        "same_presence": float((pa == pb).all(axis=1).mean()),
        "same_intensity": float((a == b).all(axis=1).mean()),
        "flip_rate": {e: float((pa[:, i] != pb[:, i]).mean()) for i, e in enumerate(emotions)},
        "mean_abs_diff": float(np.abs(a - b).mean()),
        "emotions_per_text": {"a": float(pa.sum(axis=1).mean()), "b": float(pb.sum(axis=1).mean())},
    }
