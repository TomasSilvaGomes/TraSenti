"""Testes das métricas que comparam as duas versões do mesmo texto."""

import numpy as np
import pandas as pd
import pytest

from experiencias.evaluate import consistency, macro_f1_matrix, paired_bootstrap, presence_scores

EMOTIONS = ["anger", "joy", "fear"]


def frame(rows: list[list[int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=EMOTIONS)


def test_fast_macro_f1_matches_scikit_learn() -> None:
    rng = np.random.default_rng(0)
    gold, pred = frame(rng.integers(0, 4, (60, 3))), frame(rng.integers(0, 4, (60, 3)))
    gold["fear"] = 0   # uma emoção sem positivos verdadeiros: F1 = 0 nos dois

    fast = macro_f1_matrix(gold.to_numpy() > 0, pred.to_numpy() > 0)

    assert fast == pytest.approx(presence_scores(gold, pred, EMOTIONS)["macro_f1"])


def test_bootstrap_is_zero_and_not_significant_for_identical_predictions() -> None:
    gold = frame([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]] * 10)
    pred = frame([[1, 0, 0], [0, 0, 0], [0, 0, 1], [1, 0, 0]] * 10)

    result = paired_bootstrap(gold, pred, pred, EMOTIONS, n_resamples=200)

    assert result["delta"] == 0 and result["ci_low"] == 0 and result["ci_high"] == 0
    assert not result["significant"]


def test_bootstrap_detects_a_clear_drop() -> None:
    gold = frame([[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 30)
    perfect, empty = gold.copy(), frame([[0, 0, 0]] * 90)

    result = paired_bootstrap(gold, perfect, empty, EMOTIONS, n_resamples=200)

    assert result["delta"] == pytest.approx(-1.0)
    assert result["significant"] and result["ci_high"] < 0


def test_consistency_counts_changes_between_versions() -> None:
    br = frame([[2, 0, 0], [0, 1, 0], [0, 0, 0], [3, 0, 1]])
    pt = frame([[1, 0, 0], [0, 0, 0], [0, 0, 0], [3, 0, 1]])   # 1.º muda a intensidade, 2.º perde a alegria

    c = consistency(br, pt, EMOTIONS)

    assert c["same_presence"] == 0.75          # só o 2.º texto muda de emoções
    assert c["same_intensity"] == 0.5          # o 1.º e o 2.º mudam
    assert c["flip_rate"] == {"anger": 0.0, "joy": 0.25, "fear": 0.0}
    assert c["emotions_per_text"] == {"a": 1.0, "b": 0.75}
    assert c["mean_abs_diff"] == pytest.approx(2 / 12)
