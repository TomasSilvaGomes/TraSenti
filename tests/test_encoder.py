"""Testes das partes do fine-tuning que não precisam do modelo."""

import importlib

import pytest

# O nome da pasta começa por um número, por isso o import é feito assim
encoder = importlib.import_module("experiments.02_encoder.run")

LABELS = ["negative", "neutral", "positive"]


def test_balanced_class_weights_favor_rare_classes() -> None:
    # 2 negativos, 6 neutros, 2 positivos: peso = total / (nº classes × nº da classe)
    labels = ["negative"] * 2 + ["neutral"] * 6 + ["positive"] * 2

    weights = encoder.class_weights(labels, LABELS, mode="balanced")

    assert weights.tolist() == pytest.approx([10 / 6, 10 / 18, 10 / 6])


def test_no_class_weights_when_disabled() -> None:
    assert encoder.class_weights(["neutral"], LABELS, mode=None) is None
