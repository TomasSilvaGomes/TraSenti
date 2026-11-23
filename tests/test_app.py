"""Testes das funções da app que não precisam do modelo nem da interface."""

from pathlib import Path

import pandas as pd

from app import distribution, read_comments

LABELS = ["negative", "neutral", "positive"]


def test_read_csv_uses_text_column(tmp_path: Path) -> None:
    path = tmp_path / "c.csv"
    path.write_text("id,text\n1,Bom dia\n2,\n3,Que mau\n", encoding="utf-8")

    assert read_comments(path) == ["Bom dia", "Que mau"]  # linhas vazias são ignoradas


def test_read_csv_without_text_column_uses_first(tmp_path: Path) -> None:
    path = tmp_path / "c.csv"
    path.write_text("comentario\nOlá\n", encoding="utf-8")

    assert read_comments(path) == ["Olá"]


def test_read_txt_one_comment_per_line(tmp_path: Path) -> None:
    path = tmp_path / "c.txt"
    path.write_text("primeiro\n\n  segundo  \n", encoding="utf-8")

    assert read_comments(path) == ["primeiro", "segundo"]


def test_distribution_counts_and_percentages() -> None:
    results = pd.DataFrame({"label": ["positive", "positive", "negative", "neutral"]})

    dist = distribution(results, LABELS)

    assert dist["sentimento"].tolist() == ["negativo", "neutro", "positivo"]
    assert dist["comentários"].tolist() == [1, 1, 2]
    assert dist["percentagem"].tolist() == [25.0, 25.0, 50.0]
