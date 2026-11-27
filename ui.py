"""Peças da app Streamlit partilhadas pelas páginas: recursos em cache, estilo e gráficos.

Os gráficos são do Apache ECharts (st.echarts_chart, incluído no Streamlit, sem Internet):
aparecem com uma animação curta e mudam suavemente quando os dados mudam.
"""

import json
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from analysis import EMOTION_COLORS, POLARITIES, POLARITY_COLORS
from common import ROOT, load_config, load_dataset
from encoder import EmotionEncoder
from llm import analyze
from prepare_data import normalize_text

DATASET_NAMES = {"mz": "Moçambique · notícias", "br": "Brasil · redes sociais"}
MODEL_NAMES = {"xlm_emo": "XLM-EMO", "llm": "Qwen (LLM)", "amalia": "AMALIA (LLM)"}
# Cor de cada fonte (validadas para daltonismo); os anotadores são a referência, em cinzento
SOURCE_COLORS = {"Anotadores": "#a39e94", "XLM-EMO": "#4f8fdc", "Qwen (LLM)": "#2fae8f",
                 "AMALIA (LLM)": "#ec7f4f"}
EMOTION_ICONS = {"anger": "sentiment_extremely_dissatisfied", "disgust": "sick", "fear": "sentiment_worried",
                 "joy": "sentiment_very_satisfied", "sadness": "sentiment_sad", "surprise": "sentiment_excited"}
POLARITY_BADGES = {"positivo": "green", "negativo": "red", "misto": "orange", "neutro": "gray"}

INK, MUTED, GRID, TRACK = "#2b2a28", "#8a867f", "#efece7", "#f3f1ed"


# --- Recursos em cache --------------------------------------------------------------

@st.cache_resource
def get_config() -> dict[str, Any]:
    return load_config()


@st.cache_resource(show_spinner="A carregar o XLM-EMO…")
def get_encoder() -> EmotionEncoder:
    cfg = get_config()
    return EmotionEncoder.load(ROOT / cfg["paths"]["models"] / cfg["encoder"]["folder"],
                               cfg["encoder"]["batch_size"], cfg["encoder"]["max_length"])


@st.cache_data(show_spinner=False, max_entries=20_000)
def llm_intensities(text: str) -> dict[str, int] | None:
    """Intensidades do LLM para um texto (em cache: o mesmo texto não volta a ser pedido)."""
    cfg = get_config()
    return analyze(normalize_text(text), cfg["emotions"], cfg["llm"], cfg["seed"])[0]


@st.cache_data(show_spinner=False)
def get_dataset(name: str, split: str = "test") -> pd.DataFrame | None:
    try:
        return load_dataset(get_config(), name, split)
    except (FileNotFoundError, ValueError):   # dados em falta ou de outra versão
        return None


@st.cache_data(show_spinner=False)
def get_predictions(name: str) -> pd.DataFrame | None:
    path = ROOT / get_config()["paths"]["results"] / f"predictions_{name}.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def get_metrics() -> list[dict[str, Any]] | None:
    path = ROOT / get_config()["paths"]["results"] / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --- Estilo: cartões brancos, cabeçalho com gradiente suave e animações ------------------
# Só usa as classes .st-key-<key> que o Streamlit cria para elementos com key=.
# Quem pediu ao sistema menos movimento (prefers-reduced-motion) não vê animações.

_STAGGER = "\n".join(
    f".st-key-card_{group}_{i} {{ animation-delay: {0.07 * i:.2f}s; }}"
    for group in ("kpi", "tile", "feature") for i in range(1, 6))

CSS = """
<style>
@keyframes sz-rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes sz-drift { 0%, 100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
@keyframes sz-float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }

.st-key-hero, .st-key-pagehead {
  border-radius: 24px;
  padding: 2.1rem 2.4rem 1.6rem;
  background: linear-gradient(120deg, #fdf0ec, #f4f0fb, #ebf3fb, #edf7f1, #fdf5e7);
  background-size: 400% 400%;
  animation: sz-drift 26s ease-in-out infinite, sz-rise .6s cubic-bezier(.2, .7, .2, 1) both;
}
.st-key-pagehead { padding: 1.4rem 1.8rem 1.1rem; border-radius: 20px; }

[class*="st-key-card_"] {
  background: #ffffff;
  border-radius: 18px;
  box-shadow: 0 1px 2px rgba(43, 42, 40, .04), 0 12px 32px -16px rgba(43, 42, 40, .14);
  animation: sz-rise .55s cubic-bezier(.2, .7, .2, 1) both;
  transition: box-shadow .25s ease, transform .25s ease;
}
[class*="st-key-card_kpi_"]:hover, [class*="st-key-card_tile_"]:hover, [class*="st-key-card_feature_"]:hover {
  transform: translateY(-3px);
  box-shadow: 0 2px 4px rgba(43, 42, 40, .05), 0 20px 40px -18px rgba(43, 42, 40, .22);
}
.st-key-mood { animation: sz-float 4.5s ease-in-out infinite; }
""" + _STAGGER + """
@media (prefers-reduced-motion: reduce) {
  .st-key-hero, .st-key-pagehead, .st-key-mood, [class*="st-key-card_"] { animation: none !important; transition: none !important; }
}
</style>
"""


def inject_style() -> None:
    st.html(CSS)


def page_header(title: str, subtitle: str, *, hero: bool = False) -> None:
    """Cabeçalho da página num painel com um gradiente suave que se move devagar."""
    with st.container(key="hero" if hero else "pagehead"):
        st.title(title, anchor=False)
        st.markdown(subtitle)


def kpi_row(items: list[dict[str, Any]], group: str = "kpi") -> None:
    """Números principais em cartões brancos, que entram um a um."""
    grid = st.grid(len(items), gap="small", min_column_width=170)
    for i, item in enumerate(items):
        with grid.container(key=f"card_{group}_{i}", border=True, height="stretch"):
            st.metric(**item)


def card(key: str) -> Any:
    """Um cartão branco com sombra suave (st.container com borda)."""
    return st.container(key=f"card_{key}", border=True)


# --- Gráficos (ECharts) ----------------------------------------------------------------

TOOLTIP = {"backgroundColor": "#ffffff", "borderColor": "#ece9e4", "borderWidth": 1,
           "textStyle": {"color": INK, "fontSize": 13}, "padding": [8, 12],
           "extraCssText": "box-shadow: 0 8px 24px rgba(43,42,40,.12); border-radius: 12px;"}


def _base(**option: Any) -> dict[str, Any]:
    return {"animationDuration": 900, "animationEasing": "cubicOut", "animationDurationUpdate": 600,
            "animationEasingUpdate": "cubicInOut", "textStyle": {"color": INK}, **option}


def show(option: dict[str, Any], alt: str, height: int = 300, key: str | None = None) -> None:
    st.echarts_chart(option, height=height, alt=alt, key=key)


def bar_list(names: list[str], values: list[float], labels: list[str], colors: list[str],
             max_value: float | None = None) -> dict[str, Any]:
    """Barras horizontais arredondadas, uma cor por barra.

    Com `max_value` (uma escala fixa, como 0–3), cada barra corre numa calha cinzenta até ao máximo;
    sem ele, a escala vai até à maior barra e não há calha.
    """
    table = pd.DataFrame({"name": names, "value": values, "label": labels})
    track = max_value is not None
    return _base(
        color=colors,
        tooltip={**TOOLTIP, "trigger": "item", "formatter": "{b}: {@label}"},
        grid={"left": 4, "right": 70, "top": 4, "bottom": 4, "containLabel": True},
        dataset={"source": table},
        xAxis={"type": "value", "max": max_value if track else "dataMax", "show": False},
        yAxis={"type": "category", "inverse": True, "axisLine": {"show": False}, "axisTick": {"show": False},
               "axisLabel": {"color": INK, "fontSize": 13, "margin": 14}},
        series=[{"type": "bar", "colorBy": "data", "encode": {"x": "value", "y": "name"},
                 "barWidth": 14, "itemStyle": {"borderRadius": 7},
                 "showBackground": track, "backgroundStyle": {"color": TRACK, "borderRadius": 7},
                 "label": {"show": True, "position": "right", "formatter": "{@label}", "color": INK,
                           "fontSize": 12, "distance": 10}}],
    )


def bar_list_height(n: int) -> int:
    return 34 * n + 16


def emotion_bars(values: dict[str, float], names: dict[str, str], emotions: list[str],
                 max_value: float | None = None, label: Callable[[float], str] = lambda v: f"{v:.0f}%",
                 sort: bool = True) -> dict[str, Any]:
    """Uma barra por emoção, na cor da emoção."""
    order = sorted(emotions, key=lambda e: -values.get(e, 0)) if sort else emotions
    order = [e for e in order if e in values]
    return bar_list([names[e].capitalize() for e in order], [round(float(values[e]), 2) for e in order],
                    [label(values[e]) for e in order], [EMOTION_COLORS[e] for e in order], max_value)


def grouped_bars(table: pd.DataFrame, category: str, series: list[str], y_max: float | None = None,
                 value_format: str = "%.0f%%") -> dict[str, Any]:
    """Barras verticais agrupadas: uma cor por fonte (anotadores, modelos)."""
    return _base(
        color=[SOURCE_COLORS.get(s, "#8e6fd0") for s in series],
        legend={"top": 0, "icon": "roundRect", "itemWidth": 12, "itemHeight": 12, "itemGap": 18,
                "textStyle": {"color": INK, "fontSize": 12}},
        tooltip={**TOOLTIP, "trigger": "axis", "valueFormatter": value_format,
                 "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(43,42,40,0.04)"}}},
        grid={"left": 4, "right": 8, "top": 44, "bottom": 4, "containLabel": True},
        dataset={"source": table[[category, *series]]},
        xAxis={"type": "category", "axisTick": {"show": False}, "axisLine": {"lineStyle": {"color": "#dcd8d1"}},
               "axisLabel": {"color": INK, "fontSize": 12}},
        yAxis={"type": "value", "max": y_max, "splitLine": {"lineStyle": {"color": GRID}},
               "axisLabel": {"color": MUTED}},
        series=[{"type": "bar", "name": s, "encode": {"x": category, "y": s}, "barGap": "15%",
                 "barMaxWidth": 20, "itemStyle": {"borderRadius": [5, 5, 0, 0]}} for s in series],
    )


def polarity_stack(shares: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Barras 100% empilhadas: % de textos positivos, negativos, mistos e neutros, por fonte."""
    table = pd.DataFrame([{"fonte": source, **{p: round(100 * share.get(p, 0), 1) for p in POLARITIES}}
                          for source, share in shares.items()])
    return _base(
        legend={"top": 0, "icon": "circle", "itemWidth": 10, "itemHeight": 10, "itemGap": 16,
                "textStyle": {"color": INK, "fontSize": 12}},
        tooltip={**TOOLTIP, "trigger": "axis", "valueFormatter": "%.0f%%", "axisPointer": {"type": "none"}},
        grid={"left": 4, "right": 12, "top": 36, "bottom": 4, "containLabel": True},
        dataset={"source": table},
        xAxis={"type": "value", "max": 100, "show": False},
        yAxis={"type": "category", "inverse": True, "axisLine": {"show": False}, "axisTick": {"show": False},
               "axisLabel": {"color": INK, "fontSize": 13, "margin": 12}},
        series=[{"type": "bar", "name": p, "stack": "total", "encode": {"x": p, "y": "fonte"}, "barWidth": 20,
                 "itemStyle": {"color": POLARITY_COLORS[p], "borderColor": "#ffffff", "borderWidth": 2,
                               "borderRadius": 6}}
                for p in POLARITIES],
    )


def donut(names: list[str], values: list[float], colors: list[str], center: str, center_note: str) -> dict:
    """Anel com um número no centro (por ex. o Net Sentiment Score)."""
    table = pd.DataFrame({"name": names, "value": values})
    table = table[table["value"] > 0]
    keep = [c for c, v in zip(colors, values) if v > 0]
    return _base(
        color=keep,
        tooltip={**TOOLTIP, "trigger": "item", "formatter": "{b}: {d}%"},
        legend={"bottom": 0, "icon": "circle", "itemWidth": 10, "itemHeight": 10, "itemGap": 14,
                "textStyle": {"color": INK, "fontSize": 12}},
        title={"text": center, "subtext": center_note, "left": "center", "top": "35%", "itemGap": 4,
               "textStyle": {"color": INK, "fontSize": 28, "fontWeight": 650},
               "subtextStyle": {"color": MUTED, "fontSize": 12}},
        dataset={"source": table},
        series=[{"type": "pie", "radius": ["58%", "80%"], "center": ["50%", "45%"], "padAngle": 2,
                 "itemStyle": {"borderRadius": 8, "borderColor": "#ffffff", "borderWidth": 2},
                 "label": {"show": False}, "emphasis": {"scale": True, "scaleSize": 6},
                 "encode": {"itemName": "name", "value": "value"}, "animationType": "expansion"}],
    )


def gauge(value: float, max_value: float, title: str, color: str) -> dict[str, Any]:
    """Arco de 0 a max_value, que se enche com animação e conta até ao valor."""
    return _base(series=[{
        "type": "gauge", "startAngle": 210, "endAngle": -30, "min": 0, "max": max_value,
        "radius": "92%", "center": ["50%", "58%"],
        "progress": {"show": True, "width": 14, "roundCap": True, "itemStyle": {"color": color}},
        "axisLine": {"roundCap": True, "lineStyle": {"width": 14, "color": [[1, TRACK]]}},
        "pointer": {"show": False}, "axisTick": {"show": False}, "splitLine": {"show": False},
        "axisLabel": {"show": False}, "anchor": {"show": False},
        "title": {"show": True, "offsetCenter": [0, "32%"], "color": MUTED, "fontSize": 13},
        "detail": {"valueAnimation": True, "offsetCenter": [0, "-4%"], "fontSize": 34, "fontWeight": 650,
                   "color": INK, "formatter": "{value}"},
        "data": [{"value": value, "name": title}],
    }])


def heatmap(cells: list[list[float]], x_labels: list[str], y_labels: list[str], x_name: str) -> dict[str, Any]:
    """Mapa de calor (0–100%) com o valor em cada célula; células arredondadas e separadas.

    `cells` = [[coluna, linha, valor], ...]; o nome das linhas vai no título, por cima do gráfico.
    """
    return _base(
        tooltip={**TOOLTIP, "trigger": "item", "formatter": "{@[2]}%"},
        grid={"left": 4, "right": 8, "top": 8, "bottom": 36, "containLabel": True},
        xAxis={"type": "category", "data": x_labels, "name": x_name, "nameLocation": "middle", "nameGap": 30,
               "nameTextStyle": {"color": MUTED}, "axisLine": {"show": False}, "axisTick": {"show": False},
               "axisLabel": {"color": INK}},
        yAxis={"type": "category", "data": y_labels, "inverse": True, "axisLine": {"show": False},
               "axisTick": {"show": False}, "axisLabel": {"color": INK}},
        visualMap={"min": 0, "max": 100, "show": False,
                   "inRange": {"color": ["#f3f7fd", "#cde2fb", "#9ec5f4", "#5598e7", "#256abf"]}},
        series=[{"type": "heatmap", "data": cells,
                 "label": {"show": True, "formatter": "{@[2]}", "color": INK, "fontSize": 12,
                           "textBorderColor": "#ffffff", "textBorderWidth": 2},
                 "itemStyle": {"borderColor": "#ffffff", "borderWidth": 3, "borderRadius": 8},
                 "emphasis": {"itemStyle": {"shadowBlur": 10, "shadowColor": "rgba(43,42,40,0.18)"}}}],
    )


def intensity_columns(emotions: list[str], names: dict[str, str]) -> dict[str, Any]:
    """Colunas de intensidade 0–3 como barras de progresso numa st.dataframe."""
    return {names[e]: st.column_config.ProgressColumn(names[e], min_value=0, max_value=3, format="%d",
                                                      width="small")
            for e in emotions}
