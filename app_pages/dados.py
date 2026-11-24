"""Explorar dados: o que dizem os anotadores do BRIGHTER e como os modelos os veem."""

import streamlit as st

from analysis import co_occurrence, compare_presence, summarize
from ui import (
    DATASET_NAMES,
    MODEL_NAMES,
    bar_list_height,
    card,
    emotion_bars,
    get_config,
    get_dataset,
    get_predictions,
    grouped_bars,
    heatmap,
    intensity_columns,
    kpi_row,
    page_header,
    show,
)

cfg = get_config()
emotions, names = cfg["emotions"], cfg["emotion_names"]

page_header("Explorar os dados",
            "Textos de teste do BRIGHTER (SemEval-2025, CC-BY 4.0), com as emoções anotadas por pessoas.")
st.space("small")

name = st.segmented_control("Conjunto", list(DATASET_NAMES), format_func=DATASET_NAMES.get,
                            default="mz", required=True, key="dados_conjunto", label_visibility="collapsed")
has_intensity = cfg["datasets"][name]["has_intensity"]
df = get_dataset(name)
if df is None:
    st.warning("Corre primeiro `uv run python prepare_data.py`.", title="Faltam os dados")
    st.stop()

s = summarize(df.assign(valid=True), emotions)
most_common = max(emotions, key=lambda e: s["per_emotion"][e]["share"])
kpi_row([
    {"label": "Textos de teste", "value": f"{s['n']:,}".replace(",", " ")},
    {"label": "Com alguma emoção", "value": f"{100 * s['with_emotion']:.0f}%"},
    {"label": "Emoção mais frequente", "value": names[most_common].capitalize()},
])
st.space("small")

views = {"Emoções": "bar_chart", "Anotadores vs. modelos": "compare_arrows", "Emoções juntas": "grid_view",
         "Ler os textos": "format_quote"}
tabs = dict(zip(views, st.tabs([f":material/{icon}: {v}" for v, icon in views.items()], key="dados_vista",
                               on_change="rerun")))

if tabs["Emoções"].open:
    with tabs["Emoções"], card("prevalencia"):
        st.markdown("**Em quantos textos aparece cada emoção**")
        shares = {e: 100 * s["per_emotion"][e]["share"] for e in emotions}
        show(emotion_bars(shares, names, emotions), height=bar_list_height(len(emotions)),
             alt="Percentagem de textos com cada emoção")
        st.caption("Intensidades de 0 a 3 (aqui conta qualquer intensidade acima de 0)." if has_intensity
                   else "Neste conjunto as emoções vêm só como presentes ou ausentes.")

if tabs["Anotadores vs. modelos"].open:
    with tabs["Anotadores vs. modelos"], card("versus"):
        preds = get_predictions(name)
        if preds is None:
            st.info("Corre `uv run python run.py` para ver como os modelos se comparam com os anotadores.")
        else:
            st.markdown("**Em quantos textos cada fonte vê cada emoção**")
            # Uma tabela por modelo com as colunas <modelo>_<emoção> que existirem nas previsões
            sources = {"Anotadores": df[emotions]}
            for key, label in MODEL_NAMES.items():
                cols = [e for e in emotions if f"{key}_{e}" in preds]
                if cols:
                    sources[label] = preds[[f"{key}_{e}" for e in cols]].set_axis(cols, axis=1)
            wide = (compare_presence(sources, emotions, names)
                    .pivot(index="emoção", columns="fonte", values="textos")
                    .reindex([names[e] for e in emotions]).reset_index().round(1))
            show(grouped_bars(wide, "emoção", list(sources)), height=360,
                 alt="Percentagem de textos com cada emoção segundo os anotadores e os modelos")
            seen = {label: 100 * (frame > 0).any(axis=1).mean() for label, frame in sources.items()}
            st.caption(" · ".join(f"{label}: alguma emoção em {v:.0f}% dos textos" for label, v in seen.items())
                       + ". O XLM-EMO não conhece nojo nem surpresa.")

if tabs["Emoções juntas"].open:
    with tabs["Emoções juntas"], card("juntas"):
        st.markdown("**Dos textos com a emoção da linha, quantos (%) têm também a da coluna**")
        co = co_occurrence(df, emotions, names)
        labels = [names[e] for e in emotions]
        cells = [[labels.index(r["também tem"]), labels.index(r["emoção"]), round(r["%"])] for r in
                 co.to_dict("records")]
        show(heatmap(cells, labels, labels, "também tem"), height=380,
             alt="Percentagem de textos com uma emoção que têm também outra")

if tabs["Ler os textos"].open:
    with tabs["Ler os textos"]:
        chosen = st.pills("Mostrar só textos com", [names[e] for e in emotions], selection_mode="multi",
                          key="dados_filtro")
        view = df.rename(columns={"text": "texto", **{e: names[e] for e in emotions}})
        for label in chosen or []:
            view = view[view[label] > 0]
        st.dataframe(view[["texto", *[names[e] for e in emotions]]], hide_index=True,
                     column_config={"texto": st.column_config.TextColumn("texto", width="large"),
                                    **intensity_columns(emotions, names)},
                     alt="Textos de teste e as emoções anotadas")
        st.caption(f"{len(view)} textos" + (" · intensidade 0–3" if has_intensity else " · 1 = emoção presente"))
