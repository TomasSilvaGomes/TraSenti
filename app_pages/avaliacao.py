"""Resultados: quão bem os modelos acertam nas emoções, na polaridade e na intensidade do BRIGHTER."""

import pandas as pd
import streamlit as st

from analysis import LEVEL_NAMES
from ui import (
    DATASET_NAMES,
    MODEL_NAMES,
    SOURCE_COLORS,
    bar_list,
    bar_list_height,
    card,
    get_config,
    get_metrics,
    grouped_bars,
    heatmap,
    kpi_row,
    page_header,
    polarity_stack,
    show,
)

cfg = get_config()
emotions, names = cfg["emotions"], cfg["emotion_names"]


def pt(x: float, digits: int = 2) -> str:
    """Número com vírgula decimal."""
    return f"{x:.{digits}f}".replace(".", ",")


page_header("Quão bem acertam os modelos?",
            "Os três modelos nos textos de teste do BRIGHTER, comparados com as emoções anotadas por pessoas. "
            "O **Qwen** é o LLM da app; a **AMALIA** (LLM português) foi testada com o mesmo prompt, para comparar.")
st.space("small")

records = get_metrics()
if not records:
    st.info("Ainda não há resultados. Corre `uv run python run.py`.")
    st.stop()
by = {(r["dataset"], r["model"]): r for r in records}
label = MODEL_NAMES

# --- As três conclusões, em cartões --------------------------------------------------------
insights = []
best = {d: max((r for r in records if r["dataset"] == d), key=lambda r: r["presence_4"]["macro_f1"])
        for d in DATASET_NAMES if any(r["dataset"] == d for r in records)}
if best:
    winners = {r["model"] for r in best.values()}
    who = label[next(iter(winners))] if len(winners) == 1 else "Depende do conjunto"
    insights.append(("emoji_events", f"{who.split(' (')[0]} reconhece melhor as emoções",
                     " · ".join(f"{DATASET_NAMES[d].split(' ·')[0]}: macro-F1 {pt(r['presence_4']['macro_f1'], 3)}"
                                for d, r in best.items()) + " (4 emoções em comum)."))
mags = [r for r in records if r["dataset"] == "br" and "magnitude" in r]
if mags:
    gold_mag = mags[0]["magnitude"]["gold_mean"]
    close = min(mags, key=lambda r: abs(r["magnitude"]["pred_mean"] - gold_mag))
    far = max(mags, key=lambda r: abs(r["magnitude"]["pred_mean"] - gold_mag))
    insights.append(("tune", f"{label[close['model']].split(' (')[0]} acerta na força das emoções",
                     (f"Magnitude média {pt(close['magnitude']['pred_mean'])}, a das pessoas é {pt(gold_mag)}; "
                      f"o {label[far['model']].split(' (')[0]} dá {pt(far['magnitude']['pred_mean'])}.")))
nss = [r for r in records if "nss_pred" in r]
if nss:
    gold_nss = sorted({round(r["nss_gold"]) for r in nss})
    lo, hi = min(r["nss_pred"] for r in nss), max(r["nss_pred"] for r in nss)
    title = ("Todos os modelos veem os textos mais negativos" if all(r["nss_pred"] < r["nss_gold"] for r in nss)
             else "Os modelos não concordam com as pessoas na polaridade")
    insights.append(("trending_down", title,
                     (f"Net Sentiment Score das pessoas: {' e '.join(f'{v:+d}' for v in gold_nss)}; "
                      f"dos modelos: entre {lo:+.0f} e {hi:+.0f}.")))

grid = st.grid(len(insights), gap="small", min_column_width=240)
for i, (icon, title, body) in enumerate(insights):
    with grid.container(key=f"card_insight_{i}", border=True, height="stretch"):
        st.markdown(f"##### :material/{icon}: {title}")
        st.caption(body)

st.space("small")
name = st.segmented_control("Conjunto", list(DATASET_NAMES), format_func=DATASET_NAMES.get,
                            default="br", required=True, key="aval_conjunto", label_visibility="collapsed")
group = [by[(name, m)] for m in MODEL_NAMES if (name, m) in by]

views = {"Emoções": "mood", "Polaridade": "balance", "Intensidade": "speed"}
tabs = dict(zip(views, st.tabs([f":material/{icon}: {v}" for v, icon in views.items()], key="aval_vista",
                               on_change="rerun")))

# --- Emoções ---------------------------------------------------------------------------
if tabs["Emoções"].open:
    with tabs["Emoções"]:
        xlm = by.get((name, "xlm_emo"))
        items = []
        for r in group:
            f1 = r["presence_4"]["macro_f1"]
            delta = None if r["model"] == "xlm_emo" or not xlm else f1 - xlm["presence_4"]["macro_f1"]
            items.append({"label": f"{label[r['model']]} · macro-F1", "value": pt(f1, 3),
                          "delta": None if delta is None else f"{delta:+.3f}".replace(".", ","),
                          "delta_description": None if delta is None else "vs. XLM-EMO",
                          "help": "Média do F1 de cada emoção, nas 4 emoções que os três conhecem "
                                  "(raiva, medo, alegria, tristeza). Métrica da SemEval-2025."})
        kpi_row(items)
        with card("f1"):
            st.markdown("**F1 de cada emoção**")
            f1 = pd.DataFrame([{"emoção": names[e], label[r["model"]]: round(v["f1"], 3)}
                               for r in group for e, v in r.get("presence_6", r["presence_4"])["per_emotion"].items()])
            wide = f1.groupby("emoção", sort=False).first().reindex([names[e] for e in emotions]).reset_index()
            show(grouped_bars(wide, "emoção", [label[r["model"]] for r in group], y_max=1, value_format="%.2f"),
                 height=340, alt=f"F1 de cada emoção por modelo em {DATASET_NAMES[name]}")
            st.caption("O XLM-EMO não tem nojo nem surpresa. F1 vai de 0 a 1 (1 = acerta sempre).")
        with st.expander("Tabela completa", icon=":material/table:"):
            rows = [{"Modelo": label[r["model"]], "Emoções": scope[-1], "Macro-F1": r[scope]["macro_f1"],
                     "Micro-F1": r[scope]["micro_f1"], "Accuracy": r[scope].get("accuracy"),
                     "Texto todo certo": r[scope].get("exact_match")}
                    for r in group for scope in ("presence_4", "presence_6") if scope in r]
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.3f")
                                        for c in ("Macro-F1", "Micro-F1", "Accuracy", "Texto todo certo")},
                         alt="Macro-F1, micro-F1 e accuracy de cada modelo")
            st.caption("A accuracy (% de decisões emoção × texto certas) parece alta porque a maioria das emoções "
                       "está ausente na maioria dos textos: um modelo que nunca marca nada também a teria alta. "
                       "Por isso a métrica principal é o macro-F1.")

# --- Polaridade --------------------------------------------------------------------------
if tabs["Polaridade"].open:
    with tabs["Polaridade"]:
        pol = [r for r in group if "polarity" in r]
        if not pol:
            st.info("Corre outra vez `uv run python run.py` para calcular a polaridade.")
        else:
            gold = pol[0]["nss_gold"]
            kpi_row([{"label": "NSS · anotadores", "value": f"{gold:+.0f}",
                      "help": "Net Sentiment Score = % de textos positivos − % de negativos."}]
                    + [{"label": f"NSS · {label[r['model']]}", "value": f"{r['nss_pred']:+.0f}",
                        "delta": f"{r['nss_pred'] - gold:+.0f}", "delta_color": "off",
                        "delta_description": "vs. anotadores"} for r in pol])
            left, right = st.columns([3, 2], gap="medium")
            with left, card("polaridade"):
                st.markdown("**Positivos, negativos, mistos e neutros**")
                shares = {"Anotadores": pol[0]["polarity_share_gold"],
                          **{label[r["model"]]: r["polarity_share_pred"] for r in pol}}
                show(polarity_stack(shares), height=60 + 44 * len(shares),
                     alt=f"Polaridade segundo anotadores e modelos em {DATASET_NAMES[name]}")
                st.caption("Alegria = positivo; raiva, nojo, medo e tristeza = negativo; misto = empate.")
            with right, card("acerto"):
                st.markdown("**Polaridade certa (accuracy)**")
                show(bar_list([label[r["model"]] for r in pol], [round(r["polarity"]["accuracy"], 3) for r in pol],
                              [pt(r["polarity"]["accuracy"]) for r in pol],
                              [SOURCE_COLORS[label[r["model"]]] for r in pol], 1),
                     height=bar_list_height(len(pol)), alt="Accuracy da polaridade de cada modelo")
                st.caption("Macro-F1 da polaridade: " + " · ".join(
                    f"{label[r['model']]} {pt(r['polarity']['macro_f1'])}" for r in pol) + ".")

# --- Intensidade ------------------------------------------------------------------------
if tabs["Intensidade"].open:
    with tabs["Intensidade"]:
        mag = [r for r in group if "magnitude" in r]
        if not mag:
            st.info("Os títulos de Moçambique só dizem se cada emoção está presente ou não, por isso a "
                    "intensidade só se avalia no Brasil.", icon=":material/info:")
        else:
            left, right = st.columns([2, 3], gap="medium")
            with left, card("magnitude"):
                st.markdown("**Magnitude média (0–3)**")
                sources = ["Anotadores", *[label[r["model"]] for r in mag]]
                values = [mag[0]["magnitude"]["gold_mean"], *[r["magnitude"]["pred_mean"] for r in mag]]
                show(bar_list(sources, [round(v, 2) for v in values], [pt(v) for v in values],
                              [SOURCE_COLORS[s] for s in sources], 3),
                     height=bar_list_height(len(sources)), alt="Magnitude média segundo anotadores e modelos")
                st.caption("Magnitude = a intensidade da emoção mais forte do texto.")
            with right, card("confusao"):
                llms = [r for r in group if "intensity_confusion" in r]
                choice = st.segmented_control("Modelo", [r["model"] for r in llms], format_func=label.get,
                                              default=llms[0]["model"], required=True, key="aval_llm")
                r = by[(name, choice)]
                st.markdown("**Linhas: intensidade verdadeira · colunas: prevista** (cada linha soma 100%)")
                levels = [f"{k} · {v}" for k, v in LEVEL_NAMES.items()]
                matrix = r["intensity_confusion"]
                cells = [[j, i, round(100 * matrix[i][j] / max(sum(matrix[i]), 1))]
                         for i in range(4) for j in range(4)]
                show(heatmap(cells, levels, levels, f"prevista pelo {label[choice]}"), height=330,
                     alt=f"Matriz de intensidades verdadeiras e previstas pelo {label[choice]}")
                st.caption(f"Pearson médio entre intensidades: {pt(r['intensity']['mean_pearson'], 3)}. "
                           "Células à direita da diagonal = o modelo exagera a intensidade.")
