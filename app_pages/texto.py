"""Analisar: as emoções de um texto e a sua força, segundo o LLM local."""

import pandas as pd
import streamlit as st

from analysis import EMOTION_COLORS, EXAMPLES, LEVEL_NAMES, NONE_COLOR, dominant, magnitude, polarity
from prepare_data import normalize_text
from ui import (
    EMOTION_ICONS,
    POLARITY_BADGES,
    bar_list_height,
    card,
    emotion_bars,
    gauge,
    get_config,
    get_encoder,
    llm_intensities,
    page_header,
    show,
)

cfg = get_config()
emotions, names = cfg["emotions"], cfg["emotion_names"]

page_header("Que emoções há neste texto?", "Escreve uma frase em português. ", hero=True)
st.space("small")

if "texto_input" not in st.session_state:
    st.session_state.texto_input = EXAMPLES[0]


def use_example() -> None:
    choice = st.session_state.texto_exemplo
    if choice is not None:
        st.session_state.texto_input = EXAMPLES[choice]


with card("input"):
    text = st.text_area(
        "Texto",
        key="texto_input",
        height=96,
        label_visibility="collapsed",
        placeholder="Escreve ou cola um texto em português…",
    )
    st.pills(
        "Ou experimenta um exemplo",
        list(range(len(EXAMPLES))),
        key="texto_exemplo",
        format_func=lambda i: EXAMPLES[i][:34] + "…",
        on_change=use_example,
    )
    clicked = st.button(
        "Analisar emoções", type="primary", icon=":material/auto_awesome:", key="texto_analisar"
    )

if clicked:
    if not text.strip():
        st.warning("Escreve um texto primeiro.", icon=":material/edit:")
    else:
        with st.spinner("A ler o texto…"):
            try:
                values = llm_intensities(text)
            except OSError:
                st.error(
                    "Abre a app Ollama (ou corre `ollama serve`) e tenta outra vez.",
                    title="O LLM local não respondeu",
                    icon=":material/cloud_off:",
                )
                st.stop()
        st.session_state.texto_resultado = {"text": text, "values": values}

result = st.session_state.get("texto_resultado")
if not result:
    # Antes da 1.ª análise: o que a app mostra, em três cartões
    features = [
        ("mood", "Seis emoções", "Raiva, nojo, medo, alegria, tristeza e surpresa."),
        ("speed", "Intensidade", "De 0 (ausente) a 3 (alta), para cada emoção."),
        ("balance", "Polaridade", "Positivo, negativo, misto ou neutro, a partir das emoções."),
    ]
    grid = st.grid(3, gap="small", min_column_width=220)
    for i, (icon, title, body) in enumerate(features):
        with grid.container(key=f"card_feature_{i}", border=True, height="stretch"):
            st.markdown(f"#### :material/{icon}: {title}")
            st.caption(body)
    st.stop()

values = result["values"]
if values is None:
    st.warning("O LLM não deu uma resposta válida para este texto. Tenta reformular.", icon=":material/help:")
    st.stop()

row = pd.Series(values)
top, pol, mag = dominant(row, emotions), polarity(row), magnitude(row, emotions)
color = EMOTION_COLORS[top] if top else NONE_COLOR
# Uma faixa fina na cor da emoção dominante, no topo do cartão do resultado
st.html(f"<style>.st-key-card_result {{ border-top: 5px solid {color} !important; }}</style>")

left, right = st.columns([2, 3], gap="medium")
with left, card("result"):
    st.caption("Emoção dominante")
    with st.container(key="mood"):
        icon = EMOTION_ICONS[top] if top else "sentiment_neutral"
        st.markdown(f"## :material/{icon}: {names[top].capitalize() if top else 'Sem emoção clara'}")
    with st.container(horizontal=True, gap="small"):
        st.badge(pol.capitalize(), color=POLARITY_BADGES[pol], icon=":material/balance:")
        st.badge(
            f"{sum(v > 0 for v in values.values())} emoções presentes", color="gray", icon=":material/layers:"
        )
    show(
        gauge(mag, 3, f"magnitude · {LEVEL_NAMES[mag]}", color),
        height=210,
        alt=f"Magnitude emocional {mag} de 3 ({LEVEL_NAMES[mag]})",
    )
    st.caption(f"“{result['text']}”")

with right, card("bars"):
    st.markdown("**Intensidade de cada emoção**")
    show(
        emotion_bars(
            {e: values[e] for e in emotions},
            names,
            emotions,
            3,
            sort=False,
            label=lambda v: LEVEL_NAMES[int(v)],
        ),
        height=bar_list_height(len(emotions)),
        alt="Intensidade de 0 a 3 de cada emoção no texto",
    )
    st.caption("Escala de 0 (ausente) a 3 (alta).")

# O XLM-EMO só corre quando se abre a secção (carregá-lo leva alguns segundos)
second = st.expander(
    "Segunda opinião: XLM-EMO", icon=":material/psychology_alt:", key="texto_xlm", on_change="rerun"
)
if second.open:
    with second:
        st.caption("Um modelo mais pequeno, treinado em tweets. Só conhece 4 emoções e escolhe sempre uma.")
        probs = get_encoder().predict_proba([normalize_text(result["text"])]).iloc[0]
        known = [e for e in emotions if e in probs.index]
        show(
            emotion_bars({e: 100 * float(probs[e]) for e in known}, names, known, 100),
            height=bar_list_height(len(known)),
            alt="Confiança do XLM-EMO em cada uma das suas 4 emoções",
        )
