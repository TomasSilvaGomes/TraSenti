"""Modo "Análise de sentimentos": as emoções e a sua intensidade num texto ou num lote de textos."""

import html
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from app.ui import (
    ACCENT,
    EMOTION_ICONS,
    POLARITY_INK,
    card,
    dot,
    emotion_rows,
    get_encoder,
    icon,
    intensity_columns,
    llm_intensities,
    loader,
    meter,
    polarity_label,
    polarity_scale,
    polarity_stack,
    share_rows,
    tiles,
)
from nucleo.analysis import (
    EMOTION_COLORS,
    LEVEL_NAMES,
    POLARITIES,
    POLARITY_COLORS,
    analyze_texts,
    dominant,
    magnitude,
    mask_profanity,
    net_sentiment_score,
    polarity,
    polarity_reason,
    polarity_score,
    summarize,
    top_examples,
    with_polarity,
)
from nucleo.prepare_data import clean_text


def analyze_one(text: str) -> dict[str, Any]:
    """As emoções de um texto, lidas pelo LLM da app (sem desenhar nada: a app mostra o resultado no fim)."""
    return {"kind": "single", "text": text, "values": llm_intensities(text)}


def analyze_many(texts: list[str], cfg: dict[str, Any], source: str, say: Callable[[str], None]) -> dict[str, Any]:
    """As emoções de vários textos; `say` atualiza o aviso discreto com quantos já foram lidos."""
    df = analyze_texts(texts, cfg, ask=llm_intensities,
                       progress=lambda i, total: say(f"A ler os textos… {i} de {total}"))
    return {"kind": "batch", "df": df, "source": source}


# --- Um texto -------------------------------------------------------------------------------------
# Em cima, o resumo em três quadros: a emoção que domina, a polaridade (numa escala de negativa a
# positiva, com a razão) e a magnitude (em bolinhas). Em baixo, as seis emoções com a intensidade.

def render_single(result: dict[str, Any], cfg: dict[str, Any]) -> None:
    emotions, names = cfg["emotions"], cfg["emotion_names"]
    values = result["values"]
    quote = f'<p class="tp-quote">“{html.escape(mask_profanity(result["text"]))}”</p>'
    if values is None:
        st.html(f'<div class="tp-text">{quote}</div>')
        st.warning("O LLM não deu uma resposta válida para este texto. Tenta reformular", icon=":material/help:")
        return

    row = pd.Series(values)
    top, pol, mag = dominant(row, emotions), polarity(row), magnitude(row, emotions)
    present = [e for e in emotions if values.get(e, 0) > 0]
    with card("resultado_um"):
        color = EMOTION_COLORS[top] if top else "#cfcac2"
        st.html(f'<div class="tp-text" style="--c:{color}"><div class="label">O texto</div>{quote}</div>')
        st.html(tiles([
            {"label": "Emoção dominante",
             "value": (f"{icon(EMOTION_ICONS[top], EMOTION_COLORS[top])}{names[top].capitalize()}" if top
                       else f"{icon('sentiment_neutral', '#9a94aa')}Nenhuma"),
             "tint": EMOTION_COLORS[top] if top else "",
             "detail": ("O texto não mostra emoções" if not top else
                        "A única emoção do texto" if len(present) == 1 else
                        f"A mais forte das {len(present)} emoções presentes")},
            {"label": "Polaridade", "value": polarity_label(pol),
             "extra": polarity_scale(polarity_score(row), pol),
             "detail": polarity_reason(row, names)},
            {"label": "Magnitude", "value": f"{meter(mag, ACCENT, large=True)}{LEVEL_NAMES[mag].capitalize()}",
             "detail": "A força da carga emocional: a intensidade da emoção mais forte, de 0 a 3"},
        ]))
        st.html('<div class="tp-section">Intensidade de cada emoção</div>')
        st.html(emotion_rows(values, names, emotions))

    # O XLM-EMO só corre quando se abre a secção (carregá-lo leva alguns segundos)
    second = st.expander("Segunda opinião: XLM-EMO", icon=":material/psychology_alt:", key="sent_xlm",
                         on_change="rerun")
    if second.open:
        with second:
            if "xlm" not in result:   # carregar o XLM-EMO leva alguns segundos (só a primeira vez)
                wait = st.empty()
                wait.html(loader("A pedir a segunda opinião…"))
                result["xlm"] = get_encoder().predict_proba([clean_text(result["text"])]).iloc[0]
                wait.empty()
            probs = result["xlm"]
            known = [e for e in emotions if e in probs.index]
            st.caption("Um modelo mais pequeno, treinado em tweets. Só conhece 4 emoções e escolhe sempre uma, "
                       "por isso mostra a confiança em cada uma e não a intensidade")
            st.html(share_rows({e: 100 * float(probs[e]) for e in known}, names, known))


# --- Vários textos ----------------------------------------------------------------------------------
# Três números que não se repetem nos gráficos; o gráfico principal (em quantos textos aparece cada
# emoção) já mostra qual predomina, e a polaridade vai numa barra repartida, ao lado.

def render_batch(result: dict[str, Any], cfg: dict[str, Any]) -> None:
    emotions, names = cfg["emotions"], cfg["emotion_names"]
    df = with_polarity(result["df"], emotions)
    s = summarize(df, emotions)
    nss = net_sentiment_score(df["polaridade"])
    counts = df["polaridade"].value_counts()

    st.caption(f":material/description: {result['source']}")
    mean_mag = float(df["magnitude"].mean()) if len(df) else 0.0
    side_of_nss = "positivo" if nss > 0 else "negativo" if nss < 0 else "neutro"
    nss_text = f"{nss:+.0f}".replace("-", "−")
    with card("lote_resumo"):
        st.html(tiles([
            {"label": "Textos analisados", "value": str(s["n"]),
             "detail": f"{int((df['magnitude'] > 0).sum())} com alguma emoção"},
            {"label": "Net Sentiment Score",
             "value": f'<span style="color:{POLARITY_INK[side_of_nss]}">{nss_text}</span>',
             "detail": "% de textos positivos menos % de negativos, de −100 a +100"},
            {"label": "Magnitude média",
             "value": f"{meter(round(mean_mag), ACCENT, large=True)}{mean_mag:.1f}".replace(".", ","),
             "detail": "A força média da emoção mais forte de cada texto, de 0 a 3"},
        ]))
    if s["invalid"]:
        st.warning(f"{s['invalid']} textos sem resposta válida do LLM (contam como sem emoção)")

    main, side = st.columns([3, 2], gap="small")
    with main, card("emocoes"):
        st.html('<div class="tp-section">Em quantos textos aparece cada emoção</div>')
        shares = {e: 100 * s["per_emotion"][e]["share"] for e in emotions}
        st.html(share_rows(shares, names, emotions))
        st.caption("Um texto pode ter várias emoções, por isso as percentagens não somam 100")
    with side, card("polaridade"):
        st.html('<div class="tp-section">Polaridade dos textos</div>')
        st.html(polarity_stack({p: int(counts.get(p, 0)) for p in POLARITIES}, POLARITY_COLORS))

    views = {"Exemplos": "format_quote", "Tabela": "table"}
    tabs = dict(zip(views, st.tabs([f":material/{icon}: {v}" for v, icon in views.items()], key="sent_vista",
                                   on_change="rerun")))

    if tabs["Exemplos"].open:
        with tabs["Exemplos"]:
            st.caption("Os textos com a intensidade mais alta de cada emoção")
            grid = st.grid(3, gap="small", min_column_width=260)
            shown = 0
            for e in sorted(emotions, key=lambda x: -s["per_emotion"][x]["share"]):
                top = top_examples(df, e, cfg["app"]["examples_per_emotion"])
                if not top:
                    continue
                shown += 1
                with grid.container(key=f"card_ex_{e}", border=True, height="stretch"):
                    st.html(f'<div style="font-weight:500;display:flex;align-items:center;gap:8px">'
                            f'{dot(EMOTION_COLORS[e])}{names[e].capitalize()}</div>')
                    for text, level in top:
                        st.html(f'<div style="display:flex;gap:12px;align-items:baseline">'
                                f"{meter(level, EMOTION_COLORS[e])}"
                                f'<p class="tp-quote">{html.escape(mask_profanity(text))}</p></div>')
            if not shown:
                st.caption("Nenhum texto com emoções")

    if tabs["Tabela"].open:
        with tabs["Tabela"]:
            table = df.assign(dominante=df.apply(lambda r: names.get(dominant(r, emotions), "—"), axis=1))
            table = table[["text", "dominante", "polaridade", "magnitude", *emotions]].rename(
                columns={"text": "texto", **{e: names[e] for e in emotions}})
            # No ecrã, os palavrões ficam mascarados; o CSV descarregado tem os textos como vieram
            st.dataframe(table.assign(texto=table["texto"].map(mask_profanity)), hide_index=True,
                         column_config={"texto": st.column_config.TextColumn("texto", width="large"),
                                        **intensity_columns(emotions, names)},
                         alt="Intensidade de cada emoção em cada texto")
            st.download_button("Descarregar CSV", table.to_csv(index=False).encode("utf-8"),
                               file_name="emocoes.csv", mime="text/csv", icon=":material/download:")


def render(result: dict[str, Any], cfg: dict[str, Any]) -> None:
    if result["kind"] == "single":
        render_single(result, cfg)
    else:
        render_batch(result, cfg)
