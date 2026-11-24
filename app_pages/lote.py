"""Vários textos: painel com as emoções predominantes de um lote de textos."""

import streamlit as st

from analysis import (
    EMOTION_COLORS,
    EXAMPLES,
    POLARITIES,
    POLARITY_COLORS,
    analyze_texts,
    compare_presence,
    dominant,
    net_sentiment_score,
    parse_upload,
    split_lines,
    summarize,
    top_examples,
    with_polarity,
)
from ui import (
    DATASET_NAMES,
    bar_list_height,
    card,
    donut,
    emotion_bars,
    get_config,
    get_dataset,
    grouped_bars,
    intensity_columns,
    kpi_row,
    llm_intensities,
    page_header,
    polarity_stack,
    show,
)

cfg = get_config()
emotions, names = cfg["emotions"], cfg["emotion_names"]
limit = cfg["app"]["max_texts"]

page_header("Analisar vários textos",
            "Cola textos, carrega um ficheiro ou usa uma amostra do BRIGHTER, e vê o retrato emocional do conjunto.")
st.space("small")

with card("input"):
    source = st.segmented_control("De onde vêm os textos", ["Colar", "Ficheiro", "Amostra do BRIGHTER"],
                                  default="Colar", required=True, key="lote_origem")
    texts, gold = [], None
    if source == "Colar":
        raw = st.text_area("Textos, um por linha", value="\n".join(EXAMPLES), height=170, key="lote_texto")
        texts = split_lines(raw, limit)
    elif source == "Ficheiro":
        upload = st.file_uploader("Ficheiro .csv (coluna \"text\" ou a primeira) ou .txt (um texto por linha)",
                                  type=["csv", "txt"], key="lote_ficheiro")
        if upload is not None:
            texts = parse_upload(upload.name, upload.getvalue(), limit)
    else:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            name = st.segmented_control("Conjunto", list(DATASET_NAMES), format_func=DATASET_NAMES.get,
                                        default="mz", required=True, key="lote_conjunto")
            n = st.slider("Quantos textos", 10, 100, 30, step=10, key="lote_n")
        data = get_dataset(name)
        if data is None:
            st.warning("Corre primeiro `uv run python prepare_data.py`.", title="Faltam os dados")
        else:
            gold = data.sample(n, random_state=7).reset_index(drop=True)
            texts = gold["text"].tolist()
    with st.container(horizontal=True, vertical_alignment="center"):
        clicked = st.button("Analisar", type="primary", icon=":material/insights:", key="lote_analisar",
                            disabled=not texts)
        st.caption(f"{len(texts)} textos prontos (máximo {limit}) · cerca de 1 s por texto; "
                   "os já analisados voltam logo.")

if clicked:
    bar = st.progress(0.0, text="A analisar…")
    try:
        df = analyze_texts(texts, cfg, ask=llm_intensities,
                           progress=lambda i, total: bar.progress(i / total, text=f"A analisar… {i}/{total}"))
    except OSError:
        st.error("Abre a app Ollama (ou corre `ollama serve`) e tenta outra vez.",
                 title="O LLM local não respondeu", icon=":material/cloud_off:")
        st.stop()
    bar.empty()
    st.session_state.lote_resultado = {"df": df, "gold": gold}

result = st.session_state.get("lote_resultado")
if not result:
    st.stop()

df, gold = result["df"], result["gold"]
df = with_polarity(df, emotions)
s = summarize(df, emotions)
dom = s["dominant"]
nss = net_sentiment_score(df["polaridade"])

st.space("small")
kpi_row([
    {"label": "Textos analisados", "value": s["n"]},
    {"label": "Emoção predominante", "value": names[dom].capitalize() if dom else "—"},
    {"label": "Net Sentiment Score", "value": f"{nss:+.0f}",
     "help": "% de textos positivos − % de negativos, de −100 a +100."},
    {"label": "Magnitude média", "value": f"{df['magnitude'].mean():.1f} / 3".replace(".", ","),
     "help": "Força da carga emocional: a maior intensidade entre as emoções de cada texto (0–3)."},
])
if s["invalid"]:
    st.warning(f"{s['invalid']} textos sem resposta válida do LLM (contam como sem emoção).")

views = ["Resumo", "Exemplos", "Tabela", *(["vs. anotadores"] if gold is not None else [])]
icons = {"Resumo": "donut_large", "Exemplos": "format_quote", "Tabela": "table", "vs. anotadores": "compare_arrows"}
tabs = dict(zip(views, st.tabs([f":material/{icons[v]}: {v}" for v in views], key="lote_vista",
                               on_change="rerun")))

if tabs["Resumo"].open:
    with tabs["Resumo"]:
        left, right = st.columns([2, 3], gap="medium")
        with left, card("polaridade"):
            st.markdown("**Polaridade**")
            counts = df["polaridade"].value_counts()
            show(donut([p.capitalize() for p in POLARITIES], [int(counts.get(p, 0)) for p in POLARITIES],
                       [POLARITY_COLORS[p] for p in POLARITIES], f"{nss:+.0f}", "Net Sentiment Score"),
                 height=300, alt=f"Polaridade dos textos; Net Sentiment Score {nss:+.0f}")
        with right, card("emocoes"):
            st.markdown("**Em quantos textos aparece cada emoção**")
            shares = {e: 100 * s["per_emotion"][e]["share"] for e in emotions}
            show(emotion_bars(shares, names, emotions), height=bar_list_height(len(emotions)),
                 alt="Percentagem de textos com cada emoção")
            st.caption("Alegria conta como positivo; raiva, nojo, medo e tristeza como negativo; "
                       "a surpresa não conta para a polaridade.")

if tabs["Exemplos"].open:
    with tabs["Exemplos"]:
        grid = st.grid(3, gap="small", min_column_width=260)
        styles = []   # uma faixa à esquerda de cada cartão, na cor da emoção
        for e in sorted(emotions, key=lambda x: -s["per_emotion"][x]["share"]):
            top = top_examples(df, e, cfg["app"]["examples_per_emotion"])
            if not top:
                continue
            key = f"card_tile_{len(styles) + 1}"
            styles.append(f".st-key-{key} {{ border-left: 5px solid {EMOTION_COLORS[e]} !important; }}")
            with grid.container(key=key, border=True, height="stretch"):
                st.markdown(f"**{names[e].capitalize()}**")
                for text, level in top:
                    st.markdown(f"{'●' * level}{'○' * (3 - level)} {text}")
        if styles:
            st.html(f"<style>{''.join(styles)}</style>")
        else:
            st.caption("Nenhum texto com emoções.")

if tabs["Tabela"].open:
    with tabs["Tabela"]:
        table = df.assign(dominante=df.apply(lambda r: names.get(dominant(r, emotions), "—"), axis=1))
        table = table[["text", "dominante", "polaridade", "magnitude", *emotions]].rename(
            columns={"text": "texto", **{e: names[e] for e in emotions}})
        st.dataframe(table, hide_index=True,
                     column_config={"texto": st.column_config.TextColumn("texto", width="large"),
                                    **intensity_columns(emotions, names)},
                     alt="Intensidade de cada emoção em cada texto")
        st.download_button("Descarregar CSV", table.to_csv(index=False).encode("utf-8"),
                           file_name="emocoes.csv", mime="text/csv", icon=":material/download:")

if gold is not None and tabs["vs. anotadores"].open:
    with tabs["vs. anotadores"]:
        # Sem intensidades nos anotadores (Moçambique), o LLM passa a 0/1 para a mesma regra
        has_intensity = int(gold[emotions].max().max()) > 1
        llm_view = df[emotions] if has_intensity else (df[emotions] > 0).astype(int)
        gold_pol = with_polarity(gold[emotions], emotions)["polaridade"]
        llm_pol = with_polarity(llm_view, emotions)["polaridade"]
        left, right = st.columns(2, gap="medium")
        with left, card("vs_emocoes"):
            st.markdown("**Em quantos textos aparece cada emoção**")
            presence = compare_presence({"Anotadores": gold, "Qwen (LLM)": df}, emotions, names)
            wide = presence.pivot(index="emoção", columns="fonte", values="textos").reindex(
                [names[e] for e in emotions]).reset_index().round(1)
            show(grouped_bars(wide, "emoção", ["Anotadores", "Qwen (LLM)"]), height=320,
                 alt="Percentagem de textos com cada emoção segundo os anotadores e o LLM")
        with right, card("vs_polaridade"):
            st.markdown("**Polaridade**")
            share = {src: {p: float((pol == p).mean()) for p in POLARITIES}
                     for src, pol in {"Anotadores": gold_pol, "Qwen (LLM)": llm_pol}.items()}
            show(polarity_stack(share), height=170, alt="Polaridade segundo os anotadores e o LLM")
            kpi_row([
                {"label": "NSS anotadores", "value": f"{net_sentiment_score(gold_pol):+.0f}"},
                {"label": "NSS do LLM", "value": f"{net_sentiment_score(llm_pol):+.0f}"},
                {"label": "Polaridade igual", "value":
                    f"{100 * (gold_pol.to_numpy() == llm_pol.to_numpy()).mean():.0f}%"},
            ], group="nss")
        st.caption(f"Amostra de {len(gold)} textos de teste do BRIGHTER "
                   f"({'intensidades 0–3' if has_intensity else 'emoções presentes ou ausentes'}).")
