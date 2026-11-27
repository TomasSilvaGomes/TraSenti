"""SentiMZ: que emoções há em textos em português, e com que intensidade? Tudo local.

Uso:
    uv run streamlit run streamlit_app.py     # abre em http://127.0.0.1:8501
"""

import streamlit as st

from ui import inject_style

st.set_page_config(page_title="SentiMZ · emoções", page_icon=":material/mood:", layout="wide")
inject_style()

page = st.navigation(
    [
        st.Page(
            "app_pages/texto.py",
            title="Analisar",
            icon=":material/auto_awesome:",
            default=True,
            help="Escreve um texto e vê que emoções tem e com que força.",
        ),
        st.Page(
            "app_pages/lote.py",
            title="Análise de Textos",
            icon=":material/dashboard:",
            help="Analisa um lote de textos (colados, num ficheiro ou do BRIGHTER).",
        ),
        st.Page(
            "app_pages/dados.py",
            title="Explorar dados",
            icon=":material/query_stats:",
            help="As emoções nos textos do BRIGHTER (Moçambique e Brasil).",
        ),
        st.Page(
            "app_pages/avaliacao.py",
            title="Resultados",
            icon=":material/emoji_events:",
            help="Quão bem o XLM-EMO, o Qwen e a AMALIA acertam nas emoções anotadas.",
        ),
    ],
    position="top",
)
page.run()
st.space("medium")
st.caption(
    ":material/lock: SentiMZ · Trabalho Final de CLN · tudo corre nesta máquina, sem Internet.",
    text_alignment="center",
)
