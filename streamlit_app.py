"""TraSenti (tradução e sentimento): que emoções há num texto em português, com que força, e se é
positivo ou negativo. Tudo local.

Um só ecrã, como um assistente: um quadrado com o título, dois modos e uma barra para escrever.
    Análise de sentimentos    emoções, intensidade, magnitude e polaridade de um texto, de várias
                              linhas ou de um ficheiro
    Tradução Brasil→Portugal  o AMALIA e o Qwen traduzem um texto do Brasil para Portugal; depois, se
                              quiseres, as emoções e a polaridade das três versões

Antes do primeiro pedido, o quadrado mostra uma frase sobre o modo e quatro exemplos. Depois, encolhe
e os resultados ocupam o lugar dos exemplos. Enquanto os modelos trabalham só aparece um aviso
discreto; o resultado aparece de uma vez, quando está pronto.

Uso:
    uv run streamlit run streamlit_app.py     # abre em http://127.0.0.1:8501
"""

from typing import Any

import streamlit as st

from app import sentimentos, transcricao
from app.ui import COMPACT_CSS, get_config, inject_style, loader
from nucleo.analysis import (
    ALREADY_EUROPEAN,
    BR_EXAMPLES,
    EXAMPLES,
    ONE_WORD,
    parse_upload,
    split_lines,
    why_not_portuguese,
)

st.set_page_config(page_title="TraSenti", page_icon=":material/mood:", layout="wide")
inject_style()
cfg = get_config()
limit = cfg["app"]["max_texts"]

MODES = {
    "sentimentos": {
        "label": ":material/mood: Análise de sentimentos",
        "help": "Escreve um texto (ou vários, ou anexa um ficheiro) ",
        "placeholder": "Escreve um texto, ou vários (um por linha), ou anexa um .csv ou .txt",
        "examples": EXAMPLES[:-4],
    },
    "transcricao": {
        "label": ":material/translate: Tradução Brasil → Portugal",
        "help": "Escreva um texto do Brasil para ser traduzido "
                "para português de Portugal.",
        "placeholder": "Escreve um texto em Português do Brasil",
        "examples": BR_EXAMPLES[:4],
    },
}
OLLAMA_DOWN = "Abre a app Ollama (ou corre `ollama serve`) e tenta outra vez"


def use_example(mode: str, i: int) -> None:
    """Um clique num exemplo faz o mesmo que escrevê-lo e enviar."""
    st.session_state.pendente = (mode, MODES[mode]["examples"][i])


def set_mode(mode: str) -> None:
    st.session_state.modo = mode


# Três bolinhas nas cores das emoções: o sinal da intensidade, usado como marca
BRAND = ('<div class="tp-brand"><h1>TraSenti</h1><span class="mark" aria-hidden="true">'
         '<i style="background:#ea7268"></i><i style="background:#e3a032"></i><i style="background:#2fa89a"></i>'
         "</span></div>")

# --- O que foi pedido nesta execução -----------------------------------------------------------------
# O texto enviado na barra já está em st.session_state antes de a barra ser desenhada; um clique num
# exemplo deixa-o em "pendente". Assim sabe-se logo se há trabalho a fazer e o quadrado encolhe já.
st.session_state.setdefault("modo", "sentimentos")
mode = st.session_state.modo
spec = MODES[mode]
pending = st.session_state.pop("pendente", None)
typed = st.session_state.get(f"entrada_{mode}")
asked = bool(typed) or bool(pending and pending[0] == mode)
result = st.session_state.get(f"resultado_{mode}")
compact = asked or result is not None
if compact:
    st.html(COMPACT_CSS)

# --- O quadrado do TraSenti: título, modos, barra e, no fim, os resultados -----------------------------
with st.container(key="hero"):
    st.html(BRAND)
    if not compact:
        st.html('<p class="tagline">Tradução e Sentimentos'
        '</p>')
    with st.container(horizontal=True, key="modos"):
        for key, item in MODES.items():
            st.button(item["label"], key=f"modo_{key}", type="primary" if key == mode else "secondary",
                      on_click=set_mode, args=(key,))
    if not compact:
        st.html(f'<p class="mode-help">{spec["help"]}</p>')
    with st.container(key="barra"):
        value = st.chat_input(spec["placeholder"], key=f"entrada_{mode}",
                              accept_file=mode == "sentimentos", file_type=["csv", "txt"])
    if not compact:   # os exemplos só aparecem até ao primeiro pedido
        with st.container(key="sugestoes"):
            st.html('<div class="tp-hint">Ou experimenta um destes exemplos</div>')
            for i, example in enumerate(spec["examples"]):
                st.button(example, key=f"sugestao_{mode}_{i}", icon=":material/north_east:", width="stretch",
                          on_click=use_example, args=(mode, i))
    slot = st.empty()   # o lugar dos resultados (ou do aviso "a trabalhar")




text, files = "", []
if value is not None:
    text, files = (value, []) if isinstance(value, str) else (value.text or "", value.files or [])
if pending and pending[0] == mode:
    text = pending[1]


def run(work: Any) -> None:
    """Faz o pedido com um aviso discreto no lugar dos resultados; guarda o resultado e volta a desenhar."""
    with slot.container(key="a_trabalhar"):
        status = st.empty()
        status.html(loader("A ler o texto…" if mode == "sentimentos" else "A traduzir…"))
        try:
            new = work(lambda message: status.html(loader(message)))
        except (OSError, SystemExit) as error:   # Ollama desligado ou modelo em falta
            status.error(str(error) if isinstance(error, SystemExit) and str(error) else OLLAMA_DOWN,
                         title="O LLM local não respondeu", icon=":material/cloud_off:")
            return
    if new is None:
        return
    st.session_state[f"resultado_{mode}"] = new
    st.rerun()


# Regras: os modelos só recebem textos em português (analysis.why_not_portuguese), e a tradução só recebe
# textos do Brasil (transcricao.why_not_brazilian)
def refuse(reason: str | None = None) -> None:
    """No lugar dos resultados: o texto não pode ir para os modelos, e diz-se porquê."""
    slot.warning(reason if reason in (ONE_WORD, ALREADY_EUROPEAN) else "Por favor escreve em português",
                 icon=":material/translate:")


def only_portuguese(texts: list[str]) -> tuple[list[str], str]:
    """Os textos em português e, se ficaram outros de fora, uma nota para pôr junto da origem."""
    kept = [t for t in texts if not why_not_portuguese(t)]
    out = len(texts) - len(kept)
    note = "" if not out else ("; 1 ficou de fora por não estar em português" if out == 1
                               else f"; {out} ficaram de fora por não estarem em português")
    return kept, note


# --- Fazer o pedido -----------------------------------------------------------------------------------
if mode == "sentimentos" and (text.strip() or files):
    if files:
        texts = parse_upload(files[0].name, files[0].getvalue(), limit)
        kept, note = only_portuguese(texts)
        if kept:
            run(lambda say: sentimentos.analyze_many(kept, cfg, f"{files[0].name}, {len(kept)} textos{note}", say))
        elif texts:
            refuse()
        else:
            slot.warning("O ficheiro não tem textos. Usa um .csv com a coluna \"text\" ou um .txt com um texto "
                         "por linha", icon=":material/description:")
    else:
        lines = split_lines(text, limit)
        if len(lines) == 1:
            if reason := why_not_portuguese(lines[0]):
                refuse(reason)
            else:
                run(lambda say: sentimentos.analyze_one(lines[0]))
        else:
            kept, note = only_portuguese(lines)
            if kept:
                run(lambda say: sentimentos.analyze_many(kept, cfg, f"{len(kept)} textos, um por linha{note}",
                                                         say))
            else:
                refuse()
elif mode == "transcricao" and text.strip():
    if reason := why_not_portuguese(text):
        refuse(reason)
    else:
        slot.html(loader("A ver se o texto é do Brasil…"))   # o PtVId pode ter de ser carregado
        if reason := transcricao.why_not_brazilian(text):
            refuse(reason)
        else:
            run(lambda say: transcricao.adapt(text, cfg, say))

# --- O resultado do modo escolhido ---------------------------------------------------------------------
elif result:
    with slot.container(key="resultado"):
        (sentimentos if mode == "sentimentos" else transcricao).render(result, cfg)
