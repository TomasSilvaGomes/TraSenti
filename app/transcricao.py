"""Modo "Tradução Brasil → Portugal": dois LLM adaptam um texto do Brasil para Portugal.

O AMALIA (LLM português) e o Qwen (genérico) recebem o mesmo pedido de adaptação que o estudo usou
(nucleo/localize.py). Só se traduzem textos do Brasil: um texto que já está em PT-PT é recusado antes de ir para
os LLM (why_not_brazilian). O PtVId diz em que variedade ficou cada versão. Tudo é feito antes de
aparecer: quem usa a app vê um aviso discreto e depois o resultado completo. A pedido, o LLM da app
(o Qwen) lê as emoções e a polaridade das três versões.
"""

import html
import time
from collections.abc import Callable
from typing import Any

import streamlit as st

from app.ui import SHORT_NAMES, card, compare_table, get_variety_id, llm_intensities, loader, meta
from modelos.llm import chat
from nucleo.analysis import ALREADY_EUROPEAN, diff_html, looks_european, mask_profanity, present_emotions
from nucleo.localize import SCHEMA, localize_messages, parse_localized
from nucleo.prepare_data import clean_text

ADAPTERS = ["amalia", "qwen"]   # quem adapta, por esta ordem (o AMALIA é o do estudo)
ROLES = {"amalia": "LLM português", "qwen": "LLM genérico"}
ORIGINAL = "Original"


def text_box(before: str, after: str) -> str:
    """O texto em HTML, com as palavras mudadas realçadas e os palavrões mascarados."""
    return f'<div class="tp-adapt">{diff_html(mask_profanity(before), mask_profanity(after))}</div>'


def why_not_brazilian(text: str) -> str | None:
    """ALREADY_EUROPEAN se o texto já está em português de Portugal; None se pode ser traduzido.

    Sem o PtVId descarregado não há como ver a variedade, e o texto passa.
    """
    try:
        p_pt = float(get_variety_id().predict([clean_text(text)]).loc[0, "p_pt"])
    except FileNotFoundError:
        return None
    return ALREADY_EUROPEAN if looks_european(text, p_pt) else None


def adapt(text: str, cfg: dict[str, Any], say: Callable[[str], None]) -> dict[str, Any]:
    """Os dois LLM adaptam o texto, um a seguir ao outro, e o PtVId vê a variedade das três versões.

    Não desenha nada além do aviso (`say`): o resultado só aparece quando está tudo pronto.
    Um modelo em falta ou o Ollama desligado levantam SystemExit/OSError (a app mostra o que fazer).
    """
    original, spec = clean_text(text), cfg["localize"]
    adapted = {}
    for key in ADAPTERS:
        say(f"O {SHORT_NAMES[key]} está a traduzir…")
        start = time.perf_counter()
        try:
            answer = chat(localize_messages(original), cfg["llm"]["models"][key], cfg["llm"], SCHEMA, cfg["seed"],
                          spec["max_tokens"])
        except OSError:   # por ex. erro 500 ou tempo esgotado: conta como falhou (desligado dá SystemExit)
            answer = ""
        final, state = parse_localized(answer, original, spec["min_ratio"], spec["max_ratio"])
        adapted[key] = {"text": final, "state": state, "seconds": time.perf_counter() - start}

    say("O PtVId está a ver a variedade de cada versão…")
    texts = [original, *(adapted[k]["text"] for k in ADAPTERS)]
    try:
        found = get_variety_id().predict(texts)
        variety = [{"label": found.loc[i, "variedade"], "p_pt": float(found.loc[i, "p_pt"])}
                   for i in range(len(texts))]
    except FileNotFoundError:   # o PtVId ainda não foi descarregado
        variety = None
    return {"original": original, "adapted": adapted, "variety": variety}


def changed_words(before: str, after: str) -> int:
    return diff_html(before, after).count("<mark>")


def ask_emotions(result: dict[str, Any]) -> None:
    result["pedir_emocoes"] = True


def render(result: dict[str, Any], cfg: dict[str, Any]) -> None:
    emotions, names = cfg["emotions"], cfg["emotion_names"]
    original, adapted, variety = result["original"], result["adapted"], result.get("variety")
    versions = {ORIGINAL: original, **{SHORT_NAMES[k]: adapted[k]["text"] for k in ADAPTERS}}

    def variety_item(i: int) -> list[tuple[str, str]]:
        if variety is None:
            return [("PtVId", "em falta")]
        label, p_pt = variety[i]["label"], variety[i]["p_pt"]
        confidence = p_pt if label == "PT-PT" else 1 - p_pt
        return [("PtVId", f"{label}, {100 * confidence:.0f}%")]

    with card("tr_original"):   # o texto que se escreveu é o mais visível, como na análise de sentimentos
        st.html(f'<div class="tp-text" style="--c:#2fa89a"><div class="label">Original, do Brasil</div>'
                f'<p class="tp-quote">{html.escape(mask_profanity(original))}</p></div>')
        st.html(meta(variety_item(0)))

    for i, (key, column) in enumerate(zip(ADAPTERS, st.columns(2, gap="small")), start=1):
        a = adapted[key]
        with column, card(f"tr_{key}"):
            st.markdown(f"**{SHORT_NAMES[key]}** :gray[{ROLES[key]}]")
            if a["state"] == "falhou":
                st.warning("A resposta não serviu (vazia, não era JSON ou mudou demasiado o tamanho). "
                           "Fica o original", icon=":material/error:")
            st.html(text_box(original, a["text"]))
            st.html(meta([*variety_item(i), ("palavras mudadas", str(changed_words(original, a["text"]))),
                          ("tempo", f"{a['seconds']:.1f} s".replace(".", ","))]))

    # As emoções das três versões, só se forem pedidas (e lidas sempre pelo LLM da app)
    if not result.get("pedir_emocoes"):
        st.button("Comparar as emoções das três versões", icon=":material/mood:", key="tr_analisar",
                  type="primary", on_click=ask_emotions, args=(result,))
        return

    if "emocoes" not in result:
        wait = st.empty()
        wait.html(loader("A ler as emoções das três versões…"))
        try:
            result["emocoes"] = {label: llm_intensities(t) for label, t in versions.items()}
        except (OSError, SystemExit):
            wait.error("Abre a app Ollama (ou corre `ollama serve`) e tenta outra vez",
                       title="O LLM local não respondeu", icon=":material/cloud_off:")
            return
        wait.empty()
    values = result["emocoes"]

    with card("tr_emocoes_card"):
        st.html('<div class="tp-section">As emoções e a polaridade das três versões</div>')
        st.html(compare_table(list(versions), values, names, emotions))
        base = present_emotions(values[ORIGINAL], emotions)
        for label in list(versions)[1:]:
            now = present_emotions(values[label], emotions)
            if now == base:
                st.markdown(f":material/check: **{label}**: as mesmas emoções do original")
            else:
                change = [f"ganhou {names[e]}" for e in emotions if e in now - base]
                change += [f"perdeu {names[e]}" for e in emotions if e in base - now]
                st.markdown(f":material/swap_horiz: **{label}**: {', '.join(change)}")
