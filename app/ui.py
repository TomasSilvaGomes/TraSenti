"""Peças da app TraSenti partilhadas pelos dois modos: recursos em cache, estilo e gráficos.

O estilo segue uma ideia simples: o ecrã é neutro (cinzentos, um só azul de tinta) e a cor fica para o
conteúdo: cada emoção tem a sua cor, e a polaridade vai do vermelho (negativa) ao verde (positiva).
A intensidade de 0 a 3 aparece sempre da mesma forma, três bolinhas cheias até ao nível (`meter`):
na análise de um texto, na magnitude, nos exemplos e na comparação das versões PT-BR / PT-PT.
Os gráficos são HTML e CSS simples (sem bibliotecas nem Internet).
"""

import html
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st
import torch

from modelos.encoder import EmotionEncoder
from modelos.llm import analyze
from modelos.variety_id import VarietyIdentifier
from nucleo.analysis import (
    EMOTION_COLORS,
    LEVEL_NAMES,
    NONE_COLOR,
    POLARITY_COLORS,
    POLARITY_TEXT,
    magnitude,
    polarity,
)
from nucleo.common import ROOT, load_config, quiet_transformers
from nucleo.prepare_data import clean_text

SHORT_NAMES = {"xlm_emo": "XLM-EMO", "qwen": "Qwen", "amalia": "AMALIA"}

# Tokens (os mesmos de .streamlit/config.toml)
INK, SECONDARY, MUTED = "#24212e", "#55506a", "#7d7890"
HAIRLINE, GRID, TRACK = "#ebe6f3", "#f0ecf6", "#ece8f4"
ACCENT = "#5B4FE0"
# Cor de texto de cada polaridade (mais escura que a cor de preenchimento, para ler bem em branco)
POLARITY_INK = {"positivo": "#1f7a5a", "negativo": "#b03a4e", "misto": "#a3660f", "neutro": MUTED}
# Ícone (Material Symbols, incluído no Streamlit) de cada emoção
EMOTION_ICONS = {"anger": "sentiment_extremely_dissatisfied", "disgust": "sick", "fear": "sentiment_worried",
                 "joy": "sentiment_very_satisfied", "sadness": "sentiment_sad", "surprise": "sentiment_excited"}


# --- Recursos em cache --------------------------------------------------------------
# Na app, o XLM-EMO e o PtVId correm no CPU: só leem um texto de cada vez (é rápido) e a GPU fica
# para os dois LLM, que o modo PT-BR → PT-PT usa ao mesmo tempo (≈12 GB de 16).
SMALL_MODELS_DEVICE = torch.device("cpu")

@st.cache_resource
def get_config() -> dict[str, Any]:
    return load_config()


@st.cache_resource(show_spinner=False)
def get_encoder() -> EmotionEncoder:
    quiet_transformers()
    cfg = get_config()
    return EmotionEncoder.load(ROOT / cfg["paths"]["models"] / cfg["encoder"]["folder"],
                               cfg["encoder"]["batch_size"], cfg["encoder"]["max_length"], SMALL_MODELS_DEVICE)


@st.cache_resource(show_spinner=False)
def get_variety_id() -> VarietyIdentifier:
    quiet_transformers()
    cfg = get_config()
    spec = cfg["variety_id"]
    return VarietyIdentifier.load(ROOT / cfg["paths"]["models"] / spec["folder"],
                                  spec["batch_size"], spec["max_length"], SMALL_MODELS_DEVICE)


@st.cache_data(show_spinner=False, max_entries=20_000)
def llm_intensities(text: str, model: str | None = None) -> dict[str, int] | None:
    """Intensidades de um LLM (por omissão o da app) para um texto.

    Em cache: o mesmo texto não volta a ser pedido ao mesmo modelo.
    """
    cfg = get_config()
    tag = cfg["llm"]["models"][model or cfg["llm"]["main"]]
    return analyze(clean_text(text), cfg["emotions"], tag, cfg["llm"], cfg["seed"])[0]


# --- Estilo -----------------------------------------------------------------------------
# Inspirado nas apps de emoções (How We Feel, o Mood Meter de Yale): o fundo é uma "paisagem" suave
# com as cores das emoções, e o conteúdo vive em cartões brancos com sombra. O cabeçalho tem um
# gradiente que se move devagar; os cartões entram um a um e sobem um pouco ao passar o rato; o ícone
# da emoção dominante flutua. Quem pediu ao sistema menos movimento não vê animações.
# Só usa as classes .st-key-<key> que o Streamlit cria para elementos com key=.

SHADOW = "0 1px 2px rgba(60, 40, 120, .05), 0 16px 36px -18px rgba(60, 40, 120, .28)"
SHADOW_HOVER = "0 2px 4px rgba(60, 40, 120, .06), 0 24px 44px -18px rgba(60, 40, 120, .36)"
_STAGGER = "\n".join(f'.st-key-resultado > div:nth-child({i}) {{ animation-delay: {0.06 * (i - 1):.2f}s; }}'
                     for i in range(1, 9))

CSS = f"""
<style>
@keyframes tp-rise {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes tp-drift {{ 0%, 100% {{ background-position: 0% 50%; }} 50% {{ background-position: 100% 50%; }} }}
@keyframes tp-bounce {{ 0%, 80%, 100% {{ transform: translateY(0); opacity: .45; }}
                        40% {{ transform: translateY(-7px); opacity: 1; }} }}
@keyframes tp-float {{ 0%, 100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-4px); }} }}

/* Fundo: manchas suaves nas cores das emoções (raiva, alegria, medo, tristeza, surpresa) */
[data-testid="stApp"] {{
  background:
    radial-gradient(38rem 28rem at 4% 2%, rgba(255, 130, 110, .42), transparent 70%),
    radial-gradient(36rem 28rem at 96% 4%, rgba(255, 190, 80, .42), transparent 70%),
    radial-gradient(40rem 32rem at 50% 38%, rgba(170, 140, 255, .26), transparent 72%),
    radial-gradient(42rem 32rem at 2% 92%, rgba(70, 200, 165, .36), transparent 70%),
    radial-gradient(42rem 32rem at 98% 90%, rgba(100, 155, 255, .38), transparent 70%),
    #fbf9fe;
  background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* O quadrado do TraSenti ocupa o ecrã todo: um gradiente vivo que se move devagar e, por trás, o desenho do
   tema em cinco peças (static/fundo_*.svg) postas nas margens, ao lado da coluna do conteúdo (800 px): à
   esquerda, frases do Brasil e o Brasil; à direita, Portugal e as mesmas frases de Portugal; por baixo, a rota.
   --z aumenta o conteúdo (e a coluna) nos ecrãs muito grandes; --col é a largura de cada margem */
[data-testid="stMainBlockContainer"] {{ padding: 3.5rem 1.5rem 1.5rem; max-width: none; }}
.st-key-hero {{
  --z: 1; --col: max(0px, calc(50% - 440px * var(--z)));
  width: 100%; min-height: calc(100vh - 5.5rem); margin: 0 auto; gap: 14px;
  justify-content: center; border-radius: 28px; padding: 44px 48px 40px; position: relative; isolation: isolate;
  background: linear-gradient(120deg, #ffe0d8, #f1e2ff, #dbe9ff, #d6f4e8, #fff0cc, #ffe0d8);
  background-size: 400% 400%;
  box-shadow: {SHADOW}; border: 1px solid rgba(255, 255, 255, .7);
  animation: tp-drift 24s ease-in-out infinite, tp-rise .6s cubic-bezier(.2, .7, .2, 1) both;
}}
.st-key-hero::before {{
  content: ""; position: absolute; inset: 0; z-index: -1; border-radius: inherit; pointer-events: none;
  background:
    url("app/static/fundo_frases_br.svg") left 3% top 7% / calc(var(--col) * .9) calc(223px * var(--z)) no-repeat,
    url("app/static/fundo_brasil.svg") left 0 bottom 3% / var(--col) min(54%, 60vh) no-repeat,
    url("app/static/fundo_portugal.svg") right 0 top 5% / var(--col) min(40%, 46vh) no-repeat,
    url("app/static/fundo_frases_pt.svg") right 3% top 62% / calc(var(--col) * .9) calc(223px * var(--z)) no-repeat,
    url("app/static/fundo_rota.svg") center bottom calc(24px * var(--z)) / calc(900px * var(--z))
      calc(150px * var(--z)) no-repeat;
  opacity: .9;
}}
.st-key-hero > * {{ zoom: var(--z); }}
@media (min-width: 2200px) and (min-height: 1100px) {{ .st-key-hero {{ --z: 1.3; }} }}
@media (min-width: 2900px) and (min-height: 1450px) {{ .st-key-hero {{ --z: 1.6; }} }}
/* Sem margens dos lados (portátil pequeno, telemóvel), o desenho não caberia sem tapar o conteúdo */
@media (max-width: 1200px) {{ .st-key-hero::before {{ display: none; }} }}
@media (max-width: 720px) {{
  .st-key-hero {{ padding: 32px 20px; }}
  .st-key-hero .tp-brand h1 {{ font-size: 3rem; }}
}}
.tp-brand {{ display: flex; align-items: center; justify-content: center; gap: 14px; }}
.tp-brand h1 {{ font-size: 4.5rem; font-weight: 700; letter-spacing: -0.035em; line-height: 1; margin: 0;
                padding: 0; color: {INK}; }}
.tp-brand .mark {{ display: inline-flex; gap: 6px; }}
.tp-brand .mark i {{ width: 14px; height: 14px; border-radius: 50%; display: block; }}
.st-key-hero .tagline {{ text-align: center; color: {SECONDARY}; font-size: 1.25rem; margin: 0; }}
.st-key-hero .mode-help {{ text-align: center; color: {SECONDARY}; font-size: 15px; line-height: 1.55;
                           margin: 0 auto; max-width: 38rem; }}

/* Enquanto os modelos trabalham: só as três bolinhas da marca a saltar e uma frase curta */
.tp-loading {{ display: flex; align-items: center; justify-content: center; gap: 14px; padding: 32px 0 16px;
               color: {SECONDARY}; font-size: 16px; }}
.tp-loading .dots {{ display: inline-flex; gap: 7px; }}
.tp-loading .dots i {{ width: 12px; height: 12px; border-radius: 50%; display: block;
                      animation: tp-bounce 1.1s ease-in-out infinite; }}
.tp-loading .dots i:nth-child(1) {{ background: #ea7268; }}
.tp-loading .dots i:nth-child(2) {{ background: #e3a032; animation-delay: .15s; }}
.tp-loading .dots i:nth-child(3) {{ background: #2fa89a; animation-delay: .3s; }}

/* O texto analisado: o mais visível do resultado, com uma barra na cor da emoção dominante */
.tp-text {{ border-left: 6px solid var(--c, {ACCENT}); border-radius: 3px; padding: 2px 0 2px 20px; }}
.tp-text .label {{ font-size: 14px; color: {MUTED}; margin-bottom: 6px; }}
.tp-text .tp-quote {{ font-size: 1.65rem; line-height: 1.35; font-weight: 600; color: {INK};
                      letter-spacing: -0.01em; }}

/* Os dois modos: botões separados, grandes; o escolhido fica cheio */
.st-key-modos {{ justify-content: center; gap: 12px; margin-top: 8px; }}
.st-key-modos button {{ min-height: 48px; padding: 0 22px; font-size: 16px; font-weight: 600;
                        box-shadow: {SHADOW}; transition: transform .2s ease, box-shadow .2s ease; }}
.st-key-modos button p {{ font-size: 16px; font-weight: 600; }}
.st-key-modos button[kind="secondary"] {{ background: rgba(255, 255, 255, .85); border-color: transparent; }}
.st-key-modos button:hover {{ transform: translateY(-2px); box-shadow: {SHADOW_HOVER}; }}

/* A barra e as sugestões, numa coluna de leitura */
.st-key-barra, .st-key-sugestoes {{ max-width: 800px; width: 100%; align-self: center; }}
.st-key-barra [data-testid="stChatInput"] > div {{ background: #ffffff; box-shadow: {SHADOW};
                                                  border-color: transparent; border-radius: 18px; }}
.st-key-sugestoes {{ gap: 8px; }}
.st-key-sugestoes .tp-hint {{ font-size: 14px; color: {SECONDARY}; margin: 4px 0 0 4px; }}
.st-key-sugestoes button {{ justify-content: flex-start; text-align: left; border-radius: 14px;
                            padding: 10px 16px; min-height: 44px; background: rgba(255, 255, 255, .78);
                            border: 1px solid rgba(255, 255, 255, .9);
                            transition: transform .2s ease, background .2s ease, box-shadow .2s ease; }}
.st-key-sugestoes button > div {{ justify-content: flex-start; width: 100%; }}
.st-key-sugestoes button p {{ text-align: left; font-size: 15px; }}
.st-key-sugestoes button:hover {{ background: #ffffff; transform: translateX(3px); box-shadow: {SHADOW}; }}

/* Resultados: cartões brancos com sombra, que entram um a um e sobem ao passar o rato */
.st-key-resultado {{ max-width: 1240px; width: 100%; margin: 8px auto 0; gap: 16px; }}
.st-key-resultado > div {{ animation: tp-rise .5s cubic-bezier(.2, .7, .2, 1) both; }}
{_STAGGER}
[class*="st-key-card_"] {{ background: #ffffff; border-radius: 22px; padding: 22px 26px;
                          border-color: transparent !important; box-shadow: {SHADOW};
                          transition: transform .25s ease, box-shadow .25s ease; }}
[class*="st-key-card_"]:hover {{ transform: translateY(-3px); box-shadow: {SHADOW_HOVER}; }}

/* Secções que abrem (segunda opinião): também cartões brancos */
[data-testid="stExpander"] details {{ background: #ffffff; border-radius: 22px; border-color: transparent;
                                      box-shadow: {SHADOW}; }}
[data-testid="stTabs"] {{ background: rgba(255, 255, 255, .6); border-radius: 22px; padding: 8px 16px 16px; }}

/* Intensidade: três bolinhas, cheias até ao nível (0 a 3) */
.tp-meter {{ display: inline-flex; gap: 5px; vertical-align: middle; }}
.tp-meter i {{ display: block; width: 12px; height: 12px; border-radius: 50%;
               box-shadow: inset 0 0 0 1.5px #d6d0e2; }}
.tp-meter i.on {{ background: var(--c); box-shadow: none; }}
.tp-meter.lg {{ gap: 7px; }}
.tp-meter.lg i {{ width: 20px; height: 20px; box-shadow: inset 0 0 0 2px #d6d0e2; }}
.tp-meter.lg i.on {{ box-shadow: none; }}

/* Resumo de um resultado: quadros lado a lado */
.tp-tiles {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
.tp-tile {{ background: #f7f4fc; border-radius: 18px; padding: 18px 20px; display: flex; flex-direction: column;
            gap: 10px; }}
.tp-tile .label {{ font-size: 14px; color: {MUTED}; }}
.tp-tile .value {{ font-size: 28px; line-height: 1.15; font-weight: 700; color: {INK};
                   display: flex; align-items: center; gap: 12px; font-variant-numeric: tabular-nums; }}
.tp-tile .detail {{ font-size: 14px; line-height: 1.45; color: {SECONDARY}; }}
.tp-icon {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
            font-size: 38px; display: inline-block; animation: tp-float 4.5s ease-in-out infinite;
            -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga'; }}
@media (max-width: 720px) {{ .tp-tiles {{ grid-template-columns: 1fr; }} }}

/* Escala da polaridade: de −3 (negativa) a +3 (positiva), com o texto marcado */
.tp-scale {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; align-items: center; }}
.tp-scale span {{ height: 8px; border-radius: 4px; background: #e6e1ef; }}
.tp-scale span.on {{ height: 18px; border-radius: 6px; background: var(--c); }}
.tp-scale-labels {{ display: flex; justify-content: space-between; font-size: 12px; color: {MUTED}; }}

.tp-section {{ font-size: 17px; font-weight: 600; color: {INK}; margin: 2px 0 0; }}
.tp-pair {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 40px; }}
@media (max-width: 720px) {{ .tp-pair {{ grid-template-columns: 1fr; row-gap: 12px; }} }}

/* Lista de emoções de um texto */
.tp-rows {{ display: grid; grid-template-columns: 96px auto 1fr; align-items: center;
            column-gap: 16px; row-gap: 14px; font-size: 16px; }}
.tp-rows .name {{ color: {INK}; font-weight: 500; }}
.tp-rows .lvl {{ color: {MUTED}; font-size: 14px; }}
.tp-rows .off {{ color: {MUTED}; font-weight: 400; }}
.tp-shares {{ grid-template-columns: 96px 1fr 48px; }}
.tp-bar {{ display: block; height: 12px; border-radius: 6px; background: {TRACK}; overflow: hidden; }}
.tp-bar span {{ display: block; height: 100%; border-radius: 6px; }}
.tp-rows .pct {{ font-size: 14px; color: {SECONDARY}; text-align: right; font-variant-numeric: tabular-nums; }}

/* Comparação das três versões */
.tp-compare {{ width: 100%; border-collapse: collapse; font-size: 15px; table-layout: fixed; }}
.tp-compare th:first-child {{ width: 26%; }}
.tp-compare th {{ text-align: left; font-weight: 600; color: {SECONDARY}; padding: 0 12px 10px 0;
                  border-bottom: 1px solid {HAIRLINE}; }}
.tp-compare td {{ padding: 12px 12px 12px 0; border-bottom: 1px solid {GRID}; }}
.tp-compare tr:last-child td {{ border-bottom: none; }}
.tp-compare td.diff {{ color: {INK}; font-weight: 600; }}
.tp-compare td.note {{ color: {MUTED}; font-size: 13px; text-align: right; }}

/* Polaridade de um lote: uma barra repartida e a legenda com os números */
.tp-stack {{ display: flex; height: 14px; border-radius: 7px; overflow: hidden; gap: 3px; margin: 6px 0 18px; }}
.tp-stack span {{ display: block; height: 100%; }}
.tp-legend {{ display: grid; grid-template-columns: 14px 1fr auto; column-gap: 8px; row-gap: 10px;
              align-items: center; font-size: 15px; }}
.tp-legend .dot {{ width: 10px; height: 10px; border-radius: 50%; }}
.tp-legend .n {{ font-size: 14px; color: {SECONDARY}; font-variant-numeric: tabular-nums; }}

/* Metadados: pequenas etiquetas suaves */
.tp-meta {{ display: flex; flex-wrap: wrap; gap: 6px 8px; font-size: 13px; color: {SECONDARY}; }}
.tp-meta span {{ background: #f3f0fa; border-radius: 999px; padding: 3px 10px; }}
.tp-meta b {{ font-weight: 600; color: {INK}; }}
.tp-quote {{ color: {SECONDARY}; font-size: 17px; line-height: 1.6; margin: 0; }}

/* Texto adaptado PT-BR -> PT-PT: as palavras que mudaram ficam realçadas */
.tp-adapt {{ font-size: 1.1rem; line-height: 1.7; min-height: 2.4rem; white-space: pre-wrap; color: {INK}; }}
.tp-adapt mark {{ background: #ffe08a; color: inherit; border-radius: 6px; padding: 0 3px; }}

.tp-dot {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%; flex: none; }}

@media (prefers-reduced-motion: reduce) {{
  .st-key-hero, .st-key-resultado > div, .tp-icon, [class*="st-key-card_"],
  .st-key-modos button, .st-key-sugestoes button, .tp-loading .dots i {{ animation: none !important;
  transition: none !important; }}
}}
</style>
"""


# Depois do primeiro pedido, o quadrado do TraSenti encolhe: os resultados ocupam o lugar dos exemplos
COMPACT_CSS = """
<style>
.st-key-hero { padding: 28px 40px 40px; gap: 12px; justify-content: flex-start; }
/* Com resultados, só fica a faixa de cima do desenho (Portugal ao lado do título), a desvanecer: os
   resultados leem-se sobre fundo limpo */
.st-key-hero::before { opacity: .55;
  -webkit-mask-image: linear-gradient(to bottom, #000 calc(80px * var(--z)), transparent calc(200px * var(--z)));
  mask-image: linear-gradient(to bottom, #000 calc(80px * var(--z)), transparent calc(200px * var(--z))); }
.tp-brand h1 { font-size: 2.6rem; }
.tp-brand .mark i { width: 11px; height: 11px; }
.st-key-modos { margin-top: 0; }
.st-key-modos button { min-height: 40px; }
</style>
"""


def loader(message: str) -> str:
    """O aviso discreto enquanto os modelos trabalham."""
    return (f'<div class="tp-loading" role="status"><span class="dots" aria-hidden="true"><i></i><i></i><i></i>'
            f"</span><span>{html.escape(message)}</span></div>")


def inject_style() -> None:
    st.html(CSS)


def card(key: str) -> Any:
    """Um cartão branco com um traço fino (st.container com borda)."""
    return st.container(key=f"card_{key}", border=True)


# --- Peças em HTML (bolinhas, quadros, escala, listas, metadados) -------------------------

def meter(level: int, color: str, large: bool = False) -> str:
    """Três bolinhas: quantas estão cheias diz a intensidade (0 a 3)."""
    level = max(0, min(3, int(level)))
    marks = "".join('<i class="on"></i>' if i < level else "<i></i>" for i in range(3))
    label = f"intensidade {LEVEL_NAMES[level]} ({level} de 3)"
    return (f'<span class="tp-meter{" lg" if large else ""}" style="--c:{color}" role="img" '
            f'title="{label}" aria-label="{label}">{marks}</span>')


def tiles(items: list[dict[str, str]]) -> str:
    """Quadros de resumo: etiqueta, valor (HTML) e uma frase de contexto; `tint` dá cor ao fundo."""
    out = []
    for item in items:
        style = f' style="background:{item["tint"]}1f"' if item.get("tint") else ""
        out.append(f'<div class="tp-tile"{style}><div class="label">{item["label"]}</div>'
                   f'<div class="value">{item["value"]}</div>{item.get("extra", "")}'
                   f'<div class="detail">{item.get("detail", "")}</div></div>')
    return f'<div class="tp-tiles">{"".join(out)}</div>'


def polarity_label(pol: str) -> str:
    return f'<span style="color:{POLARITY_INK[pol]}">{POLARITY_TEXT[pol]}</span>'


def polarity_scale(score: int, pol: str) -> str:
    """Sete casas de −3 a +3; a do texto fica mais alta, na cor da polaridade."""
    cells = "".join(f'<span class="on" style="--c:{POLARITY_COLORS[pol]}"></span>' if i - 3 == score else "<span></span>"
                    for i in range(7))
    return (f'<div><div class="tp-scale" role="img" aria-label="polaridade {score:+d} de −3 a +3">{cells}</div>'
            '<div class="tp-scale-labels"><span>negativa</span><span>neutra</span><span>positiva</span></div></div>')


def emotion_rows(values: dict[str, int], names: dict[str, str], emotions: list[str]) -> str:
    """As emoções de um texto em duas colunas, as presentes primeiro (da mais forte para a mais fraca)."""
    order = sorted(emotions, key=lambda e: -values.get(e, 0))

    def column(part: list[str]) -> str:
        cells = []
        for e in part:
            level = int(values.get(e, 0))
            off = "" if level else " off"
            cells.append(f'<span class="name{off}">{names[e].capitalize()}</span>'
                         f"{meter(level, EMOTION_COLORS[e])}"
                         f'<span class="lvl">{LEVEL_NAMES[level]}</span>')
        return f'<div class="tp-rows">{"".join(cells)}</div>'

    half = (len(order) + 1) // 2
    return f'<div class="tp-pair">{column(order[:half])}{column(order[half:])}</div>'


def icon(name: str, color: str = "", size: int | None = None) -> str:
    """Um ícone Material Symbols (a fonte já vem com o Streamlit)."""
    style = (f"color:{color};" if color else "") + (f"font-size:{size}px;" if size else "")
    return f'<span class="tp-icon" style="{style}" aria-hidden="true">{name}</span>'


def compare_table(columns: list[str], values: dict[str, dict[str, int] | None], names: dict[str, str],
                  emotions: list[str]) -> str:
    """As três versões lado a lado: polaridade, magnitude e as emoções presentes em alguma versão.

    As linhas em que as versões não concordam ficam marcadas; as emoções ausentes em todas vão numa
    só linha no fim, para a tabela mostrar só o que interessa.
    """
    rows_of = {c: pd.Series({e: int((values[c] or {}).get(e, 0)) for e in emotions}) for c in columns}
    head = "".join(f"<th>{html.escape(c)}</th>" for c in ["", *columns]) + "<th></th>"

    def row(label: str, cells: list[str], keys: list[Any], strong: bool = False) -> str:
        changed = len(set(keys)) > 1
        style = ' style="font-weight:500"' if strong else ""
        return (f'<tr><td class="{"diff" if changed else ""}"{style}>{label}</td>'
                + "".join(f"<td>{c}</td>" for c in cells)
                + f'<td class="note">{"mudou" if changed else "igual"}</td></tr>')

    pols = [polarity(rows_of[c]) for c in columns]
    mags = [magnitude(rows_of[c], emotions) for c in columns]
    rows = [row("Polaridade", [polarity_label(p) for p in pols], pols, strong=True),
            row("Magnitude", [meter(m, ACCENT) for m in mags], mags, strong=True)]
    absent = []
    for e in emotions:
        levels = [int(rows_of[c][e]) for c in columns]
        if not any(levels):
            absent.append(names[e])
            continue
        rows.append(row(names[e].capitalize(), [meter(v, EMOTION_COLORS[e]) for v in levels], levels))
    if absent:
        rows.append(f'<tr><td colspan="{len(columns) + 2}" class="note" style="text-align:left">'
                    f'Ausentes nas {len(columns)} versões: {", ".join(absent)}</td></tr>')
    return f'<table class="tp-compare"><tr>{head}</tr>{"".join(rows)}</table>'


def polarity_stack(counts: dict[str, int], colors: dict[str, str]) -> str:
    """A repartição da polaridade numa só barra, com a legenda e os números por baixo."""
    total = sum(counts.values()) or 1
    bar = "".join(f'<span style="width:{100 * n / total:.2f}%;background:{colors[p]}"></span>'
                  for p, n in counts.items() if n)
    legend = "".join(f'<span class="dot" style="background:{colors[p]}"></span><span>{POLARITY_TEXT[p]}</span>'
                     f'<span class="n">{100 * n / total:.0f}% ({n})</span>' for p, n in counts.items())
    return f'<div class="tp-stack">{bar}</div><div class="tp-legend">{legend}</div>'


def meta(items: list[tuple[str, str]]) -> str:
    """Uma linha de metadados: pares (etiqueta, valor) em texto pequeno."""
    spans = "".join(f"<span>{html.escape(k)} <b>{html.escape(v)}</b></span>" for k, v in items)
    return f'<div class="tp-meta">{spans}</div>'


def dot(color: str) -> str:
    return f'<span class="tp-dot" style="background:{color or NONE_COLOR}"></span>'


# --- Barras de percentagem (HTML, a mesma grelha das bolinhas) ---------------------------------

def share_rows(values: dict[str, float], names: dict[str, str], emotions: list[str],
               label: Callable[[float], str] = lambda v: f"{v:.0f}%") -> str:
    """Uma barra fina por emoção (0 a 100), na cor da emoção, ordenadas da maior para a menor."""
    order = sorted((e for e in emotions if e in values), key=lambda e: -values[e])
    cells = []
    for e in order:
        v = max(0.0, min(100.0, float(values[e])))
        cells.append(f'<span class="name{"" if v else " off"}">{names[e].capitalize()}</span>'
                     f'<span class="tp-bar"><span style="width:{v:.1f}%;background:{EMOTION_COLORS[e]}"></span></span>'
                     f'<span class="pct">{label(v)}</span>')
    return f'<div class="tp-rows tp-shares">{"".join(cells)}</div>'


def intensity_columns(emotions: list[str], names: dict[str, str]) -> dict[str, Any]:
    """Colunas de intensidade 0–3 como barras de progresso numa st.dataframe."""
    return {names[e]: st.column_config.ProgressColumn(names[e], min_value=0, max_value=3, format="%d",
                                                      width="small")
            for e in emotions}
