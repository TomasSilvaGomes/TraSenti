"""Desenha o fundo do TraSenti em cinco peças, que o CSS (ui.py) põe nas margens de qualquer ecrã:
  fundo_frases_br.svg / fundo_brasil.svg     margem esquerda: frases do Brasil (em cima) e o Brasil (em baixo)
  fundo_portugal.svg / fundo_frases_pt.svg   margem direita: Portugal (em cima) e as mesmas frases de Portugal
  fundo_rota.svg                             a rota a pontos, por baixo do conteúdo, de uma margem à outra
Cada peça ajusta-se à caixa que o CSS lhe dá (preserveAspectRatio meet), encostada ao lado do conteúdo. Contornos do Natural Earth 1:50m (domínio público).
Feito em código para este trabalho (não foi tirado da Internet nem gerado por IA); só os contornos dos países
vêm de dados, do Natural Earth 1:50m (domínio público), que não vão na entrega:
  curl -L -o paises.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson
  uv run python -m app.desenhar_fundo paises.geojson static/Figtree-500.woff2 static"""
import base64
import json
import math
import sys
from pathlib import Path

from nucleo.analysis import EMOTION_COLORS as COLORS

geo_path, font_path, out_dir = sys.argv[1:4]
features = {f["properties"]["ADM0_A3"]: f["geometry"]
            for f in json.loads(Path(geo_path).read_text(encoding="utf-8"))["features"]}
SECONDARY = "#55506a"
FONT = base64.b64encode(Path(font_path).read_bytes()).decode()
STYLE = f"""<style>
@font-face {{ font-family: "Figtree"; font-weight: 500; src: url(data:font/woff2;base64,{FONT}) format("woff2"); }}
text {{ font-family: Figtree, sans-serif; font-weight: 500; font-size: 17px; fill: {SECONDARY}; }}
.pais {{ font-size: 16px; letter-spacing: .02em; }}
</style>"""


def mainland(code):
    """O maior polígono do país (sem ilhas: Açores, Madeira, Baleares, Canárias)."""
    g = features[code]
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    return max((p[0] for p in polys), key=len)


def simplify(points, tol):
    """Douglas-Peucker: tira os pontos que não mudam a forma a mais de tol unidades."""
    if len(points) < 3:
        return points
    (x1, y1), (x2, y2) = points[0], points[-1]
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy) or 1e-9
    far, idx = 0.0, 0
    for i, (x, y) in enumerate(points[1:-1], start=1):
        d = abs(dy * x - dx * y + x2 * y1 - y2 * x1) / norm
        if d > far:
            far, idx = d, i
    if far <= tol:
        return [points[0], points[-1]]
    return simplify(points[:idx + 1], tol)[:-1] + simplify(points[idx:], tol)


def projector(k, lat0, lon_a, lat_a):
    """Projeção equirretangular local: k unidades por grau de latitude; (lon_a, lat_a) fica em (0, 0)."""
    c = math.cos(math.radians(lat0))
    return lambda lon, lat: ((lon - lon_a) * c * k, (lat_a - lat) * k)


def path(code, proj, tol=0.6):
    pts = [proj(lon, lat) for lon, lat in mainland(code)]
    half = len(pts) // 2   # um contorno fechado começa e acaba no mesmo ponto: simplifica-se em duas metades
    pts = simplify(pts[:half + 1], tol)[:-1] + simplify(pts[half:], tol)
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"


def bubble(x, y, text, color, tail="left"):
    """Um balão de conversa com a bolinha da emoção; a largura segue o texto (Figtree 17px ≈ 8,6 por letra)."""
    w = 46 + 8.6 * len(text)
    tx = x + 20 if tail == "left" else x + w - 20
    return (f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="42" rx="21" fill="#fff" fill-opacity=".6"/>'
            f'<path d="M{tx - 7:.1f} {y + 40} L{tx:.1f} {y + 52} L{tx + 7:.1f} {y + 40} Z" fill="#fff" fill-opacity=".6"/>'
            f'<circle cx="{x + 22:.1f}" cy="{y + 21}" r="6" fill="{color}"/>'
            f'<text x="{x + 36:.1f}" y="{y + 27}">{text}</text>')


BR_SAYS = [("tô com saudade", "sadness"), ("que legal!", "joy"), ("tô muito bravo", "anger")]
PT_SAYS = [("estou com saudades", "sadness"), ("que fixe!", "joy"), ("estou muito chateado", "anger")]
BW = 300   # largura do desenho dos balões

br_bubbles = "".join(bubble(18 * i, 66 * i, t, COLORS[c]) for i, (t, c) in enumerate(BR_SAYS))
pt_bubbles = "".join(bubble(BW - (46 + 8.6 * len(t)) - 18 * (2 - i), 66 * i, t, COLORS[c], tail="right")
                     for i, (t, c) in enumerate(PT_SAYS))

# Brasil inteiro, encostado ao canto de baixo, do lado do conteúdo (de onde parte a rota)
br = projector(10, -12, -74.2, 5.6)
brasil = path("BRA", br)
bw, bh = br(-34.6, -34.0)
left_text = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {BW} 186" preserveAspectRatio="xMinYMin meet">
{STYLE}{br_bubbles}</svg>
"""
brasil_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 {bw + 16:.0f} {bh + 16:.0f}" preserveAspectRatio="xMaxYMax meet">
{STYLE}<path d="{brasil}" fill="{COLORS['surprise']}" fill-opacity=".2" stroke="{COLORS['surprise']}" stroke-opacity=".55"
      stroke-width="1.5" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<text class="pais" x="{bw * .3:.0f}" y="{bh * .42:.0f}">Brasil</text>
</svg>
"""

# Portugal maior do que à escala para se reconhecer; Espanha só em contorno, cortada à direita
pt = projector(40, 40, -9.9, 44.2)
portugal = path("PRT", pt)
espanha = path("ESP", pt)
lisboa = pt(-9.14, 38.72)
iw, ih = 330, pt(-9.9, 36.6)[1]
portugal_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {iw} {ih + 40:.0f}" preserveAspectRatio="xMinYMin meet">
{STYLE}<path d="{espanha}" fill="none" stroke="{SECONDARY}" stroke-opacity=".28" stroke-width="1.2" stroke-linejoin="round"/>
<path d="{portugal}" fill="{COLORS['anger']}" fill-opacity=".24" stroke="{COLORS['anger']}" stroke-opacity=".6"
      stroke-width="1.5" stroke-linejoin="round"/>
<circle cx="{lisboa[0]:.1f}" cy="{lisboa[1]:.1f}" r="6" fill="{COLORS['anger']}"/>
<text class="pais" x="{lisboa[0] - 10:.0f}" y="{ih + 26:.0f}">Portugal</text>
</svg>
"""
right_text = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {BW} 186" preserveAspectRatio="xMaxYMin meet">
{STYLE}{pt_bubbles}</svg>
"""

# A rota: 900 × 150, por baixo da coluna do conteúdo (800 px), de uma margem à outra
route = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 150" width="900" height="150">
<path d="M14 24 C 14 140, 886 140, 886 24" fill="none" stroke="{COLORS['joy']}" stroke-opacity=".75" stroke-width="4"
      stroke-linecap="round" stroke-dasharray="0 13"/>
<circle cx="14" cy="18" r="6" fill="{COLORS['surprise']}"/>
<circle cx="886" cy="18" r="6" fill="{COLORS['anger']}"/>
</svg>
"""
for name, svg in [("fundo_frases_br.svg", left_text), ("fundo_brasil.svg", brasil_svg),
                  ("fundo_portugal.svg", portugal_svg), ("fundo_frases_pt.svg", right_text), ("fundo_rota.svg", route)]:
    (Path(out_dir) / name).write_text(svg, encoding="utf-8")
    print(name, len(svg), "bytes")
