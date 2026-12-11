"""Adaptar textos do Brasil (PT-BR) para português de Portugal (PT-PT) com um LLM local.

Uso:
    uv run python -m nucleo.localize           # a amostra do config.yaml (sample)
    uv run python -m nucleo.localize --smoke   # 10 textos, mostra o resultado, não grava nada

A adaptação muda só o que é próprio da variedade (vocabulário, você/tu, gerúndio, pronomes,
ortografia) e mantém o significado e a emoção. Assim, as anotações do BRIGHTER valem para as
duas versões, e a única diferença entre elas é a variedade.

Pode ser interrompido: as respostas ficam em data/localize_raw.jsonl e, ao voltar a correr,
continua de onde parou.

Os textos já vêm limpos do prepare_data.py (letras repetidas mais de 3 vezes ficam só 3:
"kkkkkkkk" -> "kkk"), porque o LLM entra em ciclo a copiar repetições longas.

Grava data/pares.csv: id, text_br, text_pt, estado e uma coluna por emoção (intensidade 0–3).
    estado = alterado (adaptado) · igual (o LLM não mudou nada) · falhou (resposta inválida ou
             erro do Ollama; text_pt fica igual ao original)
"""

import argparse
import json
import logging
import time
import urllib.error
from pathlib import Path
from typing import Any

import pandas as pd

from modelos.llm import chat, unload
from nucleo.common import load_config, load_dataset, path_of, setup_logging
from nucleo.prepare_data import normalize_text, squeeze_repeats

logger = logging.getLogger(__name__)

# Prompt v5: as regras do utilizador + exemplos inventados (nenhum vem do BRIGHTER) + regra dos
# palavrões.
SYSTEM_PROMPT = (
    'Adapta textos de redes sociais de português do Brasil para português de Portugal, como os escreveria naturalmente uma pessoa de Portugal.\n'
    'Tens de ter em conta a ortografia e vocabulário português de Portugal, aquando da mudança de PT-BR para PT-PT, muitas coisas mudam a nivel do vocabulário, e ortografia, e tens de ter em conta essas mudanças.\n'
    'Regras:\n'
    '- Mantém exatamente o mesmo significado, a mesma emoção e a mesma intensidade.\n'
    '- Muda só o que é próprio do Brasil: vocabulário (ônibus → autocarro, celular → telemóvel, trem → comboio, time → equipa), tratamento (você → tu, quando é informal), gerúndio (estou fazendo → estou a fazer), posição dos pronomes (me liga → liga-me), ortografia (econômico → económico, fato → facto quando quer dizer facto) e expressões e calão brasileiros (cara, galera, legal → pá, malta, fixe) e risos (kkk, rsrs → ahah).\n'
    '- Mantém o registo e o estilo do original: não corrijas erros, não ponhas maiúsculas nem pontuação que não existam, não tornes o texto mais formal, não encurtes nem resumas.\n'
    '- Mantém os emojis, hashtags, @user, http, palavras em inglês e abreviaturas que não sejam só brasileiras.\n'
    '- Palavrões: porra, merda, caralho, foda-se e pqp também se usam em Portugal, por isso mantém-nos. Nunca suavizes um palavrão.\n'
    '- Não inventes palavras: se não souberes adaptar uma parte, deixa-a igual.\n'
    '- Se nada for próprio do Brasil, devolve o texto igual.\n'
    '- Não expliques nem acrescentes nada.\n'
    'Exemplos:\n'
    'Brasil: Você viu o jogo ontem? Tô muito feliz, cara!!\n'
    'Portugal: Viste o jogo ontem? Estou muito feliz, pá!!\n'
    'Brasil: Perdi o ônibus de novo e meu celular descarregou 😡\n'
    'Portugal: Perdi o autocarro outra vez e o meu telemóvel ficou sem bateria 😡\n'
    'Brasil: Estou fazendo o trabalho, me liga mais tarde\n'
    'Portugal: Estou a fazer o trabalho, liga-me mais tarde\n'
    'Brasil: tá ligado quando vc esbarra no ex na rua kkk que vergonha mano\n'
    'Portugal: sabes quando dás de caras com o ex na rua ahah que vergonha pá\n'
    'Brasil: a gente ia sair mas minha mãe brigou comigo pqp\n'
    'Portugal: nós íamos sair mas a minha mãe ralhou comigo pqp\n'
    'Brasil: nossa que porra de dia, tô morrendo de cansaço e ainda vai rolar reunião\n'
    'Portugal: epá que porra de dia, estou a morrer de cansaço e ainda vai haver reunião\n'
    'Brasil: galera o bebê da minha irmã nasceu!!! to chorando muito 😭😭\n'
    'Portugal: malta o bebé da minha irmã nasceu!!! estou a chorar muito 😭😭\n'
    'Brasil: o jogo foi adiado para amanhã\n'
    'Portugal: o jogo foi adiado para amanhã\n'
    'Responde só com JSON no formato {"texto": "..."}.'
)
SCHEMA = {"type": "object", "properties": {"texto": {"type": "string"}}, "required": ["texto"]}


def localize_messages(text: str) -> list[dict[str, str]]:
    """A conversa enviada ao LLM para adaptar um texto (o mesmo pedido no estudo e na app)."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": squeeze_repeats(text)}]


def parse_localized(content: str, original: str, min_ratio: float, max_ratio: float) -> tuple[str, str]:
    """Lê a resposta do LLM. Devolve (texto PT-PT, estado).

    Uma resposta que não seja JSON, venha vazia ou com um tamanho muito diferente do original
    (sinal de que o modelo explicou, resumiu ou inventou) conta como "falhou" e fica o original.
    """
    try:
        text = normalize_text(json.loads(content)["texto"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return original, "falhou"
    ratio = len(text) / max(len(original), 1)
    if not text or not min_ratio <= ratio <= max_ratio:
        return original, "falhou"
    return text, "igual" if text == original else "alterado"


def sample_test(cfg: dict[str, Any]) -> pd.DataFrame:
    """A amostra do teste usada na experiência (sempre a mesma, fixada pela semente)."""
    test = load_dataset(cfg, "br", "test")
    n = cfg.get("sample")
    if n and n < len(test):
        test = test.sample(n, random_state=cfg["seed"]).sort_index().reset_index(drop=True)
    return test


def load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {r["key"]: r["content"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapta textos PT-BR para PT-PT com um LLM local.")
    parser.add_argument("--smoke", action="store_true", help="10 textos, mostra-os, não grava nada")
    parser.add_argument("--inicio", type=int, default=0,
                        help="com --smoke: a partir de que texto da amostra (para ver outros textos)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()
    spec, emotions = cfg["localize"], cfg["emotions"]
    data_dir = path_of(cfg, "data")
    test = sample_test(cfg)
    if args.smoke:
        test = test.iloc[args.inicio:args.inicio + 10]
    cache_path = data_dir / "localize_raw.jsonl"
    cache = {} if args.smoke else load_cache(cache_path)
    logger.info("A adaptar %d textos com %s", len(test), spec["model"])

    rows, asked, start = [], 0, time.perf_counter()
    out = None if args.smoke else cache_path.open("a", encoding="utf-8")
    try:
        for i, row in enumerate(test.itertuples(index=False), start=1):
            key = f"{spec['model']}|{row.id}"
            text_br = squeeze_repeats(row.text)
            if key in cache:
                content = cache[key]
            else:
                try:
                    content = chat(localize_messages(text_br), spec["model"], cfg["llm"], SCHEMA, cfg["seed"],
                                   spec["max_tokens"])
                except urllib.error.HTTPError as error:   # p. ex. "token repeat limit reached"
                    logger.warning("  %s: o Ollama recusou (%s), fica como 'falhou'", row.id, error.code)
                    content = ""
                asked += 1
                if out:
                    out.write(json.dumps({"key": key, "content": content}, ensure_ascii=False) + "\n")
                    out.flush()
            text_pt, state = parse_localized(content, text_br, spec["min_ratio"], spec["max_ratio"])
            rows.append({"id": row.id, "text_br": text_br, "text_pt": text_pt, "estado": state,
                         **{e: getattr(row, e) for e in emotions}})
            if args.smoke:
                logger.info("\n[%s] BR: %s\n%s PT: %s", state, text_br, " " * (len(state) + 2), text_pt)
            elif i % 100 == 0:
                logger.info("  %d/%d textos", i, len(test))
    finally:
        if out:
            out.close()

    if asked:
        unload(spec["model"], cfg["llm"])   # liberta a GPU para os passos seguintes
    pairs = pd.DataFrame(rows)
    shares = pairs["estado"].value_counts(normalize=True).mul(100).round(1).to_dict()
    seconds = (time.perf_counter() - start) / asked if asked else float("nan")
    logger.info("Estado das adaptações (%%): %s · %.2f s/texto pedido", shares, seconds)
    if args.smoke:
        logger.info("Ensaio rápido: nada gravado.")
        return
    pairs.to_csv(data_dir / "pares.csv", index=False)
    logger.info("Gravado %s", (data_dir / "pares.csv").relative_to(data_dir.parent))


if __name__ == "__main__":
    main()
