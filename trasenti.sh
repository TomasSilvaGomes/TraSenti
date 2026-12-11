#!/usr/bin/env bash
# TraSenti: prepara o que faltar e abre a app, ou corre as experiências do relatório.
# Uso:
#   ./trasenti.sh                 abre a app em http://127.0.0.1:8501
#   ./trasenti.sh experiencias    corre a avaliação e o estudo (≈2 h com GPU na 1.ª vez; depois, segundos)
# Pode correr-se sempre: o que já está feito não se repete (as respostas dos LLM ficam guardadas).
set -euo pipefail

cd "$(dirname "$0")"
unset VIRTUAL_ENV   # usa sempre o .venv do projeto, mesmo que outro ambiente esteja ativo

info() { printf '\n\033[1m▸ %s\033[0m\n' "$1"; }
fail() { printf '\n\033[31m✗ %s\033[0m\n' "$1" >&2; exit 1; }

mode="${1:-app}"
[[ "$mode" == app || "$mode" == experiencias ]] || fail "Uso: ./trasenti.sh [app|experiencias]"

# 1. Ferramentas
command -v uv >/dev/null || fail "Falta o uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v ollama >/dev/null || fail "Falta o Ollama: curl -fsSL https://ollama.com/install.sh | sh"

# 2. Python e bibliotecas (versões do uv.lock)
info "Ambiente Python"
uv sync --quiet

# Lê valores do config.yaml (para não os repetir aqui)
config() { uv run --quiet python -c "from nucleo.common import load_config; c = load_config(); print($1)"; }

# 3. Dados: só para as experiências (a app não os usa), e só se faltarem ou forem de outra versão
if [[ "$mode" == experiencias ]]; then
  info "Dados (BRIGHTER Brasil)"
  if uv run --quiet python -c "
from nucleo.common import load_config, load_dataset
c = load_config()
for name in c['datasets']:
    for split in c['splits']:
        load_dataset(c, name, split)" 2>/dev/null; then
    echo "OK já preparados"
  else
    uv run python -m nucleo.prepare_data --force   # repõe ficheiros em falta ou de outra versão
  fi
fi

# 4. XLM-EMO e PtVId: só se faltarem
info "Modelos XLM-EMO e PtVId"
models="$(config "c['paths']['models']")"
if [[ -f "$models/$(config "c['encoder']['folder']")/config.json" && \
      -f "$models/$(config "c['variety_id']['folder']")/config.json" ]]; then
  echo "OK já descarregados"
else
  uv run python -m modelos.download_models
fi

# 5. Ollama: liga-o só nesta máquina (127.0.0.1) se ainda não estiver a correr
info "Ollama"
host="$(config "c['llm']['host']")"
if ! curl -sf "$host/api/version" >/dev/null; then
  OLLAMA_HOST="${host#http://}" ollama serve >/dev/null 2>&1 &
  started_ollama=$!
  trap 'kill "$started_ollama" 2>/dev/null || true' EXIT   # ao sair, desliga o que ligámos
  for _ in {1..30}; do curl -sf "$host/api/version" >/dev/null && break; sleep 0.5; done
  curl -sf "$host/api/version" >/dev/null || fail "O Ollama não arrancou. Abre a app Ollama e tenta de novo."
fi
echo "OK a correr em $host"

# 6. Os LLM (Qwen e AMALIA): só os que faltarem
for model in $(config "' '.join(sorted({*c['llm']['models'].values(), c['localize']['model']}))"); do
  if ollama list | awk 'NR > 1 {print $1}' | grep -qxF "$model"; then
    echo "OK $model já está no Ollama"
  else
    ollama pull "$model"
  fi
done

# 7. A app, ou as experiências (a app não precisa delas: os resultados são para o relatório)
if [[ "$mode" == app ]]; then
  info "A abrir a app em http://127.0.0.1:8501 (Ctrl+C para sair)"
  uv run streamlit run streamlit_app.py
else
  info "1/3 Avaliação nos 2 226 textos do Brasil (≈40 min na 1.ª vez)"
  uv run python -m experiencias.run --parte brasil
  info "2/3 Adaptar PT-BR -> PT-PT com o AMALIA (≈10 min na 1.ª vez)"
  uv run python -m nucleo.localize
  info "3/3 PtVId e os modelos nas duas versões (≈1 h na 1.ª vez)"
  uv run python -m experiencias.run --parte variedade
  echo
  echo "Feito: resultados em results/ e results/variedade/. Para abrir a app: ./trasenti.sh"
fi
