#!/usr/bin/env bash
# Prepara o que faltar e abre a app.
# Uso: ./launch.sh
# Pode correr-se sempre: o que já está feito não se repete.
set -euo pipefail

cd "$(dirname "$0")"
unset VIRTUAL_ENV   # usa sempre o .venv do projeto, mesmo que outro ambiente esteja ativo

info() { printf '\n\033[1m▸ %s\033[0m\n' "$1"; }
fail() { printf '\n\033[31m✗ %s\033[0m\n' "$1" >&2; exit 1; }

# 1. Ferramentas
command -v uv >/dev/null || fail "Falta o uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v ollama >/dev/null || fail "Falta o Ollama: https://ollama.com/download"

# 2. Python e bibliotecas (versões do uv.lock)
info "Ambiente Python"
uv sync --quiet

# Lê valores do config.yaml (para não os repetir aqui)
config() { uv run --quiet python -c "from common import load_config; c = load_config(); print($1)"; }

# 3. Dados: só se faltarem ou forem de outra versão
info "Dados (BRIGHTER)"
if uv run --quiet python -c "
from common import load_config, load_dataset
c = load_config()
for name in c['datasets']:
    load_dataset(c, name, 'test')" 2>/dev/null; then
  echo "OK já preparados"
else
  uv run python prepare_data.py --force   # repõe ficheiros em falta ou de outra versão
fi

# 4. XLM-EMO: só se faltar
info "Modelo XLM-EMO"
if [[ -f "$(config "c['paths']['models'] + '/' + c['encoder']['folder']")/config.json" ]]; then
  echo "OK já descarregado"
else
  uv run python download_models.py
fi

# 5. Ollama: liga-o só nesta máquina (127.0.0.1) se ainda não estiver a correr
info "Ollama"
host="$(config "c['llm']['host']")"
started_ollama=""
if ! curl -sf "$host/api/version" >/dev/null; then
  OLLAMA_HOST="${host#http://}" ollama serve >/dev/null 2>&1 &
  started_ollama=$!
  trap 'kill "$started_ollama" 2>/dev/null || true' EXIT   # ao sair, desliga o que ligámos
  for _ in {1..30}; do curl -sf "$host/api/version" >/dev/null && break; sleep 0.5; done
  curl -sf "$host/api/version" >/dev/null || fail "O Ollama não arrancou. Abre a app Ollama e tenta de novo."
fi
echo "OK a correr em $host"

# 6. LLM principal: só se faltar (a AMALIA só é precisa para o run.py)
model="$(config "c['llm']['ollama_model']")"
if ollama list | awk 'NR > 1 {print $1}' | grep -qxF "$model"; then
  echo "OK $model já está no Ollama"
else
  ollama pull "$model"
fi

# 7. Resultados da experiência (a página Resultados precisa deles)
[[ -f results/metrics.json ]] || echo "Aviso: faltam os resultados. Para os gerar (≈20 min com GPU): uv run python run.py"

# 8. A app
info "A abrir a app em http://127.0.0.1:8501 (Ctrl+C para sair)"
uv run streamlit run streamlit_app.py
