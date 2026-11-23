# SentiMZ

Análise de sentimentos em português de Moçambique, a correr 100% localmente (Trabalho Final de CLN).

## Ficheiros

| Ficheiro | Para que serve |
|---|---|
| `config.yaml` | Toda a configuração: dados, regimes, modelos, hiperparâmetros |
| `common.py` | Peças partilhadas: configuração, leitura dos dados, GPU/CPU |
| `prepare_data.py` | Descarrega e limpa os tweets → `data/` |
| `download_models.py` | Descarrega e testa os modelos → `models/` |
| `evaluate.py` | Métricas e gravação de resultados, iguais para todas as experiências |
| `llm.py` | Cliente do LLM local (Ollama); só aceita endereços da própria máquina |
| `app.py` | Aplicação local para classificar comentários e resumir temas |
| `experiments/NN_nome/run.py` | Uma experiência; os resultados ficam na mesma pasta |
| `tests/` | Testes automáticos |

As pastas `data/` e `models/` são criadas pelos scripts e não vão no .zip.

## Experiências

| Pasta | O que faz | Resultados |
|---|---|---|
| `00_eda` | Estatísticas dos dados | `classes_*.csv`, `comprimentos_*.csv` |
| `01_baseline` | TF-IDF + regressão logística | `metrics.json`, `predictions.csv` |
| `02_encoder` | Fine-tuning do XLM-R Twitter, 3 sementes por regime | `metrics.json`, `predictions.csv`, modelo da app em `models/sentimz_best` |
| `03_llm` | LLM local, zero-shot e few-shot | `metrics.json`, `predictions.csv`, `raw_responses.jsonl` |
| `04_learning_curve` | Baseline e encoder com 10–100 % do treino MZ | `metrics.json` |
| `05_compare` | Junta tudo para o relatório | tabelas `.csv`/`.tex`, figuras `.pdf` |

Regimes de treino (em `config.yaml`): `br` (só Brasil, validação BR), `mz` (só Moçambique), `br_mz` (os dois). O teste principal é sempre o de Moçambique.

## 1. Preparar (precisa de Internet só esta vez)

```bash
uv sync
uv run python prepare_data.py
uv run python download_models.py
ollama pull qwen3-vl:8b-instruct     # o LLM (≈6 GB); o Ollama tem de estar instalado
```

Depois disto, o projeto funciona sem Internet.

- **Mac (Apple Silicon):** usa a GPU via MPS.
- **PC com NVIDIA:** o `uv sync` instala o PyTorch com CUDA 13.0. Precisa de um driver NVIDIA recente (`nvidia-smi` deve mostrar CUDA 13.0 ou superior).

## 2. Verificar que tudo corre (≈2 min)

```bash
uv run pytest
uv run python -m experiments.02_encoder.run --smoke
uv run python -m experiments.03_llm.run --smoke
uv run python -m experiments.04_learning_curve.run --smoke
```

Os ensaios `--smoke` usam poucos tweets e não gravam nada.

## 3. Correr as experiências completas

```bash
uv run python -m experiments.00_eda.run
uv run python -m experiments.01_baseline.run            # segundos
uv run python -m experiments.02_encoder.run             # ≈1,5 h no Mac M4
uv run python -m experiments.03_llm.run                 # ≈2–3 h no Mac M4 (9 064 pedidos)
uv run python -m experiments.04_learning_curve.run      # ≈1 h no Mac M4
uv run python -m experiments.05_compare.run             # segundos
```

Os tempos foram medidos no Mac M4; numa GPU NVIDIA devem ser menores.
O `03_llm` pode ser interrompido: ao voltar a correr, continua de onde parou.
Para correr o LLM numa amostra, muda `llm.max_tweets_per_test` no `config.yaml`.

## 4. App

```bash
uv run python app.py            # abre em http://127.0.0.1:7860 (só nesta máquina)
uv run python app.py --check    # testa o modelo e o LLM sem abrir a app
```

## Dados

| Fonte | Variedade | Uso |
|---|---|---|
| AfriSenti `por` (CC-BY 4.0) | Português de Moçambique | Treino, validação e teste principal |
| cardiffnlp `tweet_sentiment_multilingual` (portuguese) | Português do Brasil | Fonte da transferência |
