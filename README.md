# SentiMZ

Que emoções há num texto em português, e com que intensidade? Dois modelos já prontos (sem treino)
avaliados em português de Moçambique e do Brasil, e uma app local para os usar. Tudo corre nesta
máquina, sem APIs externas (Trabalho Final de CLN).

## A ideia

| | XLM-EMO | LLM local |
|---|---|---|
| Modelo | `MilaNLProc/xlm-emo-t` (XLM-R de Twitter, 278M) | `qwen3-vl:8b-instruct` via Ollama |
| Emoções | 4: raiva, medo, alegria, tristeza | 6: raiva, nojo, medo, alegria, tristeza, surpresa |
| Intensidade | não | sim, 0–3 |
| Como se usa | inferência; limiar de confiança escolhido na partição dev | zero-shot, resposta em JSON validado |

Os dois são comparados nas 4 emoções que têm em comum. O LLM é também avaliado nas 6 emoções e
na intensidade. A app usa o LLM (seis emoções e intensidade) e mostra o XLM-EMO como segunda opinião.

**Resultados (macro-F1 no teste, 4 emoções em comum):** Moçambique 0,418 (LLM) vs. 0,354 (XLM-EMO);
Brasil 0,617 vs. 0,575. Intensidade no Brasil (LLM): Pearson 0,513. O LLM marca emoções a mais em
títulos de notícias (vê alguma emoção em 97% dos textos; os anotadores em 54%) e tende a exagerar a
intensidade.

## Dados

BRIGHTER (SemEval-2025 Task 11, CC-BY 4.0), em versões fixas:

| Conjunto | Variedade | Textos | Etiquetas |
|---|---|---|---|
| `mz` (`ptmz`) | Moçambique, títulos de notícias | 514 dev · 1 552 teste | cada emoção presente ou ausente |
| `br` (`ptbr`) | Brasil, redes sociais | 200 dev · 2 226 teste | intensidade 0–3 de cada emoção |

Também foi testada a **AMALIA** (`AMALIA-9B-0626-DPO`, LLM português PT-PT, Apache-2.0) com o mesmo
prompt (`llm.other_models` no `config.yaml`). Entra na avaliação para comparar, mas não é o LLM da app.

## Métricas

- **Emoções** (as da SemEval-2025 Task 11): F1 da presença de cada emoção e macro-F1 (média entre
  emoções), micro-F1, accuracy por decisão e "texto todo certo"; precisão e recall por emoção.
- **Intensidade:** correlação de Pearson entre a intensidade verdadeira e a prevista (média entre emoções).
- **Polaridade** derivada das emoções (alegria = positivo; raiva, nojo, medo, tristeza = negativo;
  misto = empate; a surpresa não conta): accuracy e macro-F1; **Net Sentiment Score** (% positivos −
  % negativos) previsto vs. real; **magnitude** (a maior intensidade do texto, 0–3).

## Ficheiros

| Ficheiro | Para que serve |
|---|---|
| `config.yaml` | Toda a configuração: dados, modelos, emoções, app |
| `prepare_data.py` | Descarrega e limpa o BRIGHTER → `data/` |
| `download_models.py` | Descarrega o XLM-EMO → `models/` e confirma o LLM no Ollama |
| `encoder.py` | XLM-EMO: probabilidades e passagem a presença com limiar |
| `llm.py` | Cliente do LLM local (só aceita endereços da própria máquina) |
| `evaluate.py` | Métricas e tabelas LaTeX |
| `run.py` | A experiência: avalia os dois modelos e grava `results/` |
| `streamlit_app.py` | A app local (Streamlit): navegação entre as páginas |
| `app_pages/` | As 4 páginas da app: analisar, vários textos, explorar dados, resultados |
| `analysis.py` | Lógica da app sem interface (ler textos, resumir, tabelas para gráficos) e cores |
| `ui.py` | Peças partilhadas da app: modelos em cache, estilo (cartões, animações) e gráficos ECharts |
| `.streamlit/config.toml` | Tema branco suave; sem estatísticas enviadas; só acessível nesta máquina |
| `tests/` | Testes automáticos |

`data/` e `models/` são criadas pelos scripts e não vão para o git nem para o .zip.

## 1. Preparar (precisa de Internet só esta vez)

```bash
uv sync
uv run python prepare_data.py
uv run python download_models.py
ollama pull qwen3-vl:8b-instruct     # ≈6 GB; o Ollama tem de estar instalado e a correr
```

- **Mac (Apple Silicon):** usa a GPU via MPS.
- **PC com NVIDIA:** o `uv sync` instala o PyTorch com CUDA 13.0 (`nvidia-smi` deve mostrar CUDA 13.0 ou superior).

## 2. Verificar (≈1 min)

```bash
uv run pytest
uv run python run.py --smoke     # 30 textos por conjunto, não grava nada
uv run python analysis.py --check   # os dois modelos em 4 frases de exemplo
```

## 3. Experiência

```bash
uv run python run.py
```

Grava em `results/`: `metrics.json`, `predictions_<conjunto>.csv`, as tabelas `dados`,
`tabela_principal`, `tabela_emocoes` e `tabela_polaridade` (`.csv` e `.tex`, com booktabs) e as
figuras `f1_por_emocao.pdf`, `precisao_recall.pdf`, `prevalencia.pdf`, `polaridade.pdf` e
`intensidades.pdf`. Se for interrompida, continua de onde parou
(as respostas do LLM ficam em `results/llm_raw.jsonl`).

## 4. App

```bash
uv run streamlit run streamlit_app.py     # abre em http://127.0.0.1:8501 (só nesta máquina)
```

- **Analisar** (página inicial): escreve um texto e vê a emoção dominante, a polaridade, a magnitude
  (medidor 0–3) e a intensidade de cada uma das seis emoções; o XLM-EMO como segunda opinião.
- **Vários textos:** colar, carregar um `.csv`/`.txt` ou usar uma amostra do BRIGHTER; números
  principais e separadores com o resumo (polaridade e emoções), exemplos, tabela para descarregar e,
  na amostra, a comparação com os anotadores.
- **Explorar dados:** que emoções há no BRIGHTER, como os modelos se comparam com os anotadores,
  que emoções aparecem juntas e os próprios textos.
- **Resultados:** as três conclusões principais e, por conjunto, as emoções (F1), a polaridade
  (Net Sentiment Score) e a intensidade (magnitude e matriz verdadeira vs. prevista).

Tema branco suave, gráficos animados (Apache ECharts, incluído no Streamlit) e cartões que entram
com uma animação curta; sem animações para quem as desligou no sistema. Tudo funciona sem Internet.
