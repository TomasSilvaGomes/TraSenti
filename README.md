# SentiMZ

**O SentiMZ reconhece que emoções há num texto em português de Moçambique ou do Brasil, e com que intensidade, usando modelos de linguagem que correm todos nesta máquina, sem APIs externas.** (Trabalho Final de CLN)

## Arquitetura

O projeto tem duas partes que partilham os mesmos modelos: a **experiência** (`run.py`), que mede quão bem os modelos acertam nos textos anotados do BRIGHTER, e a **app** (`streamlit_app.py`), que os usa em textos novos e mostra os resultados da experiência.

```mermaid
flowchart LR
    HF[("BRIGHTER e XLM-EMO<br/>Hugging Face<br/>(só na preparação)")] -->|prepare_data.py| D[data/<br/>mz.csv · br.csv]
    HF -->|download_models.py| M[models/<br/>XLM-EMO]
    O[("Ollama<br/>127.0.0.1:11434<br/>Qwen · AMALIA")]

    D --> R[run.py<br/>a experiência]
    M --> R
    O --> R
    R -->|evaluate.py| RES[results/<br/>métricas · tabelas · figuras]

    D --> APP[streamlit_app.py<br/>+ app_pages/]
    M --> APP
    O --> APP
    RES --> APP
```

| Modelo | O que é | Emoções | Intensidade | Como se usa |
|---|---|---|---|---|
| **XLM-EMO** | `MilaNLProc/xlm-emo-t`, um XLM-R de Twitter (278M) | 4: raiva, medo, alegria, tristeza | não | inferência; o limiar de confiança é escolhido na partição dev |
| **Qwen** (LLM principal) | `qwen3-vl:8b-instruct` via Ollama | 6: + nojo e surpresa | sim, 0–3 | zero-shot, resposta em JSON validado por esquema |
| **AMALIA** (só comparação) | `AMALIA-9B-0626-DPO`, LLM português PT-PT (Apache-2.0) | 6 | sim, 0–3 | o mesmo prompt do Qwen |

Nenhum modelo é treinado neste projeto. A app usa o Qwen e mostra o XLM-EMO como segunda opinião.

| Ficheiro | Para que serve |
|---|---|
| `launch.sh` | Prepara o que faltar (bibliotecas, dados, modelos, Ollama) e abre a app |
| `config.yaml` | Toda a configuração: dados e versões, modelos, emoções, app |
| `common.py` | Peças partilhadas: ler a configuração, caminhos, GPU/CPU |
| `prepare_data.py` | Descarrega e limpa o BRIGHTER → `data/` |
| `download_models.py` | Descarrega o XLM-EMO → `models/` e confirma o LLM no Ollama |
| `encoder.py` | XLM-EMO: probabilidades e passagem a presença com limiar |
| `llm.py` | Cliente do LLM local; só aceita endereços da própria máquina |
| `evaluate.py` | Métricas e tabelas LaTeX |
| `run.py` | A experiência: avalia os modelos e grava `results/` |
| `streamlit_app.py` | A app (Streamlit): navegação entre as 4 páginas |
| `app_pages/` | As páginas: `texto.py`, `lote.py`, `dados.py`, `avaliacao.py` |
| `analysis.py` | Lógica da app sem interface: ler textos, polaridade, resumos, tabelas para gráficos |
| `ui.py` | Peças visuais da app: modelos em cache, estilo e gráficos (Apache ECharts) |
| `.streamlit/config.toml` | Tema da app; sem estatísticas enviadas; só acessível nesta máquina |
| `tests/` | Testes automáticos (37) |

## Reprodutibilidade

### O que está fixado

- **Dados:** o BRIGHTER é descarregado numa versão (commit) fixa, indicada no `config.yaml`.
- **Modelos:** o XLM-EMO também tem a versão fixada no `config.yaml`. Os LLM são identificados pela etiqueta do Ollama.
- **Bibliotecas:** versões exatas no `uv.lock`; o PyTorch é o 2.14 no Mac e no PC.
- **LLM:** temperatura 0 e semente fixa, por isso a mesma pergunta dá a mesma resposta. As respostas ficam guardadas em `results/llm_raw.jsonl`.
- **Limite:** em GPU diferentes (MPS ou CUDA) os números podem variar ligeiramente nas últimas casas decimais.

### Pré-requisitos

| Ferramenta | Para quê | Instalar |
|---|---|---|
| git | clonar o repositório | já vem no macOS; Windows: https://git-scm.com |
| uv | Python 3.12 e todas as bibliotecas | macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh \| sh` · Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Ollama | servir os LLM localmente | https://ollama.com/download (no Mac também `brew install ollama`) |

Espaço em disco: cerca de 15 GB (XLM-EMO ≈1 GB, cada LLM ≈6 GB, ambiente Python ≈2 GB).

- **Mac (Apple Silicon):** usa a GPU via MPS.
- **PC com NVIDIA:** o `uv sync` instala o PyTorch com CUDA 13.0. O `nvidia-smi` deve mostrar CUDA 13.0 ou superior.

**Atalho:** depois do `git clone`, `./launch.sh` faz o passo 1 (só o que falta, sem a AMALIA) e abre a app. Pode correr-se sempre: o que já está feito não se repete. (No Windows, corre-o no Git Bash.)

### 1. Instalar e preparar (precisa de Internet só esta vez)

```bash
git clone https://github.com/TomasSilvaGomes/sentimz.git
cd sentimz
uv sync                                    # cria o .venv com Python 3.12 e as bibliotecas
uv run python prepare_data.py              # BRIGHTER → data/
uv run python download_models.py           # XLM-EMO → models/ (e verifica o Ollama)
ollama pull qwen3-vl:8b-instruct           # LLM principal
ollama pull hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M   # só para a experiência
```

O Ollama tem de estar a correr: abre a app Ollama ou corre `ollama serve`. Depois disto, tudo funciona sem Internet.

Se não quiseres a AMALIA, apaga a linha `amalia:` em `llm.other_models` no `config.yaml`.

### 2. Verificar (≈1 min)

```bash
uv run pytest                        # 37 testes
uv run python run.py --smoke         # 30 textos por conjunto, não grava nada
uv run python analysis.py --check    # os dois modelos em 4 frases de exemplo
```

### 3. Correr a experiência (≈20 min com GPU)

```bash
uv run python run.py
```

Grava em `results/`:
- `metrics.json` e `predictions_<conjunto>.csv`;
- as tabelas `dados`, `tabela_principal`, `tabela_emocoes` e `tabela_polaridade`, em `.csv` e `.tex` (com booktabs);
- as figuras `f1_por_emocao.pdf`, `precisao_recall.pdf`, `prevalencia.pdf`, `polaridade.pdf` e `intensidades.pdf`.

Se for interrompida, continua de onde parou, porque as respostas do LLM ficam em `results/llm_raw.jsonl`.

## A app

```bash
./launch.sh                          # prepara o que faltar e abre a app
uv run streamlit run streamlit_app.py   # ou só abrir, se já está tudo preparado
```

Abre em http://127.0.0.1:8501 e só é acessível nesta máquina. O Ollama tem de estar a correr. As páginas **Explorar dados** e **Resultados** precisam de `data/` e `results/`: corre antes o `prepare_data.py` e o `run.py`.

### Como ler o que aparece

**Escala de intensidade** (usada em toda a app): 0 = ausente · 1 = baixa · 2 = moderada · 3 = alta.

**Polaridade**, calculada a partir das emoções:
- **positivo:** a alegria é a emoção mais forte;
- **negativo:** a raiva, o nojo, o medo ou a tristeza são mais fortes;
- **misto:** empate entre os dois lados;
- **neutro:** não há emoções.

A surpresa não conta para a polaridade, porque pode ser boa ou má.

**Analisar** (página inicial). Escreves um texto e o Qwen responde com:
- a **emoção dominante**, ou seja, a de maior intensidade;
- a **polaridade**;
- a **magnitude**: a intensidade da emoção mais forte, de 0 a 3, mostrada num medidor;
- uma barra de 0 a 3 para cada uma das seis emoções.

Por baixo aparece o **XLM-EMO como segunda opinião**: a confiança dele em cada uma das suas 4 emoções. Escolhe sempre uma, mesmo que o texto não tenha emoção.

**Vários textos.** Analisa um lote de textos (até 300, cerca de 1 s cada). Podes colá-los ou carregar um `.csv` (coluna `text`) ou `.txt` (um por linha). Mostra:
- os **números principais**:
  - textos analisados;
  - emoção predominante;
  - **Net Sentiment Score**: % de textos positivos menos % de negativos, de −100 a +100, em que um valor negativo quer dizer mais textos negativos;
  - magnitude média;
- **Resumo:** a polaridade dos textos e a percentagem com cada emoção;
- **Exemplos:** os textos mais intensos de cada emoção;
- **Tabela:** a intensidade de cada emoção em cada texto, para descarregar.

**Explorar dados.** Os textos de teste do BRIGHTER, com o que os anotadores marcaram:
- **Emoções:** percentagem de textos com cada emoção;
- **Anotadores vs. modelos:** a mesma percentagem segundo as pessoas e segundo cada modelo. Uma barra do modelo muito acima da das pessoas quer dizer que o modelo marca essa emoção a mais.

**Resultados.** Por conjunto:
- **Emoções:**
  - o macro-F1 de cada modelo (média do F1 das 4 emoções em comum) e a diferença para o XLM-EMO;
  - o F1 de cada emoção por modelo, de 0 a 1, em que 1 quer dizer que acerta sempre. O XLM-EMO não tem nojo nem surpresa.
- **Polaridade:** a distribuição da polaridade e o Net Sentiment Score das pessoas e de cada modelo, e a accuracy da polaridade.
- **Intensidade** (só no Brasil, porque os títulos de Moçambique só dizem se cada emoção está presente):
  - a magnitude média das pessoas e de cada modelo;
  - uma matriz da intensidade verdadeira contra a prevista, em que os valores na diagonal são acertos;
  - a correlação de Pearson.

## Dados e métricas

**Dados:** BRIGHTER (SemEval-2025 Task 11, CC-BY 4.0). Só se usam as partições dev (para escolher o limiar do XLM-EMO) e test (para avaliar).

| Conjunto | Variedade | Textos | Etiquetas |
|---|---|---|---|
| `mz` (`ptmz`) | Moçambique, títulos de notícias | 514 dev · 1 552 teste | cada emoção presente ou ausente |
| `br` (`ptbr`) | Brasil, redes sociais | 200 dev · 2 226 teste | intensidade 0–3 de cada emoção |

**Métricas:**
- **Emoções** (as da SemEval-2025 Task 11):
  - F1 da presença de cada emoção e macro-F1 (média entre emoções);
  - micro-F1, accuracy por decisão e "texto todo certo";
  - precisão e recall por emoção.
- **Intensidade:** correlação de Pearson entre a intensidade verdadeira e a prevista (média entre emoções).
- **Polaridade derivada das emoções:** accuracy e macro-F1; Net Sentiment Score previsto contra o real; magnitude.

O XLM-EMO e o Qwen são comparados nas 4 emoções que têm em comum. O Qwen e a AMALIA são também avaliados nas 6 emoções e na intensidade.

## Resultados principais

Macro-F1 no teste, nas 4 emoções em comum:

| Conjunto | Qwen | XLM-EMO |
|---|---|---|
| Moçambique | 0,418 | 0,354 |
| Brasil | 0,617 | 0,575 |

- **Intensidade no Brasil (Qwen):** Pearson 0,513.
- **O LLM marca emoções a mais em títulos de notícias:** vê alguma emoção em 97% dos textos, contra 54% segundo os anotadores.
- **O LLM tende a exagerar a intensidade.**

Os números completos estão em `results/`.
