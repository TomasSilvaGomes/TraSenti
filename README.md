<h1 align="center">TraSenti</h1>

<p align="center"><b>Emoções para multilingua e tradução para textos em português</b>

![O ecrã inicial do TraSenti: os dois modos, a barra para escrever e quatro exemplos](imagens/app.jpg)

## Sobre o projeto

O TraSenti é uma app com dois modos:

- **Análise de sentimentos.** Recebe um texto ou vários (um por linha, ou num ficheiro .csv ou .txt). Mostra as seis emoções do BRIGHTER (raiva, nojo, medo, alegria, tristeza e surpresa), cada uma com a intensidade de 0 a 3, e também a polaridade e a magnitude. Com vários textos, mostra ainda o Net Sentiment Score.
- **Tradução Brasil → Portugal.** O AMALIA e o Qwen adaptam um texto do Brasil para português de Portugal, e o PtVId diz em que variedade ficou cada versão.

A app só aceita textos em português e, no modo de tradução, só textos do Brasil. Os palavrões aparecem mascarados no ecrã.

O projeto inclui também dois estudos:

- **Avaliação:** mede se os modelos reconhecem as emoções em 2 226 textos do Brasil anotados por pessoas.
- **PT-BR vs PT-PT:** o AMALIA reescreveu 800 desses textos em português de Portugal, com as mesmas anotações. As duas versões diferem só na variedade, e os modelos são avaliados em ambas.

Principais resultados:

- **O Qwen é o modelo que melhor reconhece as emoções**, por isso é o que a app usa. Tem macro-F1 de 0,608 nas 4 emoções comuns aos três modelos e de 0,487 nas 6, mas deteta emoções a mais e exagera a intensidade.
- **A variedade, sozinha, não muda a nota.** A diferença de macro-F1 entre PT-PT e PT-BR vai de −0,001 a +0,012 e não é significativa em nenhum modelo.
- **O LLM português não faz melhor em PT-PT:** o AMALIA tem macro-F1 de 0,451 nesses textos e o Qwen de 0,492.

## Arquitetura

Tudo corre no computador. Os LLM correm no Ollama, que só aceita pedidos locais. Só é preciso Internet na primeira vez, para descarregar os dados e os modelos.

![Arquitetura em quatro fases (fontes, preparação, modelos, resultados): o texto do utilizador passa pelo filtro de português e os dados do BRIGHTER, com 800 textos em PT-PT escritos pelo AMALIA, vão para os quatro modelos, servidos neste computador pelo Ollama; daí saem as respostas para a app e as previsões para os estudos](imagens/arquitetura_trasenti.png)

Na raiz estão o arranque (`trasenti.sh`), a entrada da app (`streamlit_app.py`) e a configuração (`config.yaml`). O resto do código está organizado em pastas, uma por tema:

| Pasta | O que tem |
|---|---|
| `app/` | A interface: os dois modos, o estilo e o desenho do fundo |
| `modelos/` | Os quatro modelos e o download dos que não vêm pelo Ollama |
| `nucleo/` | O que a app e os estudos partilham: configuração, limpeza dos textos, análise das emoções e reescrita em PT-PT |
| `experiencias/` | Os dois estudos e as métricas |
| `results/` | Os resultados dos estudos: tabelas, métricas, as respostas de cada modelo a cada texto e as respostas dos LLM guardadas |
| `tests/` | 68 testes automáticos, que não chamam os modelos |
| `static/`, `.streamlit/` | A letra Figtree (licença SIL OFL), o desenho do fundo e o tema da app |

## Fontes de dados

- **BRIGHTER, conjunto do Brasil** (SemEval-2025 Task 11, CC BY 4.0): publicações em redes sociais do Brasil, com a intensidade de 0 a 3 de cada uma das seis emoções, anotada por pessoas. Usam-se 200 textos de desenvolvimento, para escolher o limiar do XLM-EMO, e os 2 226 de teste. São descarregados numa versão fixa. A limpeza troca links por `http` e menções por `@user`, junta espaços seguidos e encurta letras repetidas ("kkkkkkkk" passa a "kkk").
- **Dados gerados por LLM:**
  - **A versão PT-PT dos 800 textos do estudo**, escrita pelo AMALIA a partir dos originais.
  - **As respostas do Qwen e do AMALIA** a cada texto dos dois estudos: cerca de 8 500 respostas, guardadas em `results/`. Com elas, os resultados refazem-se sem voltar a chamar os LLM.
- **Textos escritos na app:** são analisados na hora e não ficam guardados.

## Modelos

Nenhum modelo foi treinado neste projeto: usam-se tal como foram publicados.

| Modelo | O que é | Para que serve |
|---|---|---|
| **Qwen3-VL 8B Instruct** (Ollama) | LLM multilingue, 8B | É o modelo da app: lê as seis emoções e a intensidade sem exemplos (zero-shot) e responde em JSON validado. Também traduz |
| **AMALIA 9B** (DPO, GGUF Q4_K_M, Ollama) | LLM de português de Portugal, 9B | Reescreve os textos em PT-PT para o estudo e traduz na app. Também foi avaliado nas emoções |
| **XLM-EMO** | XLM-R treinado em Twitter, 278M | Dá uma segunda opinião na app. Só conhece 4 emoções (raiva, medo, alegria e tristeza) e não dá intensidade |
| **PtVId** | BERT-large, 334M | Diz se um texto é PT-PT ou PT-BR. Verifica as reescritas do estudo e as traduções da app |

Antes de qualquer texto chegar aos modelos, o py3langid, um detetor de língua pequeno, confirma que está em português.

## Como usar

É preciso o [uv](https://docs.astral.sh/uv/) e o [Ollama](https://ollama.com).

Na pasta do projeto:

```bash
./trasenti.sh                # abre a app 
./trasenti.sh experiencias   # refaz os dois estudos
```

O `trasenti.sh` faz o seguinte:

- instala as bibliotecas nas versões do `uv.lock`;
- descarrega o que faltar;
- liga o Ollama só para este computador;
- abre a app ou corre os estudos.



## Links para os modelos e datasets usados

**Datasets**
- BRIGHTER (intensidades das emoções): [huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-intensities](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-intensities). Artigo: [BRIGHTER, ACL 2025](https://aclanthology.org/2025.acl-long.436)

**Modelos**
- Qwen3-VL 8B Instruct: [huggingface.co/Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), e no Ollama: [ollama.com/library/qwen3-vl](https://ollama.com/library/qwen3-vl)
- AMALIA: [huggingface.co/amalia-llm](https://huggingface.co/amalia-llm). A versão usada aqui (GGUF Q4_K_M): [huggingface.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF](https://huggingface.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF). Relatório técnico: [arXiv 2603.26511](https://arxiv.org/abs/2603.26511)
- XLM-EMO: [huggingface.co/MilaNLProc/xlm-emo-t](https://huggingface.co/MilaNLProc/xlm-emo-t)
- PtVId: [huggingface.co/liaad/PtVId](https://huggingface.co/liaad/PtVId)
- py3langid: [github.com/adbar/py3langid](https://github.com/adbar/py3langid)
