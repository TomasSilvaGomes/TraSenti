"""Testes da lógica da app (nucleo/analysis.py) e da app Streamlit, sem chamar os modelos."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from nucleo.analysis import (
    EXAMPLES,
    analyze_texts,
    dominant,
    parse_upload,
    split_lines,
    summarize,
    top_examples,
)
from nucleo.common import ROOT, load_config

CFG = load_config()
EMOTIONS, NAMES = CFG["emotions"], CFG["emotion_names"]


def results() -> pd.DataFrame:
    rows = [
        {"text": "que raiva!", "anger": 3},
        {"text": "irritante", "anger": 1},
        {"text": "que bom", "joy": 2},
        {"text": "reunião às 10h"},
    ]
    return pd.DataFrame([{**dict.fromkeys(EMOTIONS, 0), "valid": True, **r} for r in rows])


def test_split_lines_and_upload() -> None:
    assert split_lines("a\n\n b \n", 10) == ["a", "b"]
    assert parse_upload("c.csv", "text,outra\nolá,1\nadeus,2\n".encode(), 10) == ["olá", "adeus"]
    assert parse_upload("t.txt", "um\ndois\ntrês\n".encode(), 2) == ["um", "dois"]   # respeita o limite


def test_analyze_texts_marks_invalid_answers() -> None:
    answers = {"bom": {**dict.fromkeys(EMOTIONS, 0), "joy": 2}, "???": None}

    df = analyze_texts(list(answers), CFG, ask=answers.get)

    assert df["valid"].tolist() == [True, False]
    assert df.loc[0, "joy"] == 2 and df.loc[1, EMOTIONS].sum() == 0


def test_dominant_emotion() -> None:
    row = pd.Series({**dict.fromkeys(EMOTIONS, 0), "fear": 1, "sadness": 2})
    assert dominant(row, EMOTIONS) == "sadness"
    assert dominant(pd.Series(dict.fromkeys(EMOTIONS, 0)), EMOTIONS) is None


def test_summary_numbers() -> None:
    s = summarize(results(), EMOTIONS)

    assert s["n"] == 4 and s["with_emotion"] == 0.75
    assert s["dominant"] == "anger" and s["dominant_share"] == 0.5
    assert s["mean_intensity"] == 2.0
    assert s["per_emotion"]["anger"] == {"share": 0.5, "mean_intensity": 2.0, "levels": {1: 1, 2: 0, 3: 1}}


def test_top_examples_are_the_most_intense() -> None:
    assert top_examples(results(), "anger", 1) == [("que raiva!", 3)]


def test_polarity_magnitude_and_nss() -> None:
    from nucleo.analysis import magnitude, net_sentiment_score, polarity, with_polarity

    def row(**values: int) -> pd.Series:
        return pd.Series({**dict.fromkeys(EMOTIONS, 0), **values})

    assert polarity(row(joy=2)) == "positivo"
    assert polarity(row(joy=1, sadness=3)) == "negativo"
    assert polarity(row(joy=2, anger=2)) == "misto"
    assert polarity(row(surprise=3)) == "neutro"        # a surpresa não conta para a polaridade
    assert magnitude(row(fear=1, surprise=3), EMOTIONS) == 3

    pols = with_polarity(results(), EMOTIONS)["polaridade"]
    assert pols.tolist() == ["negativo", "negativo", "positivo", "neutro"]
    assert net_sentiment_score(pols) == -25.0          # 25% positivos − 50% negativos


def test_app_opens_in_both_modes_without_errors() -> None:
    # Só abre o ecrã (sem carregar modelos nem pedir nada ao LLM)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.session_state["modo"] == "sentimentos"                 # a análise de sentimentos vem primeiro
    assert at.button(key="modo_sentimentos").proto.type == "primary"
    at.button(key="modo_transcricao").click().run()
    assert at.session_state["modo"] == "transcricao"
    assert not at.exception


def fake_llm(monkeypatch, values: dict[str, int]) -> None:
    from app import ui

    monkeypatch.setattr(ui, "analyze", lambda text, *a, **k: ({**dict.fromkeys(EMOTIONS, 0), **values}, ""))


def test_sentiment_mode_one_text_and_many_lines(monkeypatch) -> None:
    fake_llm(monkeypatch, {"anger": 3})
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    at.chat_input(key="entrada_sentimentos").set_value("Que porra de dia, estou farto disto").run()
    assert not at.exception
    assert at.session_state["resultado_sentimentos"]["kind"] == "single"
    shown = " ".join(h.proto.body for h in at.get("html"))
    assert "p••••" in shown and "porra" not in shown          # o palavrão não aparece no ecrã

    at.chat_input(key="entrada_sentimentos").set_value("estou muito feliz\nque raiva disto\ntenho medo do escuro").run()
    assert not at.exception
    result = at.session_state["resultado_sentimentos"]
    assert result["kind"] == "batch" and len(result["df"]) == 3


def test_suggestion_runs_like_typing(monkeypatch) -> None:
    fake_llm(monkeypatch, {"joy": 2})
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    at.button(key="sugestao_sentimentos_0").click().run()

    assert not at.exception
    assert at.session_state["resultado_sentimentos"]["text"] == EXAMPLES[0]
    # Depois do primeiro pedido, os exemplos saem e o resultado fica no lugar deles
    assert not any((b.key or "").startswith("sugestao_") for b in at.button)


def test_diff_marks_only_changed_words_and_escapes_html() -> None:
    from nucleo.analysis import diff_html

    out = diff_html("Você viu <b>o jogo</b>?", "Viste <b>o jogo</b>?")

    assert out == "<mark>Viste</mark> &lt;b&gt;o jogo&lt;/b&gt;?"
    assert diff_html("igual", "igual") == "igual"


def test_present_emotions() -> None:
    from nucleo.analysis import present_emotions

    assert present_emotions({**dict.fromkeys(EMOTIONS, 0), "joy": 2}, EMOTIONS) == {"joy"}
    assert present_emotions(None, EMOTIONS) == set()   # sem resposta válida, nenhuma emoção


def test_live_adaptation_page_end_to_end(monkeypatch) -> None:
    # O modo de tradução com o LLM e o PtVId simulados: adapta, valida e lê as emoções
    import json

    from app import transcricao, ui

    def fake_chat(messages, model, *args, **kwargs):
        return json.dumps({"texto": "Não vais acreditar, passei no exame de condução!! estou muito feliz pá 😭"},
                          ensure_ascii=False)

    class FakeVarietyId:
        def predict(self, texts):
            return pd.DataFrame({"variedade": ["PT-BR"] + ["PT-PT"] * (len(texts) - 1),
                                 "p_pt": [0.1] + [0.9] * (len(texts) - 1)})

    monkeypatch.setattr(transcricao, "chat", fake_chat)
    monkeypatch.setattr(transcricao, "get_variety_id", FakeVarietyId)
    monkeypatch.setattr(ui, "analyze", lambda text, *a, **k: ({**dict.fromkeys(EMOTIONS, 0), "joy": 3}, ""))

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    at.button(key="modo_transcricao").click().run()
    at.chat_input(key="entrada_transcricao").set_value("Você não vai acreditar, tô muito feliz cara").run()

    assert not at.exception, at.exception
    result = at.session_state["resultado_transcricao"]
    assert result["adapted"]["amalia"]["state"] == "alterado"
    assert result["adapted"]["qwen"]["text"].startswith("Não vais acreditar")
    assert [v["label"] for v in result["variety"]] == ["PT-BR", "PT-PT", "PT-PT"]   # o PtVId já foi visto
    # As emoções das três versões só aparecem a pedido
    assert not any("as mesmas emoções do original" in m.value for m in at.markdown)
    at.button(key="tr_analisar").click().run()
    assert not at.exception, at.exception
    assert any("as mesmas emoções do original" in m.value for m in at.markdown)


def test_profanity_is_masked_but_ordinary_words_are_not() -> None:
    from nucleo.analysis import BR_EXAMPLES, mask_profanity

    assert mask_profanity("Que PORRA, foda-se, pqp!") == "Que P••••, f•••-se, p••!"
    assert mask_profanity("cumprimentos ao computador, pica-pau e cuidado") == "cumprimentos ao computador, pica-pau e cuidado"
    assert all(mask_profanity(t) == t for t in EXAMPLES + BR_EXAMPLES)   # os exemplos da app não têm palavrões


def test_meter_and_comparison_table() -> None:
    from app.ui import compare_table, meter

    assert meter(2, "#000").count('class="on"') == 2
    assert meter(7, "#000").count('class="on"') == 3            # fora da escala, fica no máximo
    names = {e: e for e in EMOTIONS}
    zero = dict.fromkeys(EMOTIONS, 0)
    table = compare_table(["a", "b"], {"a": {**zero, "joy": 2}, "b": {**zero, "joy": 3}}, names, EMOTIONS)
    assert "mudou" in table and "Ausentes nas 2 versões" in table
    assert "Polaridade" in table and "Positiva" in table
    assert table.count("<tr>") == 5           # cabeçalho, polaridade, magnitude, alegria e a linha das ausentes


def test_polarity_reason_explains_the_label() -> None:
    from nucleo.analysis import polarity_reason, polarity_score

    names = {"anger": "raiva", "disgust": "nojo", "fear": "medo", "joy": "alegria", "sadness": "tristeza",
             "surprise": "surpresa"}
    row = lambda **v: pd.Series({**dict.fromkeys(EMOTIONS, 0), **v})
    assert polarity_reason(row(anger=3), names) == "Há raiva e não há alegria"
    assert polarity_reason(row(disgust=2, joy=1), names) == "O nojo (moderada) é mais forte do que a alegria (baixa)"
    assert polarity_reason(row(joy=2, fear=2), names) == "A alegria e o medo têm a mesma força (moderada)"
    assert polarity_reason(row(surprise=2), names) == "Não há alegria nem emoções negativas (a surpresa não conta)"
    assert polarity_score(row(joy=3, sadness=1)) == 2


def test_only_portuguese_goes_to_the_models() -> None:
    from nucleo.analysis import BR_EXAMPLES, ONE_WORD, why_not_portuguese

    # Recusa qualquer outra língua, e diz qual quando tem a certeza
    assert why_not_portuguese("I can't believe they cancelled the show") == "Este texto parece estar em inglês"
    assert why_not_portuguese("WOW i love it") == "Este texto parece estar em inglês"   # as maiúsculas não enganam
    assert why_not_portuguese("No puedo creer que cancelaron el concierto") == "Este texto parece estar em espanhol"
    # o português aparece com 10%, mas o espanhol tem 43%: não chega aparecer, tem de estar perto do 1.º lugar
    assert why_not_portuguese("hola amigo, qué tal") == "Este texto parece estar em espanhol"
    assert why_not_portuguese("Привет, как дела") == "Este texto parece estar em russo"
    assert why_not_portuguese("我今天很高兴") == "Este texto parece estar em chinês"      # sem espaços entre palavras
    for text in ["ik hou van jou", "seni seviyorum", "te iubesc mult", "hola amigo", "so sad today"]:
        assert why_not_portuguese(text), text
    # Português de qualquer país passa, mesmo curto e informal
    for text in ["sei nem qual é mais feio ???????", "tô muito bravo kkk", "Estou com saudades tuas, pá", "amo-te",
                 "que raiva", "ai que medo", "meu deus", "bom dia", "morri de rir aqui",
                 "vsf vida de merda só tira n da nada", *EXAMPLES, *BR_EXAMPLES]:
        assert why_not_portuguese(text) is None, text
    # Uma palavra só passa se só existir em português; sem palavras (emojis) não há língua
    for text in ["saudade", "obrigado", "kkkk", "😭😭"]:
        assert why_not_portuguese(text) is None, text
    assert why_not_portuguese("triste") == why_not_portuguese("hello") == ONE_WORD


def test_app_refuses_other_languages_without_calling_the_models(monkeypatch) -> None:
    from app import ui

    asked = []

    def fake_analyze(text, *args, **kwargs):
        asked.append(text)
        return dict.fromkeys(EMOTIONS, 0), ""

    monkeypatch.setattr(ui, "analyze", fake_analyze)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()

    at.chat_input(key="entrada_sentimentos").set_value("My dog died this morning and I am devastated").run()
    assert not at.exception and "resultado_sentimentos" not in at.session_state
    assert at.warning[0].proto.body == "Por favor escreve em português" and asked == []

    # Várias linhas: só as que estão em português vão para o modelo, e diz-se quantas ficaram de fora
    at.chat_input(key="entrada_sentimentos").set_value(
        "que dia tão bonito\nWhat a beautiful day, I love this city\nestou farto disto").run()
    result = at.session_state["resultado_sentimentos"]
    assert asked == ["que dia tão bonito", "estou farto disto"]
    assert len(result["df"]) == 2 and "1 ficou de fora por não estar em português" in result["source"]

    at.button(key="modo_transcricao").click().run()
    at.chat_input(key="entrada_transcricao").set_value("No puedo creer que cancelaron el concierto").run()
    assert not at.exception and "resultado_transcricao" not in at.session_state
    assert at.warning[0].proto.body == "Por favor escreve em português"


def test_translation_takes_only_brazilian_texts() -> None:
    from nucleo.analysis import BR_EXAMPLES, looks_european

    # Só se recusa com três provas: o PtVId tem a certeza, há marca de Portugal e nenhuma do Brasil
    for text in ["Estou a adorar isto, é mesmo fixe", "Tens de ver este filme", "Ganhámos o jogo",
                 "A minha mãe ligou-me a chorar", "Perdi o telemóvel no metro"]:
        assert looks_european(text, 0.95), text
        assert not looks_european(text, 0.5), text          # o PtVId não tem a certeza: passa
    for text in ["Estou adorando isso, é muito legal", "Você tem que ver esse filme", "Tô morrendo de saudade",
                 "começou a colocar música nova", *BR_EXAMPLES]:
        assert not looks_european(text, 0.99), text          # marca do Brasil, ou nenhuma de Portugal
    assert not looks_european("que dia lindo", 0.99)        # neutro: escreve-se igual nos dois países


def test_translation_refuses_a_text_already_in_european_portuguese(monkeypatch) -> None:
    from app import transcricao
    from nucleo.analysis import ALREADY_EUROPEAN

    asked = []

    class FakeVarietyId:
        def predict(self, texts):
            return pd.DataFrame({"variedade": ["PT-PT"] * len(texts), "p_pt": [0.99] * len(texts)})

    monkeypatch.setattr(transcricao, "get_variety_id", FakeVarietyId)
    monkeypatch.setattr(transcricao, "chat", lambda *a, **k: asked.append(a) or "")
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    at.button(key="modo_transcricao").click().run()

    at.chat_input(key="entrada_transcricao").set_value("Estou a adorar isto, é mesmo fixe").run()
    assert not at.exception and "resultado_transcricao" not in at.session_state and asked == []
    assert at.warning[0].proto.body == ALREADY_EUROPEAN
