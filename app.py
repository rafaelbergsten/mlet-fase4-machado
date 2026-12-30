"""Streamlit playground for the Tucano-160m model fine-tuned on Machado de Assis."""

import pandas as pd
import streamlit as st

from machado import config, generation, playground
from machado.originality import NgramIndex, OriginalityReport, highlight_copied

CUSTOM_EXAMPLE = "Escrever o meu próprio começo"
FINE_TUNED_LABEL = "Ajustado em Machado de Assis"
BASE_LABEL = "Tucano-160m original"
RESULTS_KEY = "results"

st.set_page_config(
    page_title="Machado de Assis | playground generativo", page_icon="🖋️", layout="wide"
)


@st.cache_data
def metadata() -> dict:
    return playground.load_metadata()


@st.cache_resource(show_spinner="Carregando o modelo ajustado...")
def fine_tuned_model():
    return playground.load_fine_tuned(metadata())


@st.cache_resource(show_spinner="Carregando o Tucano-160m original...")
def base_model():
    return playground.load_base()


@st.cache_resource
def ngram_index() -> NgramIndex:
    return NgramIndex.load()


def decimal(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def originality_caption(report: OriginalityReport) -> str:
    if report.ngrams == 0:
        return "Texto curto demais para medir a originalidade."
    if report.copied_ngrams == 0:
        return (
            f"Original: nenhuma sequência de {config.ORIGINALITY_NGRAM} palavras "
            f"aparece no corpus de treino ({report.words} palavras checadas)."
        )
    return (
        f"{report.copy_rate:.0%} das sequências de {config.ORIGINALITY_NGRAM} palavras "
        f"vêm do corpus de treino; maior trecho copiado: {report.longest_copied_words} palavras."
    )


def show_originality(text: str) -> None:
    report = ngram_index().report(text)
    if report.copied_ngrams:
        st.warning(originality_caption(report))
        with st.expander("Ver trechos copiados"):
            st.markdown(highlight_copied(text, report), unsafe_allow_html=True)
    else:
        st.caption(originality_caption(report))


def sampling_controls(defaults: generation.GenerationSettings) -> generation.GenerationSettings:
    with st.sidebar:
        st.header("Parâmetros de geração")
        st.caption("Os valores iniciais foram escolhidos na avaliação (aba Avaliação).")
        max_new_tokens = st.slider(
            "Tamanho (tokens novos)", 20, 300, defaults.max_new_tokens, 10, key="max_new_tokens"
        )
        temperature = st.slider(
            "Temperatura",
            0.1,
            1.5,
            defaults.temperature,
            0.05,
            key="temperature",
            help="Mais baixa: texto previsível e repetitivo. Mais alta: mais ousado e menos coerente.",
        )
        top_p = st.slider(
            "Top-p",
            0.5,
            1.0,
            defaults.top_p,
            0.01,
            key="top_p",
            help="Sorteia só entre as palavras que somam essa probabilidade.",
        )
        top_k = st.slider(
            "Top-k",
            0,
            200,
            defaults.top_k,
            5,
            key="top_k",
            help="0 desliga o corte por quantidade.",
        )
        repetition_penalty = st.slider(
            "Penalidade de repetição",
            1.0,
            1.6,
            defaults.repetition_penalty,
            0.05,
            key="repetition_penalty",
            help="Acima de 1 desencoraja repetir tokens que já apareceram.",
        )
        seed = st.number_input(
            "Semente",
            0,
            10_000,
            defaults.seed,
            key="seed",
            help="Mesma semente e mesmos parâmetros: mesmo texto.",
        )
    return generation.GenerationSettings(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        seed=int(seed),
    )


def render_output(label: str, prompt: str, text: str) -> None:
    st.subheader(label)
    st.markdown(f"**{prompt}**{text}")
    show_originality(text)


def playground_tab(settings: generation.GenerationSettings) -> None:
    labels = [CUSTOM_EXAMPLE, *(example.label for example in playground.EXAMPLES)]
    choice = st.selectbox("Começo do texto", labels, index=1, key="example")
    example_text = next(
        (example.text for example in playground.EXAMPLES if example.label == choice), ""
    )
    prompt = st.text_area(
        "Escreva as primeiras palavras e o modelo continua",
        value=example_text,
        height=100,
        key=f"prompt::{choice}",
        placeholder="Ex.: Era uma noite de chuva, e o desembargador",
    )
    compare = st.toggle(f"Comparar com o {BASE_LABEL}", value=True, key="compare")
    generate = st.button("Gerar continuação", type="primary", disabled=not prompt.strip())

    if generate:
        prompt_text = prompt.rstrip()
        results = {"prompt": prompt_text, "settings": settings.as_dict(), "outputs": {}}
        columns = st.columns(2) if compare else [st.container()]
        model, tokenizer = fine_tuned_model()
        with columns[0]:
            st.subheader(FINE_TUNED_LABEL)
            text = st.write_stream(generation.stream(model, tokenizer, prompt_text, settings))
            results["outputs"][FINE_TUNED_LABEL] = text
            show_originality(text)
        if compare:
            with columns[1]:
                st.subheader(BASE_LABEL)
                text = st.write_stream(
                    generation.stream(base_model(), tokenizer, prompt_text, settings)
                )
                results["outputs"][BASE_LABEL] = text
                show_originality(text)
        st.session_state[RESULTS_KEY] = results
    else:
        show_last_results()
    originality_checker()


def show_last_results() -> None:
    results = st.session_state.get(RESULTS_KEY)
    if results:
        st.caption("Última geração. Os destaques em negrito são o começo que você escreveu.")
        columns = st.columns(len(results["outputs"]))
        for column, (label, text) in zip(columns, results["outputs"].items(), strict=True):
            with column:
                render_output(label, results["prompt"], text)


def originality_checker() -> None:
    with st.expander(
        "Verificar a originalidade de qualquer texto", key="originality_checker", on_change="rerun"
    ):
        st.caption(
            "Cole um trecho e veja quais sequências de "
            f"{config.ORIGINALITY_NGRAM} palavras existem no corpus de treino."
        )
        text = st.text_area("Texto", key="check_text", height=120)
        if st.button("Verificar", key="check_button", disabled=not text.strip()):
            show_originality(text)


def evaluation_tab(info: dict) -> None:
    heldout = info["heldout_perplexity"]
    test = heldout["test"]
    comparison = info["test_comparison"]
    chosen = info["chosen_settings"]

    st.subheader("1. O modelo aprendeu o estilo?")
    st.markdown(
        "Perplexidade mede quão surpreso o modelo fica com um texto: quanto menor, melhor ele "
        "prevê cada palavra. O cálculo usa só obras que ficaram fora do treino."
    )
    columns = st.columns(3)
    columns[0].metric("Perplexidade no teste, original", decimal(test["base"]))
    columns[1].metric(
        "Perplexidade no teste, ajustado",
        decimal(test["fine_tuned"]),
        delta=f"{test['fine_tuned'] / test['base'] - 1:.0%}",
        delta_color="inverse",
    )
    columns[2].metric("Tokens de teste", f"{test['tokens']:,}".replace(",", "."))
    st.image(str(config.FIGURES_DIR / "heldout_perplexity.png"), width=620)

    st.subheader("2. Treino e overfitting")
    training = info["training"]
    long_run = info["long_run"]
    st.markdown(
        f"Fine-tuning completo com o `Trainer` do Hugging Face, em blocos de {config.BLOCK_SIZE} "
        f"tokens. Três taxas de aprendizado rodaram uma época cada; a melhor foi "
        f"{training['learning_rate']:.0e}. Com a mesma taxa por {long_run['epochs']:g} épocas, o "
        f"modelo começou a decorar o treino: a perda no treino caiu para "
        f"{decimal(long_run['last_train_loss'], 2)}, e a da validação subiu para "
        f"{decimal(long_run['last_validation_loss'], 2)}. Mesmo o melhor checkpoint dessa execução "
        f"({decimal(long_run['best_validation_loss'], 3)}) ficou atrás do treino de uma época "
        f"({decimal(training['final_validation_loss'], 3)}), que é o modelo publicado."
    )
    st.image(str(config.FIGURES_DIR / "training_curves.png"))

    st.subheader("3. Parâmetros de geração")
    st.markdown(
        f"Doze combinações de temperatura e penalidade de repetição geraram continuações para "
        f"{info['prompts']['validation']} começos de textos de validação. Um modelo maior e "
        f"independente ({info['judge_model_id']}) mede a perplexidade de cada continuação. A "
        f"escolhida é a mais próxima da perplexidade do próprio Machado, desde que não repita "
        f"bem mais que ele nem copie o treino: temperatura **{decimal(chosen['temperature'])}** e "
        f"penalidade de repetição **{decimal(chosen['repetition_penalty'], 2)}**."
    )
    st.image(str(config.FIGURES_DIR / "sampling_grid.png"))

    st.subheader("4. Qualidade e originalidade no teste")
    names = {"machado": "Machado (texto real)", "base": BASE_LABEL, "fine_tuned": FINE_TUNED_LABEL}
    table = pd.DataFrame(
        [
            {
                "Texto": names[key],
                "Perplexidade no juiz": values["judge_perplexity"],
                "Diversidade (distinct-2)": values["distinct_2"],
                "Repetição de 4-gramas": values["repetition_rate"],
                "8-gramas copiados do treino": values["copy_rate"],
                "Maior trecho copiado (palavras)": values["longest_copied_words"],
            }
            for key, values in comparison.items()
        ]
    )
    st.dataframe(
        table.style.format(
            {
                "Perplexidade no juiz": "{:.1f}",
                "Diversidade (distinct-2)": "{:.2f}",
                "Repetição de 4-gramas": "{:.2%}",
                "8-gramas copiados do treino": "{:.2%}",
            },
            decimal=",",
        ),
        hide_index=True,
    )
    st.image(str(config.FIGURES_DIR / "test_comparison.png"))

    st.subheader("5. Exemplos do conjunto de teste")
    for example in info["test_examples"]:
        with st.expander(example["title"]):
            st.markdown(f"**Começo:** {example['prompt']}")
            st.markdown(f"**Machado:** …{example['reference']}")
            st.markdown(f"**{FINE_TUNED_LABEL}:** …{example['fine_tuned']}")
            st.markdown(f"**{BASE_LABEL}:** …{example['base']}")


def about_tab(info: dict) -> None:
    corpus_info = info["corpus"]
    splits = corpus_info["splits"]
    documents = f"{corpus_info['documents']:,}".replace(",", ".")
    millions = f"{corpus_info['chars'] / 1e6:.1f}".replace(".", ",")
    st.markdown(
        f"""
**Tema.** Prosa de ficção e crônica no estilo de Machado de Assis (1839-1908). O playground
recebe o começo de um texto e o continua à maneira machadiana: narrador que conversa com o
leitor, ironia, Rio de Janeiro do século XIX.

**Modelo pré-treinado.** [{info["base_model_id"]}](https://huggingface.co/{info["base_model_id"]}),
um Llama de 160 milhões de parâmetros treinado do zero em português. É pequeno o bastante para
ajustar num notebook e para gerar texto na CPU do Streamlit Community Cloud.

**Dados.** [{info["corpus_dataset_id"]}](https://huggingface.co/datasets/{info["corpus_dataset_id"]}),
obra de Machado em domínio público (CC0). Ficaram só as páginas do Wikisource em prosa, sem
repetições: {documents} textos e {millions} milhões de
caracteres. Obras inteiras foram separadas para validação ({splits["validation"]["works"]} obras) e
teste ({splits["test"]["works"]} obras), para que nenhuma página de uma obra de avaliação fosse vista no treino.

**Originalidade.** Cada texto gerado é comparado com todas as sequências de
{config.ORIGINALITY_NGRAM} palavras do corpus de treino. Trechos copiados aparecem destacados.

**Limites.** Com 160 milhões de parâmetros, o modelo imita o estilo mas perde o fio em textos
longos: personagens mudam de nome e as cenas não se fecham. Parte do corpus está em ortografia
antiga ("elle", "cousa"), e o modelo às vezes a reproduz.
"""
    )
    if info.get("fine_tuned_revision"):
        st.caption(
            f"Pesos: [{info['fine_tuned_repo_id']}](https://huggingface.co/{info['fine_tuned_repo_id']}) "
            f"(revisão {info['fine_tuned_revision'][:7]})."
        )


def main() -> None:
    info = metadata()
    st.title("🖋️ Continue um texto à maneira de Machado de Assis")
    st.caption(
        f"{info['base_model_id']} ajustado com Hugging Face Transformers sobre a prosa de Machado. "
        "Escreva um começo, ajuste os parâmetros na barra lateral e compare com o modelo original."
    )
    settings = sampling_controls(playground.default_settings(info))
    playground_tab_, evaluation_tab_, about_tab_ = st.tabs(["Playground", "Avaliação", "Sobre"])
    with playground_tab_:
        playground_tab(settings)
    with evaluation_tab_:
        evaluation_tab(info)
    with about_tab_:
        about_tab(info)


main()
