from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from machado import config, playground

APP = str(Path(__file__).resolve().parent.parent / "app.py")

pytestmark = pytest.mark.skipif(not config.METADATA_PATH.exists(), reason="run the pipeline first")


@pytest.fixture
def app(monkeypatch, tiny_model, tokenizer) -> AppTest:
    monkeypatch.setattr(playground, "load_fine_tuned", lambda metadata: (tiny_model, tokenizer))
    monkeypatch.setattr(playground, "load_base", lambda: tiny_model)
    return AppTest.from_file(APP, default_timeout=120).run()


def test_app_starts_with_three_tabs(app):
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Playground", "Avaliação", "Sobre"]


def test_sliders_start_at_the_selected_settings(app):
    chosen = playground.load_metadata()["chosen_settings"]

    assert app.slider(key="temperature").value == pytest.approx(chosen["temperature"])
    assert app.slider(key="repetition_penalty").value == pytest.approx(chosen["repetition_penalty"])


def test_generation_shows_both_models_and_an_originality_check(app):
    app.slider(key="max_new_tokens").set_value(20)
    app.button[0].click().run()

    assert not app.exception
    headers = [header.value for header in app.subheader]
    assert "Ajustado em Machado de Assis" in headers
    assert "Tucano-160m original" in headers
    feedback = [caption.value for caption in app.caption] + [
        warning.value for warning in app.warning
    ]
    assert any("corpus de treino" in text for text in feedback)


def test_turning_comparison_off_shows_only_the_fine_tuned_model(app):
    app.toggle(key="compare").set_value(False)
    app.slider(key="max_new_tokens").set_value(20)
    app.button[0].click().run()

    headers = [header.value for header in app.subheader]
    assert "Tucano-160m original" not in headers
    assert "Ajustado em Machado de Assis" in headers


def test_choosing_an_example_fills_the_prompt(app):
    example = playground.EXAMPLES[2]
    app.selectbox(key="example").set_value(example.label).run()

    assert app.text_area(key=f"prompt::{example.label}").value == example.text


def test_empty_prompt_disables_generation(app):
    app.selectbox(key="example").set_value("Escrever o meu próprio começo").run()

    assert app.button[0].disabled


def test_originality_checker_flags_text_from_the_corpus(app, splits):
    passage = " ".join(splits["train"][0].text.split()[:40])
    app.text_area(key="check_text").set_value(passage).run()
    app.button(key="check_button").click().run()

    assert any("vêm do corpus de treino" in warning.value for warning in app.warning)
