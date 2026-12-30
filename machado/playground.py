"""Everything the Streamlit app needs apart from widgets: metadata, model loading and examples."""

import json
from dataclasses import dataclass

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from machado import config, modeling
from machado.generation import GenerationSettings


@dataclass(frozen=True)
class Example:
    """A ready-made opening shown in the playground."""

    label: str
    text: str


EXAMPLES = (
    Example(
        "Missa do galo (conto que ficou fora do treino)",
        "Nunca pude entender a conversação que tive com uma senhora, há muitos anos, contava eu dezessete, ela trinta.",
    ),
    Example("Conversa com o leitor", "Leitor, confesso que"),
    Example("Rua do Ouvidor", "Naquela tarde de domingo, na Rua do Ouvidor, o conselheiro"),
    Example("Capitu", "Capitu tinha os olhos"),
    Example("Quincas Borba (frase de abertura, que está no treino)", "Rubião fitava a enseada,"),
)


def load_metadata() -> dict:
    """Training, evaluation and deployment facts written by ``machado.report``."""
    return json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))


def default_settings(metadata: dict) -> GenerationSettings:
    """Sampling settings selected by the evaluation."""
    return GenerationSettings(**metadata["chosen_settings"])


def fine_tuned_source(metadata: dict) -> tuple[str, str | None]:
    """Local weights when they exist (development), the pinned Hub revision otherwise."""
    if (config.FINE_TUNED_DIR / "config.json").exists():
        return str(config.FINE_TUNED_DIR), None
    return metadata["fine_tuned_repo_id"], metadata["fine_tuned_revision"]


def load_fine_tuned(metadata: dict) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The Machado model and its tokenizer, in evaluation mode on CPU."""
    source, revision = fine_tuned_source(metadata)
    model = modeling.load_model(source, revision).eval()
    return model, modeling.load_tokenizer(source, revision)


def load_base() -> PreTrainedModel:
    """The original Tucano-160m, for side-by-side comparison."""
    return modeling.load_model().eval()
