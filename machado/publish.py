"""Upload the fine-tuned weights to the Hugging Face Hub and pin the published revision in metadata."""

import json
import logging

from huggingface_hub import HfApi
from transformers import GenerationConfig

from machado import config

logger = logging.getLogger(__name__)


def _decimal(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def model_card(metadata: dict) -> str:
    """Hub README describing data, training and evaluation."""
    training = metadata["training"]
    test = metadata["heldout_perplexity"]["test"]
    chosen = metadata["chosen_settings"]
    return f"""---
language:
- pt
license: apache-2.0
base_model: {config.BASE_MODEL_ID}
datasets:
- {config.CORPUS_DATASET_ID}
pipeline_tag: text-generation
library_name: transformers
tags:
- machado-de-assis
- literature
- creative-writing
---

# Tucano-160m ajustado em Machado de Assis

Fine-tuning completo de [{config.BASE_MODEL_ID}](https://huggingface.co/{config.BASE_MODEL_ID})
sobre a prosa de Machado de Assis em domínio público
([{config.CORPUS_DATASET_ID}](https://huggingface.co/datasets/{config.CORPUS_DATASET_ID}),
páginas do Wikisource em prosa, sem repetições). Trabalho da prova substitutiva da Fase 4 de
Machine Learning Engineering (FIAP).

- Taxa de aprendizado {training["learning_rate"]:.0e}, blocos de {config.BLOCK_SIZE} tokens,
  checkpoint de menor perda na validação (passo {training["best_step"]} de {training["steps"]}).
- Perplexidade em obras fora do treino: {_decimal(test["base"])} no modelo original,
  {_decimal(test["fine_tuned"])} no ajustado.
- Parâmetros de geração sugeridos: temperature={chosen["temperature"]:g},
  repetition_penalty={chosen["repetition_penalty"]:g}, top_p={chosen["top_p"]:g},
  top_k={chosen["top_k"]}.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{config.FINE_TUNED_REPO_ID}")
model = AutoModelForCausalLM.from_pretrained("{config.FINE_TUNED_REPO_ID}")
inputs = tokenizer("<s>Leitor, confesso que", return_tensors="pt", add_special_tokens=False)
output = model.generate(**inputs, do_sample=True, max_new_tokens=160,
                        temperature={chosen["temperature"]:g}, top_p={chosen["top_p"]:g},
                        repetition_penalty={chosen["repetition_penalty"]:g})
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

Limites: com 160 milhões de parâmetros o modelo imita o estilo, mas perde a coerência em
textos longos. Parte do corpus está em ortografia antiga, que às vezes reaparece no texto gerado.
"""


def write_generation_config(metadata: dict) -> None:
    """Make ``model.generate`` default to the sampling settings chosen in the evaluation."""
    generation_config = GenerationConfig.from_pretrained(config.FINE_TUNED_DIR)
    chosen = metadata["chosen_settings"]
    generation_config.update(
        do_sample=True,
        max_new_tokens=chosen["max_new_tokens"],
        temperature=chosen["temperature"],
        top_p=chosen["top_p"],
        top_k=chosen["top_k"],
        repetition_penalty=chosen["repetition_penalty"],
    )
    generation_config.save_pretrained(config.FINE_TUNED_DIR)


def publish() -> str:
    """Upload the model folder and return the Hub commit the app should load."""
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    (config.FINE_TUNED_DIR / "README.md").write_text(model_card(metadata), encoding="utf-8")
    write_generation_config(metadata)
    api = HfApi()
    api.create_repo(config.FINE_TUNED_REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=config.FINE_TUNED_REPO_ID,
        folder_path=config.FINE_TUNED_DIR,
        commit_message="Upload Tucano-160m fine-tuned on Machado de Assis",
        ignore_patterns=["training_args.bin"],
    )
    revision = api.model_info(config.FINE_TUNED_REPO_ID).sha
    metadata["fine_tuned_revision"] = revision
    config.METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return revision


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("published %s at %s", config.FINE_TUNED_REPO_ID, publish())


if __name__ == "__main__":
    main()
