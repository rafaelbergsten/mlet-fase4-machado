"""Merge corpus, training and evaluation reports into models/metadata.json and draw the figures."""

import json
import logging

from machado import config, plots

logger = logging.getLogger(__name__)

HISTORY_KEYS = ("step", "epoch", "loss", "eval_loss")


def _read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _compact_history(run: dict) -> list[dict]:
    return [
        {key: entry[key] for key in HISTORY_KEYS if key in entry}
        for entry in run["history"]
        if "loss" in entry or "eval_loss" in entry
    ]


def build_metadata() -> dict:
    """Everything the app and the README quote, from the files the pipeline wrote."""
    runs_dir = config.REPORTS_DIR / "runs"
    sweep = [_read(path) for path in sorted(runs_dir.glob("sweep-lr-*.json"))]
    final = _read(runs_dir / "final.json")
    long_run = _read(runs_dir / "long-3-epochs.json")
    evaluation = _read(config.REPORTS_DIR / "evaluation.json")
    corpus_report = _read(config.CORPUS_REPORT_PATH)
    previous = _read(config.METADATA_PATH) if config.METADATA_PATH.exists() else {}

    plots.training_curves(sweep, long_run, final)
    plots.heldout_perplexity(evaluation["heldout_perplexity"])
    plots.sampling_grid(
        evaluation["grid"], evaluation["validation_reference"], evaluation["chosen_settings"]
    )
    plots.test_comparison(evaluation["test_comparison"])

    return {
        "base_model_id": config.BASE_MODEL_ID,
        "base_model_revision": config.BASE_MODEL_REVISION,
        "judge_model_id": config.JUDGE_MODEL_ID,
        "corpus_dataset_id": config.CORPUS_DATASET_ID,
        "corpus_dataset_revision": config.CORPUS_DATASET_REVISION,
        "fine_tuned_repo_id": config.FINE_TUNED_REPO_ID,
        "fine_tuned_revision": previous.get("fine_tuned_revision"),
        "corpus": {key: value for key, value in corpus_report.items() if key != "holdout_works"},
        "holdout_works": corpus_report["holdout_works"],
        "sweep": [
            {
                "learning_rate": run["learning_rate"],
                "initial_validation_loss": run["initial_validation_loss"],
                "final_validation_loss": run["final_validation_loss"],
            }
            for run in sweep
        ],
        "training": {
            key: final[key]
            for key in (
                "learning_rate",
                "epochs",
                "steps",
                "best_step",
                "effective_batch_tokens",
                "train_blocks",
                "validation_blocks",
                "initial_validation_loss",
                "final_validation_loss",
                "final_validation_perplexity",
            )
        }
        | {"history": _compact_history(final)},
        "long_run": {
            "learning_rate": long_run["learning_rate"],
            "epochs": long_run["epochs"],
            "steps": long_run["steps"],
            "best_step": long_run["best_step"],
            "best_validation_loss": long_run["final_validation_loss"],
            "last_validation_loss": [
                entry["eval_loss"] for entry in long_run["history"] if "eval_loss" in entry
            ][-2],
            "last_train_loss": [entry["loss"] for entry in long_run["history"] if "loss" in entry][
                -1
            ],
            "history": _compact_history(long_run),
        },
        **{
            key: evaluation[key]
            for key in (
                "heldout_perplexity",
                "validation_reference",
                "grid",
                "chosen_settings",
                "test_comparison",
                "prompts",
                "showcase",
                "test_examples",
            )
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    metadata = build_metadata()
    config.METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("wrote %s", config.METADATA_PATH)


if __name__ == "__main__":
    main()
