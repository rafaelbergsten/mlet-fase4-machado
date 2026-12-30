"""Fine-tune Tucano-160m on the Machado corpus with the Hugging Face Trainer."""

import argparse
import json
import logging
import math
import shutil
from pathlib import Path

from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

from machado import config, corpus, modeling

logger = logging.getLogger(__name__)

PER_DEVICE_BATCH = 4
GRADIENT_ACCUMULATION = 4
EVAL_STEPS = 50
WEIGHT_DECAY = 0.01
WARMUP = 0.05


def training_arguments(
    output_dir: Path, learning_rate: float, epochs: float, keep_best: bool
) -> TrainingArguments:
    """Arguments shared by the learning-rate sweep and the final run."""
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP,
        weight_decay=WEIGHT_DECAY,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        logging_steps=10,
        save_strategy="steps" if keep_best else "no",
        save_steps=EVAL_STEPS,
        save_total_limit=2,
        load_best_model_at_end=keep_best,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_pin_memory=False,
        report_to="none",
        seed=config.SEED,
        data_seed=config.SEED,
    )


def run(
    run_name: str, learning_rate: float, epochs: float, save_model: bool, keep_best: bool = False
) -> dict:
    """Train one configuration, evaluate before and after, and write its history to reports/runs."""
    set_seed(config.SEED)
    tokenizer = modeling.load_tokenizer()
    model = modeling.load_model()
    train_dataset = modeling.block_dataset(corpus.load_split("train"), tokenizer)
    validation_dataset = modeling.block_dataset(corpus.load_split("validation"), tokenizer)
    output_dir = config.TRAINING_RUNS_DIR / run_name
    trainer = Trainer(
        model=model,
        args=training_arguments(
            output_dir, learning_rate, epochs, keep_best=save_model or keep_best
        ),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )
    initial = trainer.evaluate()
    logger.info("%s: validation loss before training %.4f", run_name, initial["eval_loss"])
    trainer.train()
    final = trainer.evaluate()
    best_step = trainer.state.best_global_step
    summary = {
        "run": run_name,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "effective_batch_tokens": PER_DEVICE_BATCH * GRADIENT_ACCUMULATION * config.BLOCK_SIZE,
        "train_blocks": len(train_dataset),
        "validation_blocks": len(validation_dataset),
        "steps": trainer.state.global_step,
        "best_step": best_step,
        "initial_validation_loss": initial["eval_loss"],
        "final_validation_loss": final["eval_loss"],
        "final_validation_perplexity": math.exp(final["eval_loss"]),
        "history": [{"step": 0, "eval_loss": initial["eval_loss"]}, *trainer.state.log_history],
    }
    runs_report_dir = config.REPORTS_DIR / "runs"
    runs_report_dir.mkdir(parents=True, exist_ok=True)
    (runs_report_dir / f"{run_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if save_model:
        if config.FINE_TUNED_DIR.exists():
            shutil.rmtree(config.FINE_TUNED_DIR)
        trainer.save_model(str(config.FINE_TUNED_DIR))
    shutil.rmtree(output_dir, ignore_errors=True)
    logger.info(
        "%s: validation loss %.4f -> %.4f (best step %s)",
        run_name,
        initial["eval_loss"],
        final["eval_loss"],
        best_step,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--keep-best", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.run_name, args.learning_rate, args.epochs, args.save_model, args.keep_best)


if __name__ == "__main__":
    main()
