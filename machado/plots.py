"""Static figures for the README and the app's evaluation tab."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from machado import config

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
FINE_TUNED = "#257de0"
BASE = "#f47230"
MACHADO = "#00b894"
SWEEP_COLORS = ("#257de0", "#f47230", "#00b894")
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"]
)

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def pt(value: float, fmt: str) -> str:
    """Format a number with a Portuguese decimal comma."""
    return fmt.format(value).replace(".", ",")


DECIMAL_COMMA = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
PERCENT_COMMA = FuncFormatter(lambda value, _: pt(value, "{:.2%}"))


def _comma_axes(*axes: plt.Axes) -> None:
    for axis in axes:
        axis.yaxis.set_major_formatter(DECIMAL_COMMA)
        axis.xaxis.set_major_formatter(DECIMAL_COMMA)


def _save(figure: plt.Figure, name: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    figure.savefig(path, facecolor="white")
    plt.close(figure)
    return path


def _evaluations(run: dict) -> tuple[list[int], list[float]]:
    points = sorted(_first_by_step(run).items())
    return [step for step, _ in points], [loss for _, loss in points]


def _first_by_step(run: dict) -> dict[int, float]:
    losses: dict[int, float] = {}
    for entry in run["history"]:
        if "eval_loss" in entry:
            losses.setdefault(entry["step"], entry["eval_loss"])
    return losses


def _training_losses(run: dict) -> tuple[list[int], list[float]]:
    points = [(entry["step"], entry["loss"]) for entry in run["history"] if "loss" in entry]
    return [step for step, _ in points], [loss for _, loss in points]


def training_curves(sweep: list[dict], long_run: dict, final: dict) -> Path:
    """Learning-rate sweep, then the 3-epoch run that overfits next to the 1-epoch final model."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    ordered = sorted(sweep, key=lambda item: item["learning_rate"])
    label_offsets = _spread([run["final_validation_loss"] for run in ordered])
    for color, run, offset in zip(SWEEP_COLORS, ordered, label_offsets, strict=False):
        steps, losses = _evaluations(run)
        left.plot(steps, losses, color=color, linewidth=2, marker="o", markersize=4)
        left.annotate(
            f"lr {run['learning_rate']:.0e}  ({pt(losses[-1], '{:.3f}')})",
            (steps[-1], losses[-1]),
            xytext=(6, offset),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )
    left.set_title("Busca da taxa de aprendizado (1 época)")
    left.set_xlabel("passo de otimização")
    left.set_ylabel("perda na validação")
    left.set_xlim(-10, 330)

    steps_per_epoch = long_run["steps"] / long_run["epochs"]
    train_steps, train_losses = _training_losses(long_run)
    eval_steps, eval_losses = _evaluations(long_run)
    right.plot(
        np.array(train_steps) / steps_per_epoch,
        train_losses,
        color=BASE,
        linewidth=2,
        label="treino",
    )
    right.plot(
        np.array(eval_steps) / steps_per_epoch,
        eval_losses,
        color=FINE_TUNED,
        linewidth=2,
        marker="o",
        markersize=4,
        label="validação (obras fora do treino)",
    )
    final_loss = final["final_validation_loss"]
    right.axhline(final_loss, color=MACHADO, linewidth=2, linestyle="--")
    right.annotate(
        f"modelo final, 1 época: {pt(final_loss, '{:.3f}')}",
        (long_run["epochs"], final_loss),
        xytext=(0, -14),
        textcoords="offset points",
        ha="right",
        color=TEXT,
    )
    right.set_title(f"3 épocas com lr {long_run['learning_rate']:.0e}: overfitting")
    right.set_xlabel("época")
    right.set_ylabel("perda")
    right.legend(loc="lower left")
    _comma_axes(left, right)
    return _save(figure, "training_curves.png")


def _spread(values: list[float], gap_points: float = 11.0) -> list[float]:
    """Vertical label offsets, in points, that keep labels of close values apart."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    offsets = [0.0] * len(values)
    for rank, index in enumerate(order):
        offsets[index] = gap_points * (rank - (len(values) - 1) / 2) if len(values) > 1 else 0.0
    return offsets


def heldout_perplexity(heldout: dict) -> Path:
    """Perplexity of the base and fine-tuned models on works never seen in training."""
    splits = [("validation", "Validação"), ("test", "Teste")]
    figure, axis = plt.subplots(figsize=(6, 3.6))
    positions = np.arange(len(splits))
    width = 0.36
    for offset, key, label, color in (
        (-width / 2 - 0.01, "base", "Tucano-160m original", BASE),
        (width / 2 + 0.01, "fine_tuned", "Ajustado em Machado", FINE_TUNED),
    ):
        values = [heldout[split][key] for split, _ in splits]
        bars = axis.bar(positions + offset, values, width, color=color, label=label)
        axis.bar_label(
            bars, labels=[pt(value, "{:.1f}") for value in values], padding=3, color=TEXT
        )
    axis.set_xticks(positions, [label for _, label in splits])
    axis.set_ylabel("perplexidade (menor é melhor)")
    axis.margins(y=0.15)
    axis.yaxis.set_major_formatter(DECIMAL_COMMA)
    axis.set_title("Perplexidade em obras fora do treino")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    return _save(figure, "heldout_perplexity.png")


def sampling_grid(grid: list[dict], reference: dict, chosen: dict) -> Path:
    """Judge perplexity and repetition for every temperature and repetition-penalty pair."""
    temperatures = sorted({row["temperature"] for row in grid})
    penalties = sorted({row["repetition_penalty"] for row in grid})
    lookup = {(row["temperature"], row["repetition_penalty"]): row for row in grid}
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = (
        (
            "judge_perplexity",
            f"Perplexidade no juiz (Machado real: {pt(reference['judge_perplexity'], '{:.1f}')})",
            "{:.1f}",
        ),
        (
            "repetition_rate",
            f"Repetição de 4-gramas (Machado real: {pt(reference['repetition_rate'], '{:.1%}')})",
            "{:.1%}",
        ),
    )
    for axis, (metric, title, fmt) in zip(axes, panels, strict=True):
        values = np.array([[lookup[(t, p)][metric] for p in penalties] for t in temperatures])
        axis.imshow(values, cmap=SEQUENTIAL, aspect="auto")
        threshold = values.min() + 0.6 * (values.max() - values.min())
        for row, temperature in enumerate(temperatures):
            for column, penalty in enumerate(penalties):
                value = values[row, column]
                axis.text(
                    column,
                    row,
                    pt(value, fmt),
                    ha="center",
                    va="center",
                    color="white" if value > threshold else TEXT,
                )
                if (temperature, penalty) == (chosen["temperature"], chosen["repetition_penalty"]):
                    axis.add_patch(
                        plt.Rectangle(
                            (column - 0.5, row - 0.5),
                            1,
                            1,
                            fill=False,
                            edgecolor=TEXT,
                            linewidth=2.5,
                        )
                    )
        axis.set_xticks(range(len(penalties)), [pt(penalty, "{:.2f}") for penalty in penalties])
        axis.set_yticks(
            range(len(temperatures)), [pt(temperature, "{:.1f}") for temperature in temperatures]
        )
        axis.set_xlabel("penalidade de repetição")
        axis.set_ylabel("temperatura")
        axis.set_title(title)
        axis.grid(False)
    figure.suptitle(
        "Busca de parâmetros de geração (contorno = configuração escolhida)", y=1.02, color=TEXT
    )
    return _save(figure, "sampling_grid.png")


def test_comparison(comparison: dict) -> Path:
    """Machado's own continuations against both models, on the test prompts."""
    series = (
        ("machado", "Machado (texto real)", MACHADO),
        ("base", "Tucano-160m original", BASE),
        ("fine_tuned", "Ajustado em Machado", FINE_TUNED),
    )
    panels = (
        ("judge_perplexity", "Perplexidade no juiz", "{:.1f}"),
        ("distinct_2", "Diversidade (distinct-2)", "{:.2f}"),
        ("repetition_rate", "Repetição de 4-gramas", "{:.2%}"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for axis, (metric, title, fmt) in zip(axes, panels, strict=True):
        values = [comparison[key][metric] for key, _, _ in series]
        bars = axis.bar(
            range(len(series)), values, color=[color for _, _, color in series], width=0.62
        )
        axis.bar_label(bars, labels=[pt(value, fmt) for value in values], padding=3, color=TEXT)
        axis.yaxis.set_major_formatter(PERCENT_COMMA if "%" in fmt else DECIMAL_COMMA)
        axis.set_xticks(range(len(series)), ["Machado", "Original", "Ajustado"])
        axis.set_title(title)
        axis.grid(axis="x", visible=False)
        axis.margins(y=0.15)
    figure.suptitle("Continuações dos prompts de teste (100 palavras cada)", y=1.03, color=TEXT)
    return _save(figure, "test_comparison.png")
