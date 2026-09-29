"""Графики по сохранённым результатам экспериментов на FashionMNIST."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ACTIVATIONS = ("ReLU", "Tanh", "Identity", "LeakyReLU")
LAYERS = ("L1", "A1", "L2", "A2", "L3", "A3", "L4", "A4", "L5")
INITS = {
    "constant": "#B64929",
    "normal": "#8656B2",
    "xavier": "#008463",
    "fan_in": "#1764AC",
}
OPTIMIZERS = {
    "SGD": "#1764AC",
    "Momentum": "#B64929",
    "RMSProp": "#8656B2",
    "Adam": "#008463",
    "AdamW": "#AF2E70",
}


def save(fig, path):
    for ax in fig.axes:
        ax.grid(axis="y", color="#DCE2E9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def compare_inits(data, path, *, layers):
    if layers:
        title = "Выходы и градиенты до обучения   ·   L — линейный слой, A — активация"
        metrics = {"output_rms": "RMS выхода", "grad_rms": "RMS градиента"}
        step, ticks = "layer", LAYERS
    else:
        title = "Обучение с SGD"
        metrics = {
            "train_loss": "Кросс-энтропия на обучении",
            "val_accuracy": "Точность на валидации",
        }
        step, ticks = "epoch", sorted(data.epoch.unique())

    means = data.groupby(["activation", "init", step])[list(metrics)].mean()
    fig, axes = plt.subplots(
        2, 4, figsize=(14, 6), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle(title, fontweight="bold")
    positions = range(len(ticks))
    for col, activation in enumerate(ACTIVATIONS):
        axes[0, col].set_title(activation)
        if not layers:
            axes[1, col].set_xlabel("Эпоха")
        for row, (metric, label) in enumerate(metrics.items()):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(label)
            if layers:
                ax.set_yscale("log")
                ax.margins(y=0.15)
            elif metric == "val_accuracy":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks(positions, ticks)
            for i, (init, color) in enumerate(INITS.items()):
                values = means[metric].loc[activation, init].reindex(ticks)
                if layers:
                    # Логарифм нуля не определён. Показываем нули отдельно от кривой.
                    zeros = [
                        j + (i - 1.5) * 0.13 for j, v in enumerate(values) if v == 0
                    ]
                    ax.scatter(
                        zeros,
                        [0.03] * len(zeros),
                        marker="x",
                        color=color,
                        transform=ax.get_xaxis_transform(),
                    )
                    values = values.where(values > 0)
                ax.plot(positions, values, "o-", color=color, ms=4, label=init)

    handles = axes[0, 0].get_lines()
    if layers and (means == 0).any().any():
        handles.append(
            Line2D([], [], marker="x", ls="none", color="black", label="Ноль")
        )
    fig.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), frameon=False
    )
    save(fig, path)


def compare_optimizers(data, path):
    metrics = {
        "train_loss": "Кросс-энтропия на обучении",
        "val_loss": "Кросс-энтропия на валидации",
        "val_accuracy": "Точность на валидации",
        "grad_norm": "Норма градиента",
    }
    means = data.groupby(["optimizer", "epoch"])[list(metrics)].mean()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, layout="constrained")
    fig.suptitle("Сравнение оптимизаторов при ReLU и fan_in", fontweight="bold")
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
        ax.set_title(label)
        ax.set_xticks(sorted(data.epoch.unique()))
        if metric == "val_accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for name, color in OPTIMIZERS.items():
            ax.plot(means[metric].loc[name], "o-", color=color, ms=4, label=name)
    for ax in axes[1]:
        ax.set_xlabel("Эпоха")
    fig.legend(
        handles=axes[0, 0].get_lines(),
        loc="outside lower center",
        ncols=5,
        frameon=False,
    )
    save(fig, path)


def compare_weights(data, path):
    keys = ["optimizer", "epoch", "left", "right"]
    means = data.groupby(keys, as_index=False)["count"].mean()
    initial = means[means.epoch == 0].groupby(["left", "right"])["count"].mean()
    edges = [*initial.index.get_level_values("left"), initial.index[-1][1]]
    baseline = initial / initial.sum()
    last = means[means.epoch == means.epoch.max()]
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle(
        f"Распределение весов при ReLU и fan_in   ·   Эпоха {data.epoch.max()}",
        fontweight="bold",
    )
    axes[0, 0].set_title("До обучения")
    axes[0, 0].stairs(baseline, edges, color="#546579", fill=True)
    for ax, (name, color) in zip(list(axes.flat)[1:], OPTIMIZERS.items()):
        counts = last.loc[last.optimizer == name, "count"]
        ax.stairs(counts / counts.sum(), edges, color=color, fill=True, alpha=0.8)
        ax.stairs(baseline, edges, color="#26303B", ls="--", lw=1.2)
        ax.set_title(name)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.supylabel("Доля весов", fontsize=11)
    fig.supxlabel(
        "Значение веса   ·   Пунктир показывает распределение до обучения", fontsize=11
    )
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("hw1/results/fashion"))
    out = parser.parse_args().out
    diagnostics = pd.read_csv(out / "diagnostics.csv")
    history = pd.read_csv(out / "history.csv")
    weights = pd.read_csv(out / "weights.csv")
    compare_inits(diagnostics, out / "layers.png", layers=True)
    compare_inits(history[history.optimizer == "SGD"], out / "sgd.png", layers=False)
    relu = history[(history.activation == "ReLU") & (history.init == "fan_in")]
    compare_optimizers(relu, out / "optimizers.png")
    compare_weights(weights, out / "weights.png")


if __name__ == "__main__":
    main()
