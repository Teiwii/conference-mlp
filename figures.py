import csv
import json
import os
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures"
MODELS = ("mlp", "cnn", "gru", "cfc")
COLORS = {"mlp": "#4C72B0", "cnn": "#DD8452", "gru": "#55A868", "cfc": "#C44E52"}
PARITY_COLORS = {"mlp": "#4C72B0", "mlp_sin": "#55A868", "mlp_sin_scaled": "#C44E52"}


def load(task):
    with open(f"results/grid_{task}.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_extras(task):
    rows = []
    with open(f"results/extras_{task}.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            item = json.loads(row["extras"])
            item["setting"] = row["setting"]
            item["model"] = row["model"]
            item["seed"] = int(row["seed"])
            rows.append(item)
    return rows


def fmt(value, digits=3):
    quantum = Decimal(1).scaleb(-digits)
    return str(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def values(rows, setting, model):
    picked = [
        float(row["test_metric"])
        for row in rows
        if row["setting"] == setting and row["model"] == model
    ]
    return (float(np.mean(picked)), float(np.std(picked))) if picked else (float("nan"), 0.0)


def models_in(rows):
    order = []
    for row in rows:
        if row["model"] not in order:
            order.append(row["model"])
    return order


def bar_panel(axis, rows, setting, title, chance=None):
    models = models_in(rows)
    means = [values(rows, setting, model)[0] for model in models]
    errors = [values(rows, setting, model)[1] for model in models]
    axis.bar(
        models,
        means,
        yerr=errors,
        color=[COLORS.get(model, "#888888") for model in models],
        capsize=4,
    )
    if chance is not None:
        axis.axhline(chance, color="black", linestyle="--", linewidth=1)
    axis.set_title(title)
    axis.set_ylim(0, 1)


def curve_panel(axis, rows, settings, labels, title, chance=None):
    for model in models_in(rows):
        means = [values(rows, setting, model)[0] for setting in settings]
        errors = [values(rows, setting, model)[1] for setting in settings]
        axis.errorbar(
            range(len(settings)),
            means,
            yerr=errors,
            marker="o",
            label=model,
            color=COLORS.get(model, "#888888"),
            capsize=3,
        )
    if chance is not None:
        if np.isscalar(chance):
            axis.axhline(chance, color="black", linestyle="--", linewidth=1, label="chance")
        else:
            axis.plot(
                range(len(settings)),
                chance,
                color="black",
                linestyle="--",
                linewidth=1,
                label="chance",
            )
    axis.set_xticks(range(len(settings)))
    axis.set_xticklabels(labels)
    axis.set_title(title)
    axis.set_ylim(0, 1)
    axis.legend(fontsize=8)


def figure_shape():
    rows = load("shape")
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    curve_panel(
        axes[0],
        rows,
        ["sigma=0.3", "sigma=0.6", "sigma=1.0"],
        ["0.3", "0.6", "1.0"],
        "accuracy against noise",
        0.5,
    )
    curve_panel(
        axes[1],
        rows,
        ["n=100", "n=300", "sigma=0.6", "n=3000"],
        ["100", "300", "1000", "3000"],
        "accuracy against train size",
        0.5,
    )
    axes[1].set_xlabel("train examples")
    bar_panel(axes[2], rows, "transfer_left_to_right", "train left, test right", 0.5)
    figure.tight_layout()
    figure.savefig(f"{OUT}/task1_shape.png", dpi=120)


def figure_brackets():
    rows = load("brackets")
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    curve_panel(
        axes[0],
        rows,
        ["L=8", "L=16", "L=32", "L=64"],
        ["8", "16", "32", "64"],
        "accuracy against length",
        0.5,
    )
    curve_panel(
        axes[1],
        rows,
        ["n=300", "n=1000", "L=16"],
        ["300", "1000", "3000"],
        "accuracy against train size",
        0.5,
    )
    axes[1].set_xlabel("train examples")
    bar_panel(axes[2], rows, "types=3", "three bracket types", 0.5)
    figure.tight_layout()
    figure.savefig(f"{OUT}/task2_brackets.png", dpi=120)


def figure_camera():
    rows = load("camera")
    extras = load_extras("camera")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    sizes = ("n=200", "n=2000", "n=10000")
    for model in MODELS:
        means = [values(rows, setting, model)[0] for setting in sizes]
        axes[0].plot(
            ["200", "2000", "10000"],
            means,
            marker="o",
            label=model,
            color=COLORS[model],
        )
    base = next(item for item in extras if item["setting"] == "n=2000")
    axes[0].axhline(
        base["references_base"]["linear_mean_degrees"],
        color="black",
        linestyle=":",
        label="linear reference",
    )
    axes[0].axhline(
        base["references_base"]["exact_mean_degrees"],
        color="gray",
        linestyle=":",
        label="exact reference",
    )
    axes[0].set_xlabel("train examples")
    axes[0].set_ylabel("mean angular error, degrees")
    axes[0].set_title("camera angle error")
    axes[0].legend(fontsize=8)

    shifted = {
        model: np.mean(
            [
                item["shifted_mean_degrees"]
                for item in extras
                if item["setting"] == "n=2000" and item["model"] == model
            ]
        )
        for model in MODELS
    }
    axes[1].bar(
        MODELS,
        [shifted[model] for model in MODELS],
        color=[COLORS[model] for model in MODELS],
    )
    shifted_reference = base["references_shifted"]
    for label, value in (
        ("linear", shifted_reference["linear_mean_degrees"]),
        ("exact", shifted_reference["exact_mean_degrees"]),
        ("repeat", shifted_reference["repeat_mean_degrees"]),
    ):
        axes[1].axhline(
            value,
            color="black",
            linestyle=":" if label != "exact" else "--",
            linewidth=1,
        )
        axes[1].text(2.6, value, label, va="bottom", fontsize=7)
    axes[1].set_title("shifted test at N=2000, intervals outside training range")
    axes[1].set_ylabel("mean angular error, degrees")
    figure.tight_layout()
    figure.savefig(f"{OUT}/task3_camera.png", dpi=120)


def figure_camera_curves():
    with open("results/curves_camera.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    series = {}
    for row in rows:
        if row["setting"] != "n=2000":
            continue
        key = (row["model"], int(row["seed"]))
        series.setdefault(key, {})[int(row["epoch"])] = (1.0 - float(row["val_score"])) * 180.0
    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    for model in MODELS:
        seeds = [value for (name, _), value in series.items() if name == model]
        longest = max(len(item) for item in seeds)
        means = [
            np.mean([item[epoch] for item in seeds if epoch in item])
            for epoch in range(1, longest + 1)
        ]
        for item in seeds:
            axis.plot(
                sorted(item),
                [item[epoch] for epoch in sorted(item)],
                color=COLORS[model],
                alpha=0.25,
                linewidth=1,
            )
        axis.plot(range(1, longest + 1), means, color=COLORS[model], linewidth=2, label=model)
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation angular error, degrees")
    axis.set_title("camera convergence at N=2000")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(f"{OUT}/task3_camera_curves.png", dpi=120)


def figure_outlier():
    rows = load("outlier")
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    curve_panel(
        axes[0],
        rows,
        ["L=8", "L=16", "L=32"],
        ["8", "16", "32"],
        "accuracy against list length",
        [1 / 8, 1 / 16, 1 / 32],
    )
    curve_panel(
        axes[1],
        rows,
        ["m=0.25", "L=16", "m=1.0"],
        ["0.25", "0.5", "1.0"],
        "accuracy against margin",
        1 / 16,
    )
    curve_panel(
        axes[2],
        rows,
        ["n=300", "n=1000", "L=16"],
        ["300", "1000", "3000"],
        "accuracy against train size",
        1 / 16,
    )
    axes[2].set_xlabel("train examples")
    figure.tight_layout()
    figure.savefig(f"{OUT}/task4_outlier.png", dpi=120)


def figure_parity():
    rows = load("parity")
    models = models_in(rows)
    figure, axis = plt.subplots(figsize=(6.5, 4.4))
    means_a = [values(rows, "split=A", model)[0] for model in models]
    means_b = [values(rows, "split=B", model)[0] for model in models]
    positions = np.arange(len(models))
    axis.bar(positions - 0.2, means_a, width=0.4, label="split A")
    axis.bar(positions + 0.2, means_b, width=0.4, label="split B")
    axis.axhline(0.5, color="black", linestyle="--")
    axis.set_xticks(positions)
    axis.set_xticklabels(models, rotation=15)
    axis.set_ylim(0, 1)
    axis.set_title("parity accuracy")
    axis.legend()
    figure.tight_layout()
    figure.savefig(f"{OUT}/task5_parity.png", dpi=120)


def figure_summary():
    settings = {
        "shape": "sigma=0.6",
        "brackets": "L=64",
        "outlier": "L=16",
        "parity": "split=A",
    }
    tasks = ("shape", "brackets", "outlier", "parity")
    cells = []
    for task in tasks:
        rows = load(task)
        cells.append([values(rows, settings[task], model)[0] for model in MODELS])
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    image = axes[0].imshow(np.array(cells, dtype=float), cmap="viridis", vmin=0, vmax=1)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(MODELS)
    axes[0].set_yticks(range(len(tasks)))
    axes[0].set_yticklabels([f"{task} ({settings[task]})" for task in tasks])
    for row in range(len(tasks)):
        for column in range(4):
            value = cells[row][column]
            if np.isnan(value):
                axes[0].text(
                    column,
                    row,
                    "n/a",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                )
            else:
                axes[0].text(
                    column,
                    row,
                    fmt(value),
                    ha="center",
                    va="center",
                    color="white" if value < 0.5 else "black",
                )
    figure.colorbar(image, ax=axes[0], label="accuracy")
    axes[0].set_title("accuracy by model and task")

    camera = load("camera")
    means = [values(camera, "n=10000", model)[0] for model in MODELS]
    axes[1].bar(MODELS, means, color=[COLORS[model] for model in MODELS])
    reference = next(item for item in load_extras("camera") if item["setting"] == "n=10000")[
        "references_base"
    ]
    for label, value in (
        ("linear", reference["linear_mean_degrees"]),
        ("exact", reference["exact_mean_degrees"]),
    ):
        axes[1].axhline(value, color="black", linestyle=":", linewidth=1.2)
        axes[1].text(3.4, value, label, va="bottom", ha="right", fontsize=8)
    axes[1].set_title("camera error at N=10000, degrees")
    axes[1].set_ylabel("mean angular error, degrees")
    figure.tight_layout()
    figure.savefig(f"{OUT}/summary.png", dpi=120)


def write_summary():
    with open(f"{OUT}/summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "setting", "model", "mean", "std", "epochs_to_90"])
        for task in ("shape", "brackets", "camera", "outlier", "parity"):
            rows = load(task)
            settings = []
            for row in rows:
                if row["setting"] not in settings:
                    settings.append(row["setting"])
            for setting in settings:
                for model in models_in(rows):
                    picked = [
                        row for row in rows if row["setting"] == setting and row["model"] == model
                    ]
                    metrics = [float(row["test_metric"]) for row in picked]
                    epochs = [int(row["epochs_to_90"]) for row in picked]
                    writer.writerow(
                        [
                            task,
                            setting,
                            model,
                            round(float(np.mean(metrics)), 4),
                            round(float(np.std(metrics)), 4),
                            round(float(np.mean(epochs)), 2),
                        ]
                    )


def write_extras():
    metrics = {
        "camera": ("median_degrees", "shifted_mean_degrees"),
        "outlier": ("permutation_consistency",),
        "brackets": ("equal_count_accuracy",),
    }
    with open(f"{OUT}/summary_extras.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "setting", "model", "metric", "mean", "std"])
        for task, names in metrics.items():
            rows = load_extras(task)
            settings = []
            for row in rows:
                if row["setting"] not in settings:
                    settings.append(row["setting"])
            for setting in settings:
                for model in ("mlp", "cnn", "gru", "cfc"):
                    for name in names:
                        picked = [
                            row[name]
                            for row in rows
                            if row["setting"] == setting and row["model"] == model
                        ]
                        if not picked:
                            continue
                        writer.writerow(
                            [
                                task,
                                setting,
                                model,
                                name,
                                round(float(np.mean(picked)), 4),
                                round(float(np.std(picked)), 4),
                            ]
                        )


def main():
    os.makedirs(OUT, exist_ok=True)
    figure_shape()
    figure_brackets()
    figure_camera()
    figure_camera_curves()
    figure_outlier()
    figure_parity()
    figure_summary()
    write_summary()
    write_extras()
    print("figures written")


if __name__ == "__main__":
    main()
