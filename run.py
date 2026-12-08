#!/usr/bin/env python3
"""One experiment run. Writes a CSV row to stdout, logs to stderr."""

import argparse
import csv
import json
import sys
import time

import common as C

SETTINGS = {
    "shape": [
        ("sigma=0.3", {"n": 1000, "sigma": 0.3}),
        ("sigma=0.6", {"n": 1000, "sigma": 0.6}),
        ("sigma=1.0", {"n": 1000, "sigma": 1.0}),
        ("n=100", {"n": 100, "sigma": 0.6}),
        ("n=300", {"n": 300, "sigma": 0.6}),
        ("n=3000", {"n": 3000, "sigma": 0.6}),
        ("transfer_left_to_right", {"n": 1000, "sigma": 0.6, "side": "left", "test_side": "right"}),
    ],
    "brackets": [
        ("L=8", {"n": 3000, "length": 8, "types": 1}),
        ("L=16", {"n": 3000, "length": 16, "types": 1}),
        ("L=32", {"n": 3000, "length": 32, "types": 1}),
        ("L=64", {"n": 3000, "length": 64, "types": 1}),
        ("n=300", {"n": 300, "length": 16, "types": 1}),
        ("n=1000", {"n": 1000, "length": 16, "types": 1}),
        ("types=3", {"n": 3000, "length": 16, "types": 3}),
    ],
    "camera": [
        ("n=200", {"n": 200}),
        ("n=2000", {"n": 2000}),
        ("n=10000", {"n": 10000}),
    ],
    "outlier": [
        ("L=8", {"n": 3000, "points": 8, "margin": 0.5}),
        ("L=16", {"n": 3000, "points": 16, "margin": 0.5}),
        ("L=32", {"n": 3000, "points": 32, "margin": 0.5}),
        ("m=1.0", {"n": 3000, "points": 16, "margin": 1.0}),
        ("m=0.25", {"n": 3000, "points": 16, "margin": 0.25}),
        ("n=300", {"n": 300, "points": 16, "margin": 0.5}),
        ("n=1000", {"n": 1000, "points": 16, "margin": 0.5}),
        ("two_clusters", {"n": 3000, "points": 16, "margin": 0.5, "clusters": 2}),
    ],
    "parity": [
        ("split=A", {"n": 800, "split": "A"}),
        ("split=B", {"n": 800, "split": "B"}),
    ],
}

FAMILIES = {
    "shape": C.FAMILIES,
    "brackets": C.FAMILIES,
    "camera": C.FAMILIES,
    "outlier": C.FAMILIES,
    "parity": C.PARITY_FAMILIES,
}

FIELDS = [
    "task",
    "setting",
    "model",
    "seed",
    "parameters",
    "learning_rate",
    "test_metric",
    "epochs_to_90",
    "seconds",
]


def config_for(task, setting):
    for name, config in SETTINGS[task]:
        if name == setting:
            return dict(config)
    raise SystemExit(f"unknown setting {setting!r} for task {task!r}; try --list")


def metric_of(model, family, task, payload):
    if task == "camera":
        return C.evaluate(model, family, task, payload[0], payload[1])["mean_degrees"]
    return C.evaluate(model, family, task, payload[0], payload[1])["accuracy"]


def extras_of(model, family, task, config, data):
    if task == "camera":
        base = C.evaluate(model, family, task, data["test"][0], data["test"][1])
        shifted = C.make_dataset(
            task,
            {"n": 10, "interval_range": (0.8, 1.4), "horizon_range": (0.8, 1.4)},
            test_count=2000,
        )
        shifted_metrics = C.evaluate(model, family, task, shifted["test"][0], shifted["test"][1])
        return {
            "median_degrees": round(base["median_degrees"], 4),
            "shifted_mean_degrees": round(shifted_metrics["mean_degrees"], 4),
            "references_base": C.camera_references(
                data["test"][0].numpy(), data["test"][1].numpy()
            ),
            "references_shifted": C.camera_references(
                shifted["test"][0].numpy(), shifted["test"][1].numpy()
            ),
        }
    if task == "brackets":
        features, labels = data["test"]
        mask = C.equal_count_mask(features.numpy())
        prediction = C.predict(model, family, task, features).argmax(dim=1).numpy()
        truth = labels.numpy()
        transfer = {}
        if family in ("gru", "cfc"):
            for length in (32, 64):
                longer = C.make_dataset(
                    task,
                    {"n": 100, "length": length, "types": config.get("types", 1)},
                    test_count=2000,
                )
                transfer[f"L={length}"] = round(
                    C.evaluate(model, family, task, longer["test"][0], longer["test"][1])[
                        "accuracy"
                    ],
                    4,
                )
        else:
            transfer = {"L=32": "not_applicable", "L=64": "not_applicable"}
        return {
            "equal_count_accuracy": round(float((prediction[mask] == truth[mask]).mean()), 4),
            "equal_count_fraction": round(float(mask.mean()), 4),
            "length_transfer": transfer,
        }
    if task == "outlier":
        features, labels = data["test"]
        reference = C.generate_outlier_reference(features.numpy())
        return {
            "permutation_consistency": round(
                C.permutation_consistency(model, family, task, features, trials=5, seed=0), 4
            ),
            "reference_accuracy": round(float((reference == labels.numpy()).mean()), 4),
        }
    return {}


def main():
    parser = argparse.ArgumentParser(description="Run one experiment from the grid.")
    parser.add_argument("--task", required=False, choices=sorted(SETTINGS))
    parser.add_argument("--setting")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--header", action="store_true", help="print the CSV header too")
    parser.add_argument("--verbose", action="store_true", help="print extras JSON to stderr")
    parser.add_argument("--list", action="store_true", help="list settings per task")
    args = parser.parse_args()

    if args.list:
        for task, items in SETTINGS.items():
            print(task)
            for name, config in items:
                print(f"  {name:22s} {config}")
        return

    if not (args.task and args.setting and args.model):
        raise SystemExit("need --task, --setting and --model; see --list")

    task = args.task
    config = config_for(task, args.setting)
    family = args.model
    if family not in FAMILIES[task]:
        raise SystemExit(f"model {family!r} does not apply to {task!r}")

    default_epochs, default_patience = C.EPOCHS[task]
    epochs = args.epochs or default_epochs
    patience = args.patience or default_patience
    learning_rate = args.lr if args.lr is not None else 1e-3

    data = C.make_dataset(task, config, test_count=2000)
    hidden, parameters = C.pick_width(family, task, config)
    model = C.build_seeded(family, task, config, hidden, args.seed)

    started = time.perf_counter()
    result = C.train(
        model,
        family,
        task,
        data,
        epochs=epochs,
        learning_rate=learning_rate,
        patience=patience,
        seed=args.seed,
    )
    seconds = time.perf_counter() - started

    row = {
        "task": task,
        "setting": args.setting,
        "model": family,
        "seed": args.seed,
        "parameters": parameters,
        "learning_rate": learning_rate,
        "test_metric": round(metric_of(model, family, task, data["test"]), 4),
        "epochs_to_90": result["epochs_to_90"],
        "seconds": round(seconds, 2),
    }
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    if args.header:
        writer.writeheader()
    writer.writerow(row)

    print(
        f"hidden={hidden} epochs_run={result['epochs_run']} best_val={result['best_val']:.4f}",
        file=sys.stderr,
    )
    if args.verbose:
        print(
            json.dumps(extras_of(model, family, task, config, data), ensure_ascii=False),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
