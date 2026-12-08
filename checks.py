import importlib.metadata
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch

import common as C

RESULTS = {}


def run(name, function):
    started = time.perf_counter()
    try:
        RESULTS[name] = function()
    except AssertionError as error:
        RESULTS[name] = {"failed": str(error)}
    RESULTS[name]["seconds"] = round(time.perf_counter() - started, 2)
    print(f"### {name}: {json.dumps(RESULTS[name])[:900]}", flush=True)


def check_environment():
    import matplotlib

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "ncps": importlib.metadata.version("ncps"),
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }


def check_shape():
    images, labels = C.generate_shape(0, 4000, 0.6)
    left_train, _ = C.generate_shape(1, 2000, 0.6, side="left")
    left_test, _ = C.generate_shape(2, 2000, 0.6, side="right")
    assert abs(labels.mean() - 0.5) < 0.03, "classes unbalanced"
    assert not np.isnan(images).any(), "nan in images"
    assert abs(images.mean() - 13 / 144) < 0.03, "overall mean off"
    assert abs(images.std() - math.sqrt(0.6**2 + 13 / 144)) < 0.15, "noise scale off"
    train_cube = left_train.reshape(len(left_train), 12, 12)
    test_cube = left_test.reshape(len(left_test), 12, 12)
    return {
        "label_mean": float(labels.mean()),
        "offsets_left_train": int(np.abs(train_cube[:, :, 8:]).sum()),
        "offsets_right_test": int(np.abs(test_cube[:, :, :4]).sum()),
    }


def check_brackets():
    features, labels, depths = C.generate_brackets(0, 3000, 16, types=1)
    decoded = features.argmax(axis=2)
    reference = np.array(
        [C._valid([(int(token // 2), bool(token % 2 == 0)) for token in word]) for word in decoded]
    )
    assert np.all(reference == (labels == 1)), "reference checker disagrees with labels"
    valid_depths = depths[labels == 1]
    invalid_depths = depths[labels == 0]
    assert abs(valid_depths.mean() - invalid_depths.mean()) < 0.35, "depth mismatch"
    opens = (decoded[labels == 0] % 2 == 0).sum(axis=1)
    closes = (decoded[labels == 0] % 2 == 1).sum(axis=1)
    three, three_labels, three_depths = C.generate_brackets(0, 3000, 16, types=3)
    three_decoded = three.argmax(axis=2)
    three_reference = np.array(
        [
            C._valid([(int(token // 2), bool(token % 2 == 0)) for token in word])
            for word in three_decoded
        ]
    )
    assert np.all(three_reference == (three_labels == 1)), "three-type reference fails"
    assert abs(three_labels.mean() - 0.5) < 0.03, "three-type classes unbalanced"
    assert (
        abs(three_depths[three_labels == 1].mean() - three_depths[three_labels == 0].mean()) < 0.35
    )
    return {
        "label_mean": float(labels.mean()),
        "valid_depth_mean": float(valid_depths.mean()),
        "invalid_depth_mean": float(invalid_depths.mean()),
        "invalid_equal_count_fraction": float((opens == closes).mean()),
        "three_type_label_mean": float(three_labels.mean()),
        "three_type_valid_rate": float(three_reference[three_labels == 1].mean()),
        "three_type_invalid_rate": float((~three_reference[three_labels == 0]).mean()),
    }


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _camera_references(features, targets):
    angles = np.arctan2(features[:, :5, 1], features[:, :5, 0])
    times = np.cumsum(features[:, :, 2], axis=1)
    truth = np.arctan2(targets[:, 1], targets[:, 0])
    horizon = features[:, 5, 2]
    last, previous = angles[:, 4], angles[:, 3]
    delta = _wrap(last - previous)
    velocity = delta / (times[:, 4] - times[:, 3])
    omega = (
        delta
        / (np.exp(-C.LAMBDA_CAMERA * times[:, 3]) - np.exp(-C.LAMBDA_CAMERA * times[:, 4]))
        * C.LAMBDA_CAMERA
    )
    exact = (
        last
        + omega
        * (
            np.exp(-C.LAMBDA_CAMERA * times[:, 4])
            - np.exp(-C.LAMBDA_CAMERA * (times[:, 4] + horizon))
        )
        / C.LAMBDA_CAMERA
    )
    return {
        "repeat_mean_degrees": float(np.mean(np.abs(_wrap(last - truth))) * 180 / math.pi),
        "linear_mean_degrees": float(
            np.mean(np.abs(_wrap(last + velocity * horizon - truth))) * 180 / math.pi
        ),
        "exact_mean_degrees": float(np.mean(np.abs(_wrap(exact - truth))) * 180 / math.pi),
    }


def check_camera():
    features, targets = C.generate_camera(0, 2000)
    shift_features, shift_targets = C.generate_camera(
        0, 500, interval_range=(0.8, 1.4), horizon_range=(0.8, 1.4)
    )
    norms = np.sqrt(features[:, :5, 0] ** 2 + features[:, :5, 1] ** 2)
    assert np.allclose(features[:, 0, 2], 0.0), "first step must have zero interval"
    assert np.allclose(features[:, 5, :2], 0.0), "query step must be zero"
    assert np.allclose(targets**2 @ np.ones(2), 1.0, atol=1e-5), "target not unit"
    assert np.allclose(norms, 1.0, atol=1e-5), "observation not unit"
    references = _camera_references(features, targets)
    assert references["exact_mean_degrees"] < 5.0, "exact reference far from noise"
    assert references["linear_mean_degrees"] > references["exact_mean_degrees"], (
        "decay reference must beat linear"
    )
    shifted = _camera_references(shift_features, shift_targets)
    references["shifted_exact_mean_degrees"] = shifted["exact_mean_degrees"]
    references["shifted_linear_mean_degrees"] = shifted["linear_mean_degrees"]
    return references


def check_outlier():
    single, single_labels = C.generate_outlier(0, 2000, 16, 0.5)
    double, double_labels = C.generate_outlier(0, 2000, 16, 0.5, clusters=2)
    reference_single = C.generate_outlier_reference(single)
    reference_double = C.generate_outlier_reference(double)
    counts = np.bincount(single_labels, minlength=16)
    expected = counts.mean()
    chi_square = float(((counts - expected) ** 2 / expected).sum())
    assert chi_square < 40.0, "index not uniform"
    assert float((reference_single == single_labels).mean()) > 0.9, "single reference weak"
    norm_rule = np.linalg.norm(single, axis=2).argmax(axis=1)
    box_rule = np.abs(single).max(axis=2).argmax(axis=1)
    rows = np.arange(len(single))
    outlier_points = single[rows, single_labels][:, None, :]
    distances = np.linalg.norm(single - outlier_points, axis=2)
    distances[rows, single_labels] = np.inf
    return {
        "index_chi_square": chi_square,
        "index_chi_square_expected": 15,
        "reference_accuracy_single": float((reference_single == single_labels).mean()),
        "reference_accuracy_double": float((reference_double == double_labels).mean()),
        "norm_rule_accuracy": float((norm_rule == single_labels).mean()),
        "bounding_box_rule_accuracy": float((box_rule == single_labels).mean()),
        "nearest_to_outlier_mean": float(distances.min(axis=1).mean()),
    }


def check_parity():
    train_a, train_a_labels, test_a, test_a_labels = C.generate_parity("A")
    train_b, _, test_b, _ = C.generate_parity("B")
    assert len(train_a) == 800 and len(test_a) == 200, "split A sizes wrong"
    assert train_b.min() == 0.001 and test_b.max() == 1.0, "range split wrong"
    assert abs(train_a_labels.mean() - 0.5) < 0.05, "parity labels unbalanced"
    return {
        "split_a_train_balance": float(train_a_labels.mean()),
        "split_a_test_balance": float(test_a_labels.mean()),
        "split_b_train_range": [float(train_b.min()), float(train_b.max())],
        "split_b_test_range": [float(test_b.min()), float(test_b.max())],
    }


CONFIGS = [
    ("shape", {"n": 1000, "sigma": 0.6}),
    ("brackets", {"n": 3000, "length": 8}),
    ("brackets", {"n": 3000, "length": 16}),
    ("brackets", {"n": 3000, "length": 32}),
    ("brackets", {"n": 3000, "length": 64}),
    ("brackets", {"n": 3000, "length": 16, "types": 3}),
    ("camera", {"n": 2000}),
    ("outlier", {"n": 3000, "points": 8, "margin": 0.5}),
    ("outlier", {"n": 3000, "points": 16, "margin": 0.5}),
    ("outlier", {"n": 3000, "points": 32, "margin": 0.5}),
    ("parity", {"n": 800, "split": "A"}),
]


def check_parameters():
    rows = []
    for task, config in CONFIGS:
        families = C.FAMILIES if task != "parity" else ("mlp",)
        for family in families:
            hidden, count = C.pick_width(family, task, config)
            rows.append(
                {
                    "task": task,
                    "setting": "/".join(f"{key}={value}" for key, value in config.items()),
                    "model": family,
                    "hidden": hidden,
                    "parameters": count,
                    "deviation": round((count - C.TARGET_PARAMS) / C.TARGET_PARAMS, 4),
                }
            )
    worst = max(rows, key=lambda row: abs(row["deviation"]))
    assert abs(worst["deviation"]) <= 0.05, f"budget violated at {worst}"
    return {"rows": rows, "worst": worst, "count": len(rows)}


def check_forward_and_determinism():
    timings = {}
    for task, config in CONFIGS[:9]:
        families = C.FAMILIES
        for family in families:
            model = C.build_model(family, task, config, 32)
            data = C.make_dataset(task, config, test_count=16)
            features, _ = data["train"]
            started = time.perf_counter()
            logits = model(
                C.adapt(family, task, features[:8]),
                timespans=C.timespans(task, features[:8]),
            )
            assert logits.shape == (8, C.output_size(task, config)), (
                f"bad output shape {task} {family}"
            )
            assert torch.isfinite(logits).all(), f"non-finite output {task} {family}"
            timings[f"{task}/{family}"] = round((time.perf_counter() - started) * 1000, 1)
    camera_features = C.generate_camera(0, 1)[0]
    camera_tensor = torch.from_numpy(camera_features)
    model = C.build_model("cfc", "camera", {}, 24)
    prepared = C.adapt("cfc", "camera", camera_tensor)
    library, _ = model.cell(prepared, timespans=C.timespans("camera", camera_tensor))
    local = model(prepared, timespans=C.timespans("camera", camera_tensor))
    assert torch.allclose(local, model.head(library), atol=1e-6), "custom CfC loop differs"
    data = C.make_dataset("brackets", {"n": 600, "length": 12}, test_count=100)
    metrics = []
    for _ in range(2):
        model = C.build_seeded("mlp", "brackets", {"length": 12}, 24, 0)
        C.train(
            model,
            "mlp",
            "brackets",
            data,
            epochs=3,
            learning_rate=1e-3,
            patience=3,
            seed=0,
        )
        metrics.append(
            C.evaluate(model, "mlp", "brackets", data["val"][0], data["val"][1])["accuracy"]
        )
    assert metrics[0] == metrics[1], "two runs with one seed differ"
    return {"forward_milliseconds": timings, "repeated_accuracy": metrics}


def check_test_isolation():
    data = C.make_dataset("brackets", {"n": 600, "length": 12}, test_count=100)

    def train_copy(payload):
        model = C.build_seeded("mlp", "brackets", {"length": 12}, 24, 0)
        result = C.train(
            model,
            "mlp",
            "brackets",
            payload,
            epochs=2,
            learning_rate=1e-3,
            patience=2,
            seed=0,
        )
        weights = [parameter.detach().clone() for parameter in model.parameters()]
        return weights, result["best_val"]

    clean = train_copy(data)
    poisoned = dict(data)
    poisoned["test"] = (torch.full_like(data["test"][0], float("nan")), data["test"][1])
    dirty = train_copy(poisoned)
    same_weights = all(torch.equal(a, b) for a, b in zip(clean[0], dirty[0], strict=True))
    assert same_weights, "test data influences training"
    assert clean[1] == dirty[1], "test data influences validation metric"
    return {"identical_weights": same_weights, "best_val": [clean[1], dirty[1]]}


def check_nan_guard():
    data = C.make_dataset("camera", {"n": 200}, test_count=20)
    data["val"] = (data["val"][0], torch.full_like(data["val"][1], float("nan")))
    model = C.build_seeded("mlp", "camera", {}, 16, 0)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    result = C.train(model, "mlp", "camera", data, epochs=2, learning_rate=1e-3, patience=1, seed=0)
    restored = all(
        torch.equal(a, parameter) for a, parameter in zip(before, model.parameters(), strict=True)
    )
    return {"returned_best_val": result["best_val"], "initial_state_restored": restored}


def check_leak():
    images, labels = C.generate_shape(0, 2000, 0.6)
    flat = images.reshape(len(images), 12, 12)
    profile = np.hstack([flat.sum(axis=2), flat.sum(axis=1)])
    brightness = flat.sum(axis=(1, 2))[:, None]
    brightness_accuracy = C.linear_probe(
        brightness[:1500], labels[:1500], brightness[1500:], labels[1500:]
    )
    profile_accuracy = C.linear_probe(profile[:1500], labels[:1500], profile[1500:], labels[1500:])

    tokens, token_labels, _ = C.generate_brackets(0, 3000, 16, types=1)
    decoded = tokens.argmax(axis=2)
    counts = np.stack([(decoded % 2 == 0).sum(axis=1), (decoded % 2 == 1).sum(axis=1)], axis=1)
    lengths = np.full((len(counts), 1), 16.0)
    full = np.hstack([lengths, counts])
    full_probe = C.linear_probe(full[:2400], token_labels[:2400], full[2400:], token_labels[2400:])
    equal = counts[:, 0] == counts[:, 1]
    equal_features = full[equal]
    equal_labels = token_labels[equal]
    split = len(equal_labels) // 2
    equal_probe = C.linear_probe(
        equal_features[:split],
        equal_labels[:split],
        equal_features[split:],
        equal_labels[split:],
    )
    three_tokens, three_labels, _ = C.generate_brackets(0, 3000, 16, types=3)
    three_decoded = three_tokens.argmax(axis=2)
    three_counts = np.stack(
        [(three_decoded == channel).sum(axis=1) for channel in range(6)], axis=1
    )
    three_lengths = np.full((len(three_counts), 1), 16.0)
    three_design = np.hstack([three_lengths, three_counts])
    three_probe = C.linear_probe(
        three_design[:2400],
        three_labels[:2400],
        three_design[2400:],
        three_labels[2400:],
    )

    points_data = C.make_dataset(
        "outlier", {"n": 2000, "points": 16, "margin": 0.5}, test_count=1000
    )
    train_x, train_y = points_data["train"]
    test_x, test_y = points_data["test"]
    coordinate_probe = C.linear_multiclass(
        train_x.numpy().reshape(len(train_x), -1),
        train_y.numpy(),
        test_x.numpy().reshape(len(test_x), -1),
        test_y.numpy(),
        16,
    )
    return {
        "shape_brightness_probe": brightness_accuracy,
        "shape_row_column_probe": profile_accuracy,
        "bracket_count_probe_full": full_probe,
        "bracket_count_probe_equal_counts": equal_probe,
        "bracket_equal_count_majority": float(max(equal_labels.mean(), 1 - equal_labels.mean())),
        "bracket_three_type_probe": three_probe,
        "outlier_coordinate_probe": coordinate_probe,
        "outlier_constant_index_baseline": 1.0 / 16.0,
    }


def check_permutation():
    features = C.generate_outlier(0, 500, 16, 0.5)[0]
    reference = C.generate_outlier_reference(features)
    rng = np.random.default_rng(0)
    agreements = []
    for _ in range(5):
        orders = np.stack([rng.permutation(16) for _ in range(len(features))])
        shuffled = np.take_along_axis(features, orders[:, :, None], axis=1)
        prediction = C.generate_outlier_reference(shuffled)
        agreements.append(
            float(
                (np.take_along_axis(orders, prediction[:, None], axis=1)[:, 0] == reference).mean()
            )
        )
    model = C.build_model("gru", "outlier", {"points": 16}, 24)
    random_consistency = C.permutation_consistency(
        model, "gru", "outlier", torch.from_numpy(features)
    )
    return {
        "reference_consistency": float(np.mean(agreements)),
        "untrained_gru_consistency": random_consistency,
        "chance_level": 1.0 / 16.0,
    }


def main():
    run("environment", check_environment)
    run("shape", check_shape)
    run("brackets", check_brackets)
    run("camera", check_camera)
    run("outlier", check_outlier)
    run("parity", check_parity)
    run("leak", check_leak)
    run("permutation", check_permutation)
    run("test_isolation", check_test_isolation)
    run("nan_guard", check_nan_guard)
    run("parameters", check_parameters)
    run("forward_and_determinism", check_forward_and_determinism)
    with open("checks.json", "w", encoding="utf-8") as handle:
        json.dump(RESULTS, handle, ensure_ascii=False, indent=2)
    print("### finished")


if __name__ == "__main__":
    main()
