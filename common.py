import math
import os
import random
import time

import numpy as np
import torch
from torch import nn

TARGET_PARAMS = 5000
IMAGE_SIZE = 12
SHAPE_SIZE = 5
LAMBDA_CAMERA = 0.5
CAMERA_NOISE = math.radians(1.0)
BACKBONE_UNITS = 16

H_PIXELS = [(row, col) for row in range(SHAPE_SIZE) for col in (0, 4)]
H_PIXELS += [(2, 1), (2, 2), (2, 3)]
Z_PIXELS = [(row, col) for row in (0, 4) for col in range(SHAPE_SIZE)]
Z_PIXELS += [(1, 3), (2, 2), (3, 1)]

TASKS = ("shape", "brackets", "camera", "outlier", "parity")
FAMILIES = ("mlp", "cnn", "gru", "cfc")
PARITY_FAMILIES = ("mlp", "mlp_sin", "mlp_sin_scaled")
FIRST_LAYER_SCALE = 30.0
EPOCHS = {
    "shape": (60, 8),
    "brackets": (40, 6),
    "camera": (60, 8),
    "outlier": (60, 8),
    "parity": (300, 30),
}


def generate_shape(seed, count, sigma, side="any"):
    rng = np.random.default_rng(seed)
    images = rng.normal(0.0, sigma, size=(count, 1, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
    labels = rng.integers(0, 2, size=count, dtype=np.int64)
    column_range = {"any": (0, 8), "left": (0, 4), "right": (4, 8)}[side]
    top = rng.integers(0, 8, size=count)
    left = rng.integers(column_range[0], column_range[1], size=count)
    for index, label in enumerate(labels):
        pixels = H_PIXELS if label == 0 else Z_PIXELS
        for row, col in pixels:
            images[index, 0, top[index] + row, left[index] + col] += 1.0
    return images, labels


def _dyck_table(length):
    half = length // 2
    table = [[0] * (half + 2) for _ in range(length + 1)]
    table[length][0] = 1
    for position in range(length - 1, -1, -1):
        for balance in range(half + 1):
            total = table[position + 1][balance + 1]
            if balance > 0:
                total += table[position + 1][balance - 1]
            table[position][balance] = total
    return table


def _sample_dyck(rng, length, table):
    word = []
    balance = 0
    for position in range(length):
        opens = table[position + 1][balance + 1]
        closes = table[position + 1][balance - 1] if balance > 0 else 0
        take_open = closes == 0 or (opens > 0 and rng.random() * (opens + closes) < opens)
        word.append(bool(take_open))
        balance += 1 if take_open else -1
    return word


def _typed(shape, types, rng):
    open_types = [int(rng.integers(types)) for token in shape if token]
    tokens = []
    stack = []
    index = 0
    for token in shape:
        if token:
            stack.append(open_types[index])
            tokens.append((open_types[index], True))
            index += 1
        else:
            tokens.append((stack.pop(), False))
    return tokens


def _valid(tokens):
    stack = []
    for token, is_open in tokens:
        if is_open:
            stack.append(token)
        elif not stack or stack.pop() != token:
            return False
    return not stack


def _depth(tokens):
    stack = []
    deepest = 0
    for token, is_open in tokens:
        if is_open:
            stack.append(token)
            deepest = max(deepest, len(stack))
        elif stack:
            stack.pop()
    return deepest


def _prefix_broken(tokens):
    balance = 0
    for _, is_open in tokens:
        balance += 1 if is_open else -1
        if balance < 0:
            return True
    return False


def _dip_invalid(rng, tokens, wanted_depth, attempts=400):
    opens = [index for index, item in enumerate(tokens) if item[1]]
    closes = [index for index, item in enumerate(tokens) if not item[1]]
    for _ in range(attempts):
        first = opens[int(rng.integers(len(opens)))]
        second = closes[int(rng.integers(len(closes)))]
        if first >= second or tokens[first][0] != tokens[second][0]:
            continue
        candidate = list(tokens)
        candidate[first], candidate[second] = candidate[second], candidate[first]
        if _prefix_broken(candidate) and _depth(candidate) == wanted_depth:
            return candidate
    return None


def _unequal_invalid(rng, tokens, wanted_depth, attempts=400):
    opens = [index for index, item in enumerate(tokens) if item[1]]
    for _ in range(attempts):
        position = opens[int(rng.integers(len(opens)))]
        candidate = list(tokens)
        candidate[position] = (candidate[position][0], False)
        if not _valid(candidate) and _depth(candidate) == wanted_depth:
            return candidate
    return None


def _order_invalid(rng, tokens, wanted_depth, attempts=400):
    closes = [index for index, item in enumerate(tokens) if not item[1]]
    for _ in range(attempts):
        first = closes[int(rng.integers(len(closes)))]
        second = closes[int(rng.integers(len(closes)))]
        if tokens[first][0] == tokens[second][0]:
            continue
        candidate = list(tokens)
        candidate[first], candidate[second] = candidate[second], candidate[first]
        if not _valid(candidate) and _depth(candidate) == wanted_depth:
            return candidate
    return None


def generate_brackets(seed, count, length, types=1, unequal_fraction=0.3):
    rng = np.random.default_rng(seed)
    table = _dyck_table(length)
    words = []
    labels = []
    depths = []
    while len(words) < count:
        shape = _sample_dyck(rng, length, table)
        base = _typed(shape, types, rng)
        wanted_depth = _depth(base)
        make_invalid = len(words) % 2 == 1
        candidate = base
        if make_invalid:
            if types > 1:
                candidate = _order_invalid(rng, base, wanted_depth)
            elif rng.random() < unequal_fraction:
                candidate = _unequal_invalid(rng, base, wanted_depth)
            else:
                candidate = _dip_invalid(rng, base, wanted_depth)
            if candidate is None:
                continue
        words.append(candidate)
        labels.append(0 if make_invalid else 1)
        depths.append(_depth(candidate))
    encoded = np.zeros((count, length, 2 * types), dtype=np.float32)
    for index, word in enumerate(words):
        for position, (token, is_open) in enumerate(word):
            encoded[index, position, 2 * token + (0 if is_open else 1)] = 1.0
    return encoded, np.array(labels, dtype=np.int64), np.array(depths, dtype=np.int64)


def generate_camera(seed, count, interval_range=(0.05, 0.8), horizon_range=(0.05, 0.8)):
    rng = np.random.default_rng(seed)
    start = rng.uniform(-math.pi, math.pi, size=count)
    velocity = rng.uniform(-2.0, 2.0, size=count)
    intervals = np.zeros((count, 5))
    intervals[:, 1:] = np.exp(
        rng.uniform(math.log(interval_range[0]), math.log(interval_range[1]), size=(count, 4))
    )
    horizon = np.exp(
        rng.uniform(math.log(horizon_range[0]), math.log(horizon_range[1]), size=count)
    )
    times = np.cumsum(intervals, axis=1)
    angles = (
        start[:, None] + velocity[:, None] * (1.0 - np.exp(-LAMBDA_CAMERA * times)) / LAMBDA_CAMERA
    )
    observed = angles + rng.normal(0.0, CAMERA_NOISE, size=angles.shape)
    target_time = times[:, -1] + horizon
    target = start + velocity * (1.0 - np.exp(-LAMBDA_CAMERA * target_time)) / LAMBDA_CAMERA
    features = np.zeros((count, 6, 3), dtype=np.float32)
    features[:, :5, 0] = np.cos(observed)
    features[:, :5, 1] = np.sin(observed)
    features[:, 1:5, 2] = intervals[:, 1:]
    features[:, 5, 2] = horizon
    targets = np.stack([np.cos(target), np.sin(target)], axis=1).astype(np.float32)
    return features, targets


def generate_outlier(seed, count, points, margin, clusters=1):
    rng = np.random.default_rng(seed)
    coordinates = np.zeros((count, points, 2), dtype=np.float32)
    labels = rng.integers(0, points, size=count)
    for index in range(count):
        while True:
            centers = rng.uniform(-3.0, 3.0, size=(clusters, 2))
            if clusters == 1 or np.linalg.norm(centers[0] - centers[1]) >= 3.0:
                break
        slot = int(labels[index])
        remaining = [position for position in range(points) if position != slot]
        assignment = np.zeros(points, dtype=np.int64)
        if clusters > 1:
            order = rng.permutation(remaining)
            assignment[order[:3]] = 0
            assignment[order[3:6]] = 1
            assignment[order[6:]] = rng.integers(0, clusters, size=len(order) - 6)
        radius = np.sqrt(rng.random(points))[:, None]
        heading = rng.uniform(0.0, 2.0 * math.pi, size=points)
        unit = np.stack([np.cos(heading), np.sin(heading)], axis=1)
        cloud = centers[assignment] + radius * unit
        anchor = int(rng.integers(clusters))
        while True:
            if clusters == 1:
                direction = rng.uniform(0.0, 2.0 * math.pi)
            else:
                axis = centers[anchor] - centers[1 - anchor]
                axis = axis / np.linalg.norm(axis)
                direction = math.atan2(axis[1], axis[0]) + rng.uniform(-math.pi / 3, math.pi / 3)
            distance = 1.0 + margin + rng.uniform(0.0, 0.5)
            candidate = centers[anchor] + distance * np.array(
                [math.cos(direction), math.sin(direction)]
            )
            if np.all(np.linalg.norm(centers - candidate, axis=1) >= 1.0 + margin):
                break
        cloud[slot] = candidate
        order = rng.permutation(points)
        coordinates[index] = cloud[order]
        labels[index] = int(np.where(order == slot)[0][0])
    return coordinates, labels


def generate_parity(split, seed=0):
    rng = np.random.default_rng(seed)
    numbers = np.arange(1, 1001)
    if split == "A":
        order = rng.permutation(numbers)
        train, test = order[:800], order[800:]
    else:
        train, test = numbers[:800], numbers[800:]
    return (
        _parity_features(train),
        _parity_labels(train),
        _parity_features(test),
        _parity_labels(test),
    )


def _parity_features(values):
    return (values.astype(np.float32) / 1000.0)[:, None]


def _parity_labels(values):
    return (values % 2 == 0).astype(np.int64)


def generate_outlier_reference(features):
    differences = features[:, :, None, :] - features[:, None, :, :]
    distances = np.linalg.norm(differences, axis=-1)
    distances[:, np.arange(features.shape[1]), np.arange(features.shape[1])] = np.inf
    return distances.min(axis=2).argmax(axis=1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _split_train_validation(seed, features, labels, fraction=0.2):
    rng = np.random.default_rng(seed + 5000)
    order = rng.permutation(len(labels))
    cut = int(len(labels) * (1 - fraction))
    train, validation = order[:cut], order[cut:]
    return features[train], labels[train], features[validation], labels[validation]


def _tensor(values):
    return torch.from_numpy(np.ascontiguousarray(values))


def make_dataset(task, config, test_count=2000):
    seed = config.get("data_seed", 0)
    if task == "parity":
        train_x, train_y, test_x, test_y = generate_parity(config.get("split", "A"), seed)
        train_x, train_y, val_x, val_y = _split_train_validation(seed, train_x, train_y)
    elif task == "shape":
        features, labels = generate_shape(
            seed, config["n"], config["sigma"], config.get("side", "any")
        )
        train_x, train_y, val_x, val_y = _split_train_validation(seed, features, labels)
        test_side = config.get("test_side", config.get("side", "any"))
        test_x, test_y = generate_shape(seed + 777, test_count, config["sigma"], test_side)
    elif task == "brackets":
        length, types = config["length"], config.get("types", 1)
        features, labels, _ = generate_brackets(seed, config["n"], length, types)
        train_x, train_y, val_x, val_y = _split_train_validation(seed, features, labels)
        test_x, test_y, _ = generate_brackets(seed + 777, test_count, length, types)
    elif task == "camera":
        interval_range = config.get("interval_range", (0.05, 0.8))
        horizon_range = config.get("horizon_range", (0.05, 0.8))
        features, targets = generate_camera(seed, config["n"], interval_range, horizon_range)
        train_x, train_y, val_x, val_y = _split_train_validation(seed, features, targets)
        test_x, test_y = generate_camera(seed + 777, test_count, interval_range, horizon_range)
    elif task == "outlier":
        points, margin = config["points"], config["margin"]
        features, labels = generate_outlier(
            seed, config["n"], points, margin, config.get("clusters", 1)
        )
        train_x, train_y, val_x, val_y = _split_train_validation(seed, features, labels)
        test_x, test_y = generate_outlier(
            seed + 777, test_count, points, margin, config.get("clusters", 1)
        )
        flat = train_x.reshape(-1, 2)
        mean, deviation = flat.mean(axis=0), flat.std(axis=0)
        train_x = ((train_x - mean) / deviation).astype(np.float32)
        val_x = ((val_x - mean) / deviation).astype(np.float32)
        test_x = ((test_x - mean) / deviation).astype(np.float32)
    else:
        raise ValueError("unknown task " + task)
    return {
        "train": (_tensor(train_x), _tensor(train_y)),
        "val": (_tensor(val_x), _tensor(val_y)),
        "test": (_tensor(test_x), _tensor(test_y)),
    }


def adapt(family, task, features):
    if task == "shape":
        if family == "mlp":
            return features.reshape(features.shape[0], -1)
        if family == "cnn":
            return features
        return features.reshape(features.shape[0], IMAGE_SIZE, IMAGE_SIZE)
    if family == "mlp":
        return features.reshape(features.shape[0], -1)
    if family == "cnn":
        return features.transpose(1, 2)
    return features


def output_size(task, config):
    return config["points"] if task == "outlier" else 2


def timespans(task, features):
    return features[:, :, 2] if task == "camera" else None


def input_shape(task, config):
    if task == "shape":
        return 144, IMAGE_SIZE, IMAGE_SIZE
    if task == "parity":
        return 1, 1, 1
    if task == "brackets":
        return (
            2 * config.get("types", 1) * config["length"],
            2 * config.get("types", 1),
            config["length"],
        )
    if task == "camera":
        return 18, 3, 6
    if task == "outlier":
        return 2 * config["points"], 2, config["points"]
    raise ValueError(task)


class Sin(nn.Module):
    def forward(self, features):
        return torch.sin(features)


class MlpNet(nn.Module):
    def __init__(self, input_dim, hidden, outputs, activation="relu"):
        super().__init__()
        first = nn.ReLU() if activation == "relu" else Sin()
        second = nn.ReLU() if activation == "relu" else Sin()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden),
            first,
            nn.Linear(hidden, hidden),
            second,
            nn.Linear(hidden, outputs),
        )

    def forward(self, features):
        return self.body(features)


class Conv1dNet(nn.Module):
    def __init__(self, channels, length, hidden, outputs):
        super().__init__()
        flattened = 8 * math.ceil(math.ceil(length / 2) / 2)
        self.body = nn.Sequential(
            nn.Conv1d(channels, 8, 3, 2, 1),
            nn.ReLU(),
            nn.Conv1d(8, 8, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(flattened, hidden),
            nn.ReLU(),
            nn.Linear(hidden, outputs),
        )

    def forward(self, features):
        return self.body(features)


class Conv2dNet(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 8, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, hidden),
            nn.ReLU(),
            nn.Linear(hidden, outputs),
        )

    def forward(self, features):
        return self.body(features)


class GruNet(nn.Module):
    def __init__(self, channels, hidden, outputs):
        super().__init__()
        self.rnn = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, outputs)

    def forward(self, features):
        output, _ = self.rnn(features)
        return self.head(output[:, -1])


class CfcNet(nn.Module):
    def __init__(self, channels, hidden, outputs):
        super().__init__()
        from ncps.torch import CfC

        self.cell = CfC(
            channels,
            hidden,
            batch_first=True,
            mixed_memory=False,
            return_sequences=False,
            backbone_units=BACKBONE_UNITS,
        )
        self.head = nn.Linear(hidden, outputs)

    def forward(self, features, timespans=None):
        state = features.new_zeros((features.shape[0], self.cell.state_size))
        for step in range(features.shape[1]):
            span = 1.0 if timespans is None else timespans[:, step].unsqueeze(1)
            state = self.cell.rnn_cell(features[:, step], state, span)[0]
        return self.head(state)


def build_model(family, task, config, hidden):
    outputs = output_size(task, config)
    flat, channels, length = input_shape(task, config)
    if task == "parity":
        if family == "mlp":
            return MlpNet(flat, hidden, outputs, "relu")
        model = MlpNet(flat, hidden, outputs, "sin")
        if family == "mlp_sin_scaled":
            with torch.no_grad():
                model.body[0].weight.mul_(FIRST_LAYER_SCALE)
        return model
    if family == "mlp":
        return MlpNet(flat, hidden, outputs)
    if family == "cnn":
        if task == "shape":
            return Conv2dNet(hidden, outputs)
        return Conv1dNet(channels, length, hidden, outputs)
    if family == "gru":
        return GruNet(channels, hidden, outputs)
    if family == "cfc":
        return CfcNet(channels, hidden, outputs)
    raise ValueError(family)


def build_seeded(family, task, config, hidden, seed):
    set_seed(seed)
    return build_model(family, task, config, hidden)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def pick_width(family, task, config, low=4, high=600):
    best = None
    for hidden in range(low, high + 1):
        count = count_parameters(build_model(family, task, config, hidden))
        distance = abs(count - TARGET_PARAMS)
        if best is None or distance < best[0]:
            best = (distance, hidden, count)
    return best[1], best[2]


# --------------------------------------------------------------------- train


def predict(model, family, task, features, batch=512):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(features), batch):
            chunk = features[start : start + batch]
            prepared = adapt(family, task, chunk)
            if family == "cfc":
                outputs.append(model(prepared, timespans=timespans(task, chunk)))
            else:
                outputs.append(model(prepared))
    return torch.cat(outputs)


def angle_degrees(prediction, target):
    prediction = prediction / prediction.norm(dim=1, keepdim=True).clamp_min(1e-8)
    angles = torch.atan2(prediction[:, 1], prediction[:, 0]) - torch.atan2(
        target[:, 1], target[:, 0]
    )
    wrapped = (angles + math.pi) % (2 * math.pi) - math.pi
    return wrapped.abs() * 180.0 / math.pi


def evaluate(model, family, task, features, labels):
    outputs = predict(model, family, task, features)
    if task == "camera":
        errors = angle_degrees(outputs, labels)
        return {
            "mean_degrees": float(errors.mean()),
            "median_degrees": float(errors.median()),
            "score": float(1.0 - errors.mean() / 180.0),
        }
    return {
        "accuracy": float((outputs.argmax(dim=1) == labels).float().mean()),
        "score": None,
    }


def _loss(outputs, labels, task):
    if task == "camera":
        return nn.functional.mse_loss(outputs, labels)
    return nn.functional.cross_entropy(outputs, labels)


def train(model, family, task, data, epochs, learning_rate, batch_size=64, patience=5, seed=0):
    set_seed(seed)
    torch.set_num_threads(os.cpu_count() or 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_x, train_y = data["train"]
    val_x, val_y = data["val"]
    best_score = float("-inf")
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_epoch = 0
    curves = []
    started = time.perf_counter()
    stalled = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x))
        for start in range(0, len(train_x), batch_size):
            indices = order[start : start + batch_size]
            chunk = train_x[indices]
            prepared = adapt(family, task, chunk)
            if family == "cfc":
                outputs = model(prepared, timespans=timespans(task, chunk))
            else:
                outputs = model(prepared)
            loss = _loss(outputs, train_y[indices], task)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        metrics = evaluate(model, family, task, val_x, val_y)
        score = metrics["score"] if task == "camera" else metrics["accuracy"]
        curves.append(score)
        if math.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                break
    seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    reached = next(
        (index for index, value in enumerate(curves, start=1) if value >= 0.9 * best_score),
        len(curves),
    )
    return {
        "best_val": best_score,
        "best_epoch": best_epoch,
        "epochs_to_90": reached,
        "epochs_run": len(curves),
        "seconds": seconds,
        "curves": curves,
    }


def parity_regression(periods, hidden=64, epochs=300, learning_rate=3e-3, seed=0):
    set_seed(seed)
    numbers = np.arange(1, 801, dtype=np.float32)
    targets = np.sin(2 * math.pi * periods * numbers / 1000.0)[:, None]
    features = torch.from_numpy(numbers[:, None] / 1000.0)
    labels = torch.from_numpy(targets.astype(np.float32))
    test_numbers = np.arange(801, 1001, dtype=np.float32)
    test_features = torch.from_numpy(test_numbers[:, None] / 1000.0)
    test_labels = np.sin(2 * math.pi * periods * test_numbers / 1000.0)[:, None]
    model = nn.Sequential(
        nn.Linear(1, hidden),
        Sin(),
        nn.Linear(hidden, hidden),
        Sin(),
        nn.Linear(hidden, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        loss = nn.functional.mse_loss(model(features), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        train_error = float(nn.functional.mse_loss(model(features), labels))
        test_error = float(
            nn.functional.mse_loss(
                model(test_features), torch.from_numpy(test_labels.astype(np.float32))
            )
        )
    return {"periods": periods, "train_mse": train_error, "test_mse": test_error}


def camera_references(features, targets):
    angles = np.arctan2(features[:, :5, 1], features[:, :5, 0])
    times = np.cumsum(features[:, :, 2], axis=1)
    truth = np.arctan2(targets[:, 1], targets[:, 0])
    horizon = features[:, 5, 2]
    last, previous = angles[:, 4], angles[:, 3]
    delta = (last - previous + math.pi) % (2 * math.pi) - math.pi
    velocity = delta / (times[:, 4] - times[:, 3])
    omega = (
        delta
        / (np.exp(-LAMBDA_CAMERA * times[:, 3]) - np.exp(-LAMBDA_CAMERA * times[:, 4]))
        * LAMBDA_CAMERA
    )
    exact = (
        last
        + omega
        * (np.exp(-LAMBDA_CAMERA * times[:, 4]) - np.exp(-LAMBDA_CAMERA * (times[:, 4] + horizon)))
        / LAMBDA_CAMERA
    )
    wrap = lambda values: (
        np.abs((values - truth + math.pi) % (2 * math.pi) - math.pi) * 180 / math.pi
    )
    return {
        "repeat_mean_degrees": float(wrap(last).mean()),
        "linear_mean_degrees": float(wrap(last + velocity * horizon).mean()),
        "exact_mean_degrees": float(wrap(exact).mean()),
    }


def equal_count_mask(features):
    decoded = features.argmax(axis=2)
    return (decoded % 2 == 0).sum(axis=1) == (decoded % 2 == 1).sum(axis=1)


def nesting_depth(features):
    decoded = features.argmax(axis=2)
    balance = np.cumsum(np.where(decoded % 2 == 0, 1, -1), axis=1)
    floor = np.minimum.accumulate(np.minimum(balance, 0), axis=1)
    return (balance - floor).max(axis=1)


def accuracy_by_depth(model, family, features, labels, depths):
    prediction = predict(model, family, "brackets", features).argmax(dim=1).numpy()
    truth = labels.numpy()
    result = {}
    for depth in np.unique(depths):
        selected = depths == depth
        result[int(depth)] = round(float((prediction[selected] == truth[selected]).mean()), 4)
    return result


def permutation_consistency(model, family, task, features, trials=5, seed=0):
    rng = np.random.default_rng(seed)
    base = predict(model, family, task, features).argmax(dim=1).numpy()
    points = features.shape[1]
    agreements = []
    for _ in range(trials):
        orders = np.stack([rng.permutation(points) for _ in range(len(features))])
        shuffled = np.take_along_axis(features.numpy(), orders[:, :, None], axis=1)
        prediction = predict(model, family, task, torch.from_numpy(shuffled)).argmax(dim=1).numpy()
        agreements.append(
            float((np.take_along_axis(orders, prediction[:, None], axis=1)[:, 0] == base).mean())
        )
    return float(np.mean(agreements))


def linear_multiclass(train_x, train_y, test_x, test_y, classes):
    design_train = np.hstack([train_x, np.ones((len(train_x), 1))])
    design_test = np.hstack([test_x, np.ones((len(test_x), 1))])
    weights, *_ = np.linalg.lstsq(design_train, np.eye(classes)[train_y], rcond=None)
    prediction = (design_test @ weights).argmax(axis=1)
    return float((prediction == test_y).mean())


def linear_probe(train_x, train_y, test_x, test_y):
    design_train = np.hstack([train_x, np.ones((len(train_x), 1))])
    design_test = np.hstack([test_x, np.ones((len(test_x), 1))])
    weights, *_ = np.linalg.lstsq(design_train, 2.0 * train_y - 1.0, rcond=None)
    prediction = (design_test @ weights) > 0
    return float((prediction == (test_y == 1)).mean())
