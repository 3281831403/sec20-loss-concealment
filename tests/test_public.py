"""Public acceptance tests for sec20-loss-concealment."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from concealq import deserialize, fit, score, serialize

QUALITY_MIN = 0.88
SIZE_MAX = 170

BASE = (0.5, 0.35, 0.525, 0.375, 0.55, 0.4, 0.575, 0.425, 0.6, 0.45, 0.625, 0.475, 0.65, 0.5, 0.35, 0.525, 0.375, 0.55, 0.4, 0.575)
CURVE = ((0.021, -0.063, -0.133, -0.035, 0.063, 0.119, 0.049, 0.133), (-0.063, -0.133, -0.035, 0.063, 0.119, 0.049, 0.133, 0.021), (-0.133, -0.035, 0.063, 0.119, 0.049, 0.133, 0.021, -0.063), (-0.035, 0.063, 0.119, 0.049, 0.133, 0.021, -0.063, -0.133), (0.063, 0.119, 0.049, 0.133, 0.021, -0.063, -0.133, -0.035), (0.119, 0.049, 0.133, 0.021, -0.063, -0.133, -0.035, 0.063), (0.049, 0.133, 0.021, -0.063, -0.133, -0.035, 0.063, 0.119), (0.133, 0.021, -0.063, -0.133, -0.035, 0.063, 0.119, 0.049), (0.021, -0.063, -0.133, -0.035, 0.063, 0.119, 0.049, 0.133), (-0.063, -0.133, -0.035, 0.063, 0.119, 0.049, 0.133, 0.021), (-0.133, -0.035, 0.063, 0.119, 0.049, 0.133, 0.021, -0.063), (-0.035, 0.063, 0.119, 0.049, 0.133, 0.021, -0.063, -0.133), (0.063, 0.119, 0.049, 0.133, 0.021, -0.063, -0.133, -0.035), (0.119, 0.049, 0.133, 0.021, -0.063, -0.133, -0.035, 0.063), (0.049, 0.133, 0.021, -0.063, -0.133, -0.035, 0.063, 0.119), (0.133, 0.021, -0.063, -0.133, -0.035, 0.063, 0.119, 0.049), (0.021, -0.063, -0.133, -0.035, 0.063, 0.119, 0.049, 0.133), (-0.063, -0.133, -0.035, 0.063, 0.119, 0.049, 0.133, 0.021), (-0.133, -0.035, 0.063, 0.119, 0.049, 0.133, 0.021, -0.063), (-0.035, 0.063, 0.119, 0.049, 0.133, 0.021, -0.063, -0.133))
BUCKETS = 8
SCALE = 0.18


def _clamp(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _bucket(value):
    index = int(float(value) * BUCKETS)
    if index < 0:
        return 0
    if index >= BUCKETS:
        return BUCKETS - 1
    return index


def _curve_of(cls, index):
    return CURVE[cls][index]


def _truth(cls, value, spread, detail):
    base = 0.5 + spread * (BASE[cls] - 0.5)
    return _clamp(base + detail * _curve_of(cls, _bucket(value)))


def _observe(rng, cls, noise, spread, detail, spike):
    value = rng.random()
    target = _truth(cls, value, spread, detail)
    observed = target
    if spike and rng.random() < 0.1:
        observed = _clamp(target + rng.choice((0.45, 0.60, 0.72)))
    observed = _clamp(observed + rng.gauss(0.0, noise))
    return value, target, observed


def make_workload(seed, count=700, probes=200, classes=11,
                  noise=0.02, spread=1.0, detail=1.0, spike=False,
                  grouped=False, shuffle=False):
    rng = random.Random(seed)
    samples = []
    if grouped:
        per = max(1, count // classes)
        for cls in range(classes):
            for _ in range(per):
                value, target, observed = _observe(rng, cls, noise, spread, detail, spike)
                samples.append({"c": cls, "v": value, "y": observed})
    else:
        for _ in range(count):
            cls = rng.randrange(classes)
            value, target, observed = _observe(rng, cls, noise, spread, detail, spike)
            samples.append({"c": cls, "v": value, "y": observed})
    queries = []
    truth = []
    for _ in range(probes):
        cls = rng.randrange(classes)
        value, target, _ = _observe(rng, cls, 0.0, spread, detail, False)
        queries.append({"c": cls, "v": value})
        truth.append(target)
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, actual in zip(preds, truth):
        error = abs(float(pred) - float(actual))
        total += min(1.0, error / SCALE)
    return max(0.0, 1.0 - total / len(truth))


def check_output(preds, queries):
    assert len(preds) == len(queries), "prediction count must match query count"
    for value in preds:
        assert isinstance(value, (int, float)), "prediction must be numeric"
        assert 0.0 <= float(value) <= 1.0, "prediction out of range"


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload)


def assert_balanced(seed, **options):
    quality, size = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)

def test_base_loss_pattern():
    assert_balanced(3601, classes=11, count=1000, probes=200, spike=True)


def test_eight_patterns():
    assert_balanced(3602, classes=8, count=800, probes=180, spike=True)


def test_fourteen_patterns():
    assert_balanced(3603, classes=14, count=1300, probes=210, spike=True)


def test_repeatable_payload():
    first = measure(3604, classes=11, count=1000, probes=200, spike=True)
    second = measure(3604, classes=11, count=1000, probes=200, spike=True)
    assert first[0] == second[0], "quality must be reproducible"
    assert first[1] == second[1], "payload must be reproducible"
    assert_balanced(3604, classes=11, count=1000, probes=200, spike=True)


def test_wide_patterns():
    assert_balanced(3605, classes=15, count=1400, probes=230, spike=True)
