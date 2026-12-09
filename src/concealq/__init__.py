"""Packet-loss concealment calibration trading concealment accuracy against payload size (initial implementation)."""

from __future__ import annotations

import struct

_MAGIC = b"CCLQ"
_BUCKETS = 8


def _clamp(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _bucket(value):
    index = int(float(value) * _BUCKETS)
    if index < 0:
        return 0
    if index >= _BUCKETS:
        return _BUCKETS - 1
    return index


def _byte(value):
    return int(round(_clamp(value) * 255.0))


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    groups = {}
    for item in samples:
        key = (int(item["c"]), _bucket(item["v"]))
        groups.setdefault(key, []).append(float(item["y"]))
    classes = sorted({key[0] for key in groups})
    table = []
    for cls in classes:
        row = []
        for bucket in range(_BUCKETS):
            values = groups.get((cls, bucket))
            if values:
                row.append(_byte(_median(values)))
            else:
                row.append(128)
        table.append(row)
    return {"classes": classes, "table": table}


def score(model, queries):
    lookup = {cls: model["table"][index] for index, cls in enumerate(model["classes"])}
    out = []
    for query in queries:
        row = lookup.get(int(query["c"]))
        if row is None:
            out.append(0.5)
        else:
            out.append(row[_bucket(query["v"])] / 255.0)
    return out


def serialize(model):
    chunks = [_MAGIC, struct.pack("<BB", len(model["classes"]), _BUCKETS)]
    for row in model["table"]:
        chunks.append(bytes(row))
    return b"".join(chunks)


def deserialize(data):
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    count, buckets = struct.unpack("<BB", data[4:6])
    if buckets != _BUCKETS:
        raise ValueError("bad payload shape")
    if len(data) != 6 + count * _BUCKETS:
        raise ValueError("bad payload length")
    table = []
    offset = 6
    for _ in range(count):
        table.append(list(data[offset:offset + _BUCKETS]))
        offset += _BUCKETS
    return {"classes": list(range(count)), "table": table}
