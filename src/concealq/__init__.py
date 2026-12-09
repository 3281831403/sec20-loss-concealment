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


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    totals = {}
    counts = {}
    for item in samples:
        key = (int(item["c"]), _bucket(item["v"]))
        totals[key] = totals.get(key, 0.0) + float(item["y"])
        counts[key] = counts.get(key, 0) + 1
    classes = sorted({key[0] for key in totals})
    table = []
    for cls in classes:
        row = []
        for bucket in range(_BUCKETS):
            count = counts.get((cls, bucket), 0)
            if count:
                row.append(_byte(totals[(cls, bucket)] / count))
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
