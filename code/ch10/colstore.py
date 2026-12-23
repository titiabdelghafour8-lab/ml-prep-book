"""A tiny column store: replace the values of a column by small integers, then store runs or packed bits."""
from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import groupby

import numpy as np


# [snip:encode]
def dictionary(values: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The distinct values, sorted, and for each row the position of its value in that list."""
    words, codes = np.unique(np.asarray(values), return_inverse=True)
    return [str(w) for w in words], codes


def pack(codes: np.ndarray, bits: int) -> bytes:
    """Store each code in exactly `bits` bits, one after the other."""
    table = (codes[:, None] >> np.arange(bits)) & 1  # one row of bits per code
    return np.packbits(table.astype(np.uint8)).tobytes()


def unpack(data: bytes, bits: int, count: int) -> np.ndarray:
    table = np.unpackbits(np.frombuffer(data, np.uint8), count=count * bits).reshape(count, bits)
    return table @ (1 << np.arange(bits))


def runs(codes: np.ndarray) -> list[tuple[int, int]]:
    """(code, how many times in a row)"""
    return [(int(code), len(list(group))) for code, group in groupby(codes)]
# [/snip]


def bits_for(distinct: int) -> int:
    """The bits that tell `distinct` codes apart."""
    return max(1, math.ceil(math.log2(distinct)))


def column_bytes(values: Sequence[str]) -> dict[str, int]:
    """Size of a column of texts under three encodings. A run takes 4 bytes for its code and 4 for its length."""
    words, codes = dictionary(values)
    book = sum(len(w.encode()) + 1 for w in words)
    return {"plain": sum(len(v.encode()) + 1 for v in values),
            "dictionary": book + len(pack(codes, bits_for(len(words)))),
            "runs": book + 8 * len(runs(codes))}
