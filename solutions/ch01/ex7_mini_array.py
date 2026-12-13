"""Every view is the same buffer with another (shape, strides, offset)."""
from __future__ import annotations

import math
from collections.abc import Sequence


def row_major(shape: Sequence[int]) -> tuple[int, ...]:
    strides, step = [], 1
    for n in reversed(shape):
        strides.append(step)
        step *= n
    return tuple(reversed(strides))


class MiniArray:
    def __init__(self, buffer: list, shape: Sequence[int],
                 strides: Sequence[int] | None = None, offset: int = 0) -> None:
        self.buffer, self.shape, self.offset = buffer, tuple(shape), offset
        self.strides = row_major(self.shape) if strides is None else tuple(strides)

    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> MiniArray | float:
        key = key if isinstance(key, tuple) else (key,)
        if len(key) > len(self.shape):
            raise IndexError("too many indices")
        key += (slice(None),) * (len(self.shape) - len(key))
        shape, strides, offset = [], [], self.offset
        for k, n, s in zip(key, self.shape, self.strides):
            if isinstance(k, slice):
                start, stop, step = k.indices(n)
                length = len(range(start, stop, step))
                offset += start * s if length else 0
                shape.append(length)
                strides.append(s * step)
            else:
                if not -n <= k < n:
                    raise IndexError(f"index {k} out of range for length {n}")
                offset += (k % n) * s
        if not shape:
            return self.buffer[offset]
        return MiniArray(self.buffer, shape, strides, offset)

    @property
    def T(self) -> MiniArray:
        return MiniArray(self.buffer, self.shape[::-1], self.strides[::-1], self.offset)

    def reshape(self, *shape: int) -> MiniArray:
        if math.prod(shape) != math.prod(self.shape):
            raise ValueError("sizes differ")
        expected = row_major(self.shape)
        if any(n != 1 and s != e for n, s, e in zip(self.shape, self.strides, expected)):
            raise ValueError("not contiguous: a copy would be needed")
        return MiniArray(self.buffer, shape, None, self.offset)

    def tolist(self) -> list:
        return [v.tolist() if isinstance(v, MiniArray) else v
                for v in (self[i] for i in range(self.shape[0]))]
