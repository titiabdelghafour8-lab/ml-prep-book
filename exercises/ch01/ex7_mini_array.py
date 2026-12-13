"""Exercise 1.7 (optional, hard): a tiny ndarray on top of a Python list. No NumPy.

Strides are counted in elements, not bytes. No operation may copy the buffer.
"""
from __future__ import annotations

from collections.abc import Sequence


class MiniArray:
    def __init__(self, buffer: list, shape: Sequence[int],
                 strides: Sequence[int] | None = None, offset: int = 0) -> None:
        """With strides=None, use row-major order."""
        raise NotImplementedError

    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> MiniArray | float:
        """key: one int or slice, or a tuple of them. Missing axes are kept whole.

        An int removes its axis. Return a number when no axis is left, else a MiniArray view.
        Support negative indices and negative steps. Raise IndexError when out of range.
        """
        raise NotImplementedError

    @property
    def T(self) -> MiniArray:
        raise NotImplementedError

    def reshape(self, *shape: int) -> MiniArray:
        """Raise ValueError if the view is not contiguous in row-major order, or sizes differ."""
        raise NotImplementedError

    def tolist(self) -> list:
        raise NotImplementedError
