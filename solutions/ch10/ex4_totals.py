"""Remember for each key what it has added to the sum, and from which delivery. A newer row takes the old amount out again.
A withdrawn key must stay in the dictionary: without its delivery number, an older row that comes later would bring it back."""
from collections.abc import Hashable


class Totals:
    def __init__(self) -> None:
        self.newest: dict[Hashable, tuple[int, int]] = {}  # key -> (delivery, amount that is in the sum)
        self.sum = 0

    def add(self, delivery: int, rows: list[tuple[Hashable, int | None]]) -> None:
        for key, amount in rows:
            before, counted = self.newest.get(key, (delivery - 1, 0))
            if delivery > before:
                self.newest[key] = (delivery, amount or 0)
                self.sum += (amount or 0) - counted

    def total(self) -> int:
        return self.sum
