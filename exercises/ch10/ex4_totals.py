"""Exercise 10.4 (core): a total that survives copies, corrections and a wrong order."""
from collections.abc import Hashable

class Totals:
    """The sum of the newest amount of each key. Deliveries come in any order, and some come twice.

    add(delivery, rows)   delivery is a whole number, and a higher one is newer. rows holds pairs (key, amount), each key at most
                          once. An amount of None withdraws the key: it counts as 0 until a newer delivery has a number again.
                          The same delivery always has the same rows.
    total()               the sum, after all deliveries so far. For each key only the newest delivery that has this key counts.
                          It must cost O(1): a dashboard asks for it all the time.
    """

    def __init__(self) -> None:
        raise NotImplementedError

    def add(self, delivery: int, rows: list[tuple[Hashable, int | None]]) -> None:
        raise NotImplementedError

    def total(self) -> int:
        raise NotImplementedError
