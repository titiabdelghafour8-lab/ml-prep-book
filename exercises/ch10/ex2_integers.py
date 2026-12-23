"""Exercise 10.2 (core): store whole numbers in few bytes. No zlib, no pickle, no numpy: only your own bytes."""


def encode(numbers: list[int]) -> bytes:
    """Any list of whole numbers from -2**62 to 2**62, also an empty one. `decode` must give back the same list.

    Three kinds of columns must become small. Each limit has 20 bytes on top, for the first number and your own notes:
    - a time stamp per row, in milliseconds, sorted, with less than 64 between neighbours: at most 1.1 bytes per number
    - a counter that grows by the same step in every row, such as 0, 60, 120: at most 40 bytes for 100,000 numbers
    - 1,000 numbers without any pattern: at most 10.1 bytes per number

    Hint for the design: neighbours look alike. Which numbers are smaller than the numbers themselves?
    """
    raise NotImplementedError


def decode(data: bytes) -> list[int]:
    raise NotImplementedError
