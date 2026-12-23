"""Store the steps between neighbours, with as many bytes as each one needs, or as runs. Take the shorter of the two."""
from itertools import accumulate, groupby


def put(value: int, out: bytearray) -> None:
    """A whole number of any sign. First 0, -1, 1, -2, 2 ... become 0, 1, 2, 3, 4 ... Then 7 bits per byte.

    The eighth bit says that more bytes follow. So a small number takes one byte.
    """
    value = 2 * value if value >= 0 else -2 * value - 1
    while value >= 128:
        out.append(value % 128 + 128)
        value //= 128
    out.append(value)


def numbers_in(data: bytes) -> list[int]:
    out, value, place = [], 0, 0
    for byte in data:
        value |= (byte % 128) << place
        place += 7
        if byte < 128:
            out.append(value // 2 if value % 2 == 0 else -(value + 1) // 2)
            value, place = 0, 0
    return out


def encode(numbers: list[int]) -> bytes:
    steps = [b - a for a, b in zip([0, *numbers], numbers)]
    single, runs = bytearray([0]), bytearray([1])  # the first byte names the method
    for step in steps:
        put(step, single)
    for step, group in groupby(steps):
        put(step, runs)
        put(len(list(group)), runs)
    return bytes(min(single, runs, key=len))


def decode(data: bytes) -> list[int]:
    found = numbers_in(data[1:])
    if data[0] == 1:
        found = [step for step, count in zip(found[0::2], found[1::2]) for _ in range(count)]
    return list(accumulate(found))
