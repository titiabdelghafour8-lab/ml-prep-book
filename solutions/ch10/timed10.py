"""Timed coding 10: solutions."""
import heapq
from collections import defaultdict


def common(a: str, b: str) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def short_names(names: list[str]) -> list[str]:
    """In sorted order, the command that shares the longest beginning is a neighbour. One letter more tells them apart."""
    order, out = sorted(names), {}
    for i, name in enumerate(order):
        shared = max((common(name, order[j]) for j in (i - 1, i + 1) if 0 <= j < len(order)), default=0)
        out[name] = name[:shared + 1]
    return [out[name] for name in names]


def parse_csv(text: str) -> list[list[str]]:
    """One loop per cell. The character after a cell decides what comes next."""
    rows: list[list[str]] = []
    row: list[str] = []
    i, n = 0, len(text)
    while i < n or row:
        if text[i:i + 1] == '"':
            parts, i = [], i + 1
            while True:
                end = text.find('"', i)
                if end < 0:
                    raise ValueError("a quote is not closed")
                parts.append(text[i:end])
                i = end + 1
                if text[i:i + 1] != '"':
                    break
                parts.append('"')
                i += 1
            if i < n and text[i] not in ",\n":
                raise ValueError("text after a closing quote")
            row.append("".join(parts))
        else:
            start = i
            while i < n and text[i] not in ",\n":
                i += 1
            row.append(text[start:i])
        if text[i:i + 1] == ",":
            i += 1  # another cell follows, perhaps an empty one at the end of the text
        else:
            i += 1
            rows.append(row)
            row = []
    return rows


def cheapest_copy(links: list[tuple[str, str, int]], start: str, goal: str) -> int | None:
    """The cheapest path in a map with two floors: before and after the voucher. Using it is a free way to the upper floor."""
    ways = defaultdict(list)
    for a, b, cost in links:
        ways[a].append((b, cost))
    heap, done = [(0, start, False)], set()
    while heap:
        price, place, used = heapq.heappop(heap)
        if place == goal:
            return price
        if (place, used) in done:
            continue
        done.add((place, used))
        for b, cost in ways[place]:
            heapq.heappush(heap, (price + cost, b, used))
            if not used:
                heapq.heappush(heap, (price, b, True))
    return None
