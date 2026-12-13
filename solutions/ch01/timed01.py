"""Solutions to the timed problems of chapter 1."""


def same_words(texts: list[str]) -> list[list[int]]:
    groups: dict[tuple[str, ...], list[int]] = {}
    for i, text in enumerate(texts):
        groups.setdefault(tuple(sorted(text.split())), []).append(i)
    return list(groups.values())  # a dict keeps the order of insertion


def longest_streak(days: list[int]) -> int:
    present, best = set(days), 0
    for start in present:
        if start - 1 in present:
            continue  # not the beginning of a run, so each day is visited at most twice
        end = start
        while end + 1 in present:
            end += 1
        best = max(best, end - start + 1)
    return best


def count_spans(values: list[int], target: int) -> int:
    seen, total, count = {0: 1}, 0, 0  # how often each running sum has appeared
    for v in values:
        total += v
        count += seen.get(total - target, 0)  # spans that end here
        seen[total] = seen.get(total, 0) + 1
    return count
