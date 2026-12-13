"""Solutions to the timed problems of chapter 7."""


def first_error(template: str) -> int | None:
    pairs, opened = {")": "(", "]": "[", "}": "{"}, []  # opened: positions of the brackets still open
    for i, c in enumerate(template):
        if c in "([{":
            opened.append(i)
        elif c in pairs:
            if not opened or template[opened.pop()] != pairs[c]:
                return i
    return opened[0] if opened else None


def fewest_batches(sizes: list[int], total: int) -> list[int] | None:
    """best[t] is the length of the shortest list for t. Its last size s leaves a shortest list for t - s. O(total * len(sizes)).
    Taking the largest size first fails: with sizes 1, 5, 6 and total 10, it gives 6 + 1 + 1 + 1 + 1 instead of 5 + 5."""
    never = total + 1
    best, last = [0] + [never] * total, [0] * (total + 1)
    for s in sizes:
        for t in range(s, total + 1):
            if best[t - s] + 1 < best[t]:
                best[t], last[t] = best[t - s] + 1, s
    if best[total] == never:
        return None
    out = []
    while total:
        out.append(last[total])
        total -= last[total]
    return out


def overtaken(finish: list[float]) -> list[int]:
    """Merge sort. While merging two sorted halves, when an element of the left half is written, the elements of the right half
    already written are exactly those that came later and finished before it.

    Keeping a sorted list and inserting with `bisect` also passes: it moves O(N) numbers per insertion, but very fast ones. Say
    so in an interview, and say what happens for N = 10 million."""
    counts = [0] * len(finish)

    def sort(rows: list[int]) -> list[int]:
        if len(rows) < 2:
            return rows
        middle = len(rows) // 2
        left, right, out, j = sort(rows[:middle]), sort(rows[middle:]), [], 0
        for i in left:
            while j < len(right) and finish[right[j]] < finish[i]:
                out.append(right[j])
                j += 1
            counts[i] += j
            out.append(i)
        return out + right[j:]

    sort(list(range(len(finish))))
    return counts
