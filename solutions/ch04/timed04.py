"""Solutions to the timed problems of chapter 4."""


def count_groups(n: int, links: list[tuple[int, int]]) -> int:
    neighbours = [[] for _ in range(n)]
    for a, b in links:
        neighbours[a].append(b)
        neighbours[b].append(a)
    seen, groups = [False] * n, 0
    for start in range(n):
        if seen[start]:
            continue
        groups += 1
        seen[start], todo = True, [start]
        while todo:
            for m in neighbours[todo.pop()]:
                if not seen[m]:
                    seen[m] = True
                    todo.append(m)
    return groups


def finish_time(hours: dict[str, int], needs: dict[str, list[str]]) -> int:
    waiting = {job: len(needs.get(job, [])) for job in hours}
    unlocks = {job: [] for job in hours}
    for job, before in needs.items():
        for b in before:
            unlocks[b].append(job)
    start = dict.fromkeys(hours, 0)
    ready, done, last = [job for job, n in waiting.items() if n == 0], 0, 0
    while ready:
        job = ready.pop()
        done += 1
        end = start[job] + hours[job]
        last = max(last, end)
        for after in unlocks[job]:
            start[after] = max(start[after], end)
            waiting[after] -= 1
            if waiting[after] == 0:
                ready.append(after)
    if done < len(hours):
        raise ValueError("the jobs need each other in a cycle")
    return last


def convert(rates: list[tuple[str, str, float]], amount: float, source: str, target: str) -> float | None:
    from math import frexp, ldexp

    # Keep each amount as a fraction times a power of two until the end.
    graph: dict[str, list[tuple[str, float, int]]] = {}
    for a, b, rate in rates:
        mantissa, exponent = frexp(rate)
        graph.setdefault(a, []).append((b, mantissa, exponent))
        graph.setdefault(b, []).append((a, 1 / mantissa, -exponent))
    if source not in graph or target not in graph:
        return None
    value, todo = {source: frexp(amount)}, [source]
    while todo:
        unit = todo.pop()
        fraction, power = value[unit]
        for other, factor, shift in graph[unit]:
            if other not in value:
                part, extra = frexp(fraction * factor)
                value[other] = (part, power + shift + extra)
                todo.append(other)
    return ldexp(*value[target]) if target in value else None
