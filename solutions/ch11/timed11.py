"""Timed coding 11: solutions."""
def find_rotated(values: list[int], target: int) -> int:
    """At least one half is sorted. Its two ends say whether the target is inside."""
    low, high = 0, len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        if values[low] <= values[mid]:
            if values[low] <= target < values[mid]:
                high = mid - 1
            else:
                low = mid + 1
        elif values[mid] < target <= values[high]:
            low = mid + 1
        else:
            high = mid - 1
    return -1


def rebuild(before: list[int], between: list[int]) -> list[int]:
    """Walk down to the left and keep the open nodes on a stack. The next number of `between` says which node is finished on its
    left side. The third order is the reverse of "node, right, left", so we store children and walk once more.
    """
    if len(before) != len(between) or set(before) != set(between) or len(set(before)) != len(before):
        raise ValueError("the lists do not have the same numbers")
    left, right, stack, j = {}, {}, [], 0
    for node in before:
        parent = None
        while stack and stack[-1] == between[j]:
            parent = stack.pop()
            j += 1
        if parent is not None:
            right[parent] = node
        elif stack:
            left[stack[-1]] = node
        stack.append(node)
    while stack:
        if stack.pop() != between[j]:
            raise ValueError("no tree has these two orders")
        j += 1
    out, open_nodes = [], before[:1]
    while open_nodes:
        node = open_nodes.pop()
        out.append(node)
        open_nodes += [child[node] for child in (left, right) if node in child]
    return out[::-1]


def fair_split(hours: list[int], workers: int) -> int:
    """Large jobs first. Three cuts: a load that reaches the best so far, a worker with the same load as one already tried, and
    not enough room left: below the best, the workers together must still hold all the remaining hours.
    """
    jobs = sorted(hours, reverse=True)
    floor = max([-(-sum(jobs) // workers), *jobs[:1]])
    left = [sum(jobs[i:]) for i in range(len(jobs) + 1)]
    loads, best = [0] * workers, sum(jobs)

    def place(i: int) -> None:
        nonlocal best
        if i == len(jobs):
            best = min(best, max(loads))
            return
        if sum(best - 1 - load for load in loads if load + jobs[-1] < best) < left[i]:
            return
        tried = set()
        for w in range(workers):
            if loads[w] in tried or loads[w] + jobs[i] >= best:
                continue
            tried.add(loads[w])
            loads[w] += jobs[i]
            place(i + 1)
            loads[w] -= jobs[i]
            if best == floor:
                return

    place(0)
    return best
