def backward_order(root, parents):
    """Kahn's algorithm: emit a node once all of its children have been emitted."""
    waiting, todo, seen = {root: 0}, [root], {root}
    while todo:  # count how many children use each node
        for p in parents(todo.pop()):
            waiting[p] = waiting.get(p, 0) + 1
            if p not in seen:
                seen.add(p)
                todo.append(p)
    order, ready = [], [root]
    while ready:
        node = ready.pop()
        order.append(node)
        for p in parents(node):
            waiting[p] -= 1
            if waiting[p] == 0:
                ready.append(p)
    return order
