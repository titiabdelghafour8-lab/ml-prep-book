"""A stretched axis gets stride 0: every index along it reads the same memory."""
Shape = tuple[int, ...]


def broadcast_shape(a: Shape, b: Shape) -> Shape:
    n = max(len(a), len(b))
    a, b = (1,) * (n - len(a)) + tuple(a), (1,) * (n - len(b)) + tuple(b)
    out = []
    for p, q in zip(a, b):
        if p != q and 1 not in (p, q):
            raise ValueError(f"cannot broadcast {p} with {q}")
        out.append(q if p == 1 else p)  # not max(p, q): an axis can have length 0
    return tuple(out)


def broadcast_strides(shape: Shape, strides: Shape, target: Shape) -> Shape:
    extra = len(target) - len(shape)
    kept = tuple(0 if n == 1 else s for n, s in zip(shape, strides))
    return (0,) * extra + kept
