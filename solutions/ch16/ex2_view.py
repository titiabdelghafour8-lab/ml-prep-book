"""Exercise 16.2 (core): how far does a stack of convolutions see?"""


def view(layers: list[tuple[int, int, int]]) -> tuple[int, int]:
    """Layers from the input to the output, each as (kernel, gap, stride). Return (size, step).

    size: how many places of the input lie between the first and the last one that a single output can see, both included.
    step: how many places of the input the view moves from one output to the next.
    A layer looks at `kernel` of its inputs, `gap` apart (1: neighbours), and gives an output at every `stride`-th place.
    No layers: (1, 1).
    """
    size, step = 1, 1
    for kernel, gap, stride in layers:
        size += (kernel - 1) * gap * step
        step *= stride
    return size, step


def layers_needed(places: int, kernel: int) -> int:
    """The smallest number of layers with the gaps 1, kernel, kernel**2, ... (stride 1) whose view has at least `places` places."""
    count, size = 0, 1
    while size < places:
        size *= kernel
        count += 1
    return count
