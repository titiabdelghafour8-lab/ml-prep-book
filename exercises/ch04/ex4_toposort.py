"""Exercise 4.4 (core): order a graph so that gradients are complete."""
from collections.abc import Callable, Hashable


def backward_order(root: Hashable, parents: Callable[[Hashable], list[Hashable]]) -> list[Hashable]:
    """Return every node reachable from root, each one before all of its parents.

    `parents` is a function: parents(node) -> list of nodes. Nodes are hashable.
    Must handle a chain of 100,000 nodes, so plain recursion will not work.
    """
    raise NotImplementedError
