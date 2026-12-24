"""For Investigation 12. Do not open this file before you have a theory."""
import numpy as np

from places import examples, split_names


def batches(program: str, context: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The training examples of one pass, in the order in which the program reads them."""
    names = split_names(seed)[0]
    x, y, _ = examples(names if program == "A" else sorted(names), context)
    return x, y
