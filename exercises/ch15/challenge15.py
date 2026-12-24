"""Stream challenge 15: the doctor. 40 minutes, no AI. The book is allowed.

Write `diagnose`. It gets a function that makes a fresh program: make(names, steps=2000), with the methods and attributes of
code/ch15/program.py. Return ONE word:

"data"      wrong pairs of input and target, in the stored examples or in a batch, or some examples are missing
"batch"     the examples are right, but a batch does not draw them all with the same chance
"mixing"    examples in one batch influence each other, while training or in use
"idle"      a weight does not learn
"measure"   evaluate() does not give the mean loss of the model in use
"healthy"   none of these

There is one illness at most. Healthy programs can have other sizes, dropout and rates than the one of the chapter.
At most 60 seconds for all patients together, on the CPU. So do not look at all examples: `make` also takes a part of the names. Do not open patients15.py: it is the answer.
"""
from collections.abc import Callable

from program import Program


def diagnose(make: Callable[..., Program], names: list[str]) -> str:
    """One of the six words above."""
    raise NotImplementedError
