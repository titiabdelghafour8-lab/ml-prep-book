"""Exercise 10.6 (core): check a file against a written agreement, and account for every row."""


def validate(data: bytes, spec: dict) -> tuple[list[dict], list[tuple[int, str]]]:
    """Return the accepted rows, and the quarantine as pairs (line number, reason). Line 1 is the header.

    data is a CSV file in UTF-8, without quotes: every comma separates two cells. spec is the agreement, for example

        {"columns": {"day": {"type": "int", "min": 0},
                     "gpu": {"type": "text", "values": ["a100", "h100"]},
                     "watt": {"type": "float", "min": 0, "max": 900, "optional": True}},
         "key": ["day", "gpu"]}

    Refuse the whole file with a ValueError if it is not UTF-8, if its last line does not end with a newline, or if the columns of
    the header are not exactly those of the spec, each one once. Their ORDER may differ.

    Each line after the header is accepted or gets ONE reason, the first that applies:
    1. "cells"            the number of cells is not the number of columns
    2. "NAME: missing"    an empty cell. For a column with "optional": True, an empty cell is fine and becomes None
       "NAME: type"       int: digits, with or without a leading "-". float: the same, with an optional "." and more digits.
                          Nothing else: no "1e3", "nan", "+5", " 5" or "1_000"
       "NAME: range"      below "min" or above "max". Both limits are allowed values, and both are optional
       "NAME: value"      not in "values", if the spec has such a list
       Test the columns in the order of the spec, and each column in the order of these four lines.
    3. "key"              the same key as another line that has passed 1 and 2. All such lines go to quarantine

    An accepted row is a dictionary from column to value, with int, float, str or None. Both lists are in the order of the file.
    """
    raise NotImplementedError
