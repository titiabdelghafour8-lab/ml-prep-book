"""First the file, then each row alone, then the rows together. Every line ends in exactly one of the two lists.
The key test comes last: a row that is wrong in itself says nothing about a duplicate."""
import re
from collections import Counter

SHAPES = {"int": r"-?[0-9]+", "float": r"-?[0-9]+(\.[0-9]+)?", "text": r"(?s:.*)"}
MAKE = {"int": int, "float": float, "text": str}


def problem(cell: str, rule: dict) -> str | None:
    if cell == "":
        return None if rule.get("optional") else "missing"
    if not re.fullmatch(SHAPES[rule["type"]], cell):  # int() would also accept " 5", "+5", "1_000" and digits of other scripts
        return "type"
    value = MAKE[rule["type"]](cell)
    if ("min" in rule and value < rule["min"]) or ("max" in rule and value > rule["max"]):
        return "range"
    return "value" if "values" in rule and value not in rule["values"] else None


def validate(data: bytes, spec: dict) -> tuple[list[dict], list[tuple[int, str]]]:
    text, columns = data.decode("utf-8"), spec["columns"]  # UnicodeDecodeError is a ValueError
    if not text.endswith("\n"):
        raise ValueError("the last line is not complete")
    header, *lines = [line.removesuffix("\r").split(",") for line in text[:-1].split("\n")]
    if sorted(header) != sorted(columns):
        raise ValueError(f"unexpected columns: {header}")
    passed, bad = {}, {}
    for number, cells in enumerate(lines, start=2):
        if len(cells) != len(header):
            bad[number] = "cells"
            continue
        row = dict(zip(header, cells))
        found = [f"{name}: {what}" for name, rule in columns.items() if (what := problem(row[name], rule))]
        if found:
            bad[number] = found[0]
        else:
            passed[number] = {name: None if row[name] == "" else MAKE[rule["type"]](row[name]) for name, rule in columns.items()}
    keys = {number: tuple(row[name] for name in spec["key"]) for number, row in passed.items()}
    count = Counter(keys.values())
    bad |= {number: "key" for number, key in keys.items() if count[key] > 1}
    return [row for number, row in passed.items() if number not in bad], sorted(bad.items())
