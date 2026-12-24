"""Make spellings.csv: places of Morocco that are written in several ways.

    python code/ch16/make_spellings.py MA.txt

MA.txt comes from https://download.geonames.org/export/dump/MA.zip (GeoNames, CC BY 4.0).
The list in this folder was made from the file of 2026-12-24.
"""
import csv
import re
import sys
import unicodedata
from pathlib import Path


def clean(name: str) -> str | None:
    """Lower case, no accents, no apostrophes, single spaces, without "douar" (hamlet). None if other signs are left."""
    name = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).lower()
    name = re.sub(r"[ \-]+", " ", re.sub(r"[’'`ʻʼ]", "", name)).strip().removeprefix("douar ")
    return name if re.fullmatch(r"[a-z]+( [a-z]+)*", name) and 3 <= len(name) <= 24 else None


def main(source: str) -> None:
    with open(source, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE) if row[6] == "P"]  # P: a populated place
    lines, places = ["place,spelling"], 0
    for row in rows:
        spellings = sorted({clean(name) for name in [row[1], row[2], *row[3].split(",")]} - {None})
        if len(spellings) > 1:
            places += 1
            lines += [f"{row[0]},{spelling}" for spelling in spellings]
    Path(__file__).with_name("spellings.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{places} places, {len(lines) - 1} spellings")


if __name__ == "__main__":
    main(sys.argv[1])
