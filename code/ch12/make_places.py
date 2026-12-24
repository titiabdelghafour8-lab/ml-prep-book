"""Make places.csv from the GeoNames file of Morocco.

    python code/ch12/make_places.py MA.txt

MA.txt comes from https://download.geonames.org/export/dump/MA.zip (GeoNames, CC BY 4.0).
The list in this folder was made from the file of 2026-12-23.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

# "Douar" means hamlet and opens every third name. The others name a house, a cooperative or a district.
SKIP = {"dar", "cooperative", "hay", "lotissement", "commune", "caidat", "cite", "ferme", "quartier"}


def clean(name: str) -> str | None:
    """Lower case, letters and single spaces. None if the name is not usable."""
    name = re.sub(r"[ '\-]+", lambda m: "" if m.group() == "'" else " ", name.lower()).strip()
    name = name.removeprefix("douar ")
    usable = re.fullmatch(r"[a-z]+( [a-z]+)*", name) and 3 <= len(name) <= 18
    return name if usable and name.split()[0] not in SKIP else None


def main(source: str) -> None:
    with open(source, encoding="utf-8", newline="") as file:
        rows = csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        names = [clean(row[2]) for row in rows if row[6] == "P"]  # P: a populated place
    count = Counter(name for name in names if name)
    lines = ["name,places"] + [f"{name},{n}" for name, n in sorted(count.items())]
    Path(__file__).with_name("places.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(count.values())} places, {len(count)} different names")


if __name__ == "__main__":
    main(sys.argv[1])
