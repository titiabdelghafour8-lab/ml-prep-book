"""Investigation 10: the busy days that lose tokens.   Run: python tools/investigate.py 10

A gateway writes one line for each call to a language model, in batches. A batch that is not confirmed is sent again, so about one
line in fifty arrives twice. The import removes lines that are equal in every column. This was tested with care, and for weeks the
table agreed with the invoice of the provider, almost to the last token.

On day 15 a large customer joined, and the traffic doubled. In the same night the gateway was updated. Since then the table is
below the invoice, every day, and more on busy days. The team says: "The gateway loses lines when it is busy. Buy a larger one."
Is that the reason? And what would you do instead?
"""
import numpy as np

CLIENTS = ("search", "chat", "mail", "code", "monitor", "tagger")


def load(seed: int = 5) -> tuple[list[tuple[int, str, str, int, int, int]], dict[int, int]]:
    """Return the lines as they arrived, and the invoice: day -> tokens.

    A line is (day, time of the day, client, tokens, batch, position in the batch). Treat this function as a black box.

    """
    rng = np.random.default_rng(seed)
    lines, invoice, batch = [], {}, 0
    for day in range(1, 29):
        size = int((12_000 if day < 15 else 24_000) * rng.uniform(0.75, 1.25))
        hour = np.sort(np.clip(rng.normal(13.5, 1.8, size=size), 0, 23.999))  # most calls come around noon
        client = rng.choice(6, size=size, p=[0.22, 0.20, 0.12, 0.10, 0.20, 0.16])
        tokens = rng.lognormal(6.3, 0.9, size=size).astype(int) + 5
        tokens = np.where(client == 4, 900, tokens)  # the monitor always asks the same question
        tokens = np.where(client == 5, 1400 + rng.integers(0, 4, size=size), tokens)
        invoice[day] = int(tokens.sum())
        whole = (hour * 3_600_000).astype(int)
        texts = [f"{t // 3_600_000:02}:{t // 60_000 % 60:02}:{t // 1000 % 60:02}" + (f".{t % 1000:03}" if day < 15 else "") for t in whole]
        rows = [(day, text, CLIENTS[c], int(n)) for text, c, n in zip(texts, client, tokens)]
        for start in range(0, size, 50):
            batch += 1
            part = [(*row, batch, k) for k, row in enumerate(rows[start:start + 50])]
            lines += part * (2 if rng.random() < 0.02 else 1)
    return lines, invoice


def imported(lines: list[tuple]) -> dict[int, int]:
    """What the import does: remove lines that are equal in day, time, client and tokens. Then add up the tokens of each day."""
    total: dict[int, int] = {}
    for day, _, _, tokens in {line[:4] for line in lines}:
        total[day] = total.get(day, 0) + tokens
    return total


if __name__ == "__main__":
    lines, invoice = load()
    table = imported(lines)
    print("day   lines that arrived   tokens in the table     invoice   missing")
    for day in (1, 6, 10, 14, 15, 16, 19, 22, 25, 28):
        arrived = sum(line[0] == day for line in lines)
        print(f"{day:3}{arrived:21,}{table[day]:22,}{invoice[day]:12,}{invoice[day] - table[day]:10,}")
    print("\nsix lines of day 19, around noon:")
    noon = [line for line in lines if line[0] == 19 and line[1] >= "12:00"][:6]
    for line in noon:
        print("  ", line)
