"""Investigation 9: prices always start to fall last month.   Run: python tools/investigate.py 9

A dashboard shows the average price in 400 shops, month by month. Its newest months always go down, and people have started to
ask why prices fall. Two months later the same months look normal, and a new fall has appeared at the end. The team checked the
query: no figure is counted twice, and no figure has ever been changed after it arrived. One of them says: "Some shops are
missing in the newest month. Compare only the shops that have both months, and the problem is gone." Is it?
"""
import sqlite3

import numpy as np

TODAY = 12 * 2024 + 11  # the screen is read at the end of this month, December 2024

DASHBOARD = """
    WITH monthly AS (SELECT month, count(*) AS shops, avg(price) AS average FROM figures GROUP BY month)
    SELECT month, shops, average, average - lag(average) OVER (ORDER BY month) AS change
    FROM monthly ORDER BY month DESC LIMIT 6"""


def load(seed: int = 7) -> sqlite3.Connection:
    """Return a database with two tables. A month is 12 * year + month - 1, as in the chapter.

    shops   (shop_id INTEGER PRIMARY KEY, region TEXT, size TEXT)
    figures (shop_id INTEGER, month INTEGER, price REAL, received INTEGER, PRIMARY KEY (shop_id, month))

    `received` is the month in which the row was written into the table. Treat this function as a black box.

    """
    rng, months = np.random.default_rng(seed), 36
    level = rng.normal(100, 6, size=400)
    dear = level > 103
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE shops (shop_id INTEGER PRIMARY KEY, region TEXT NOT NULL, size TEXT NOT NULL) STRICT")
    db.execute("CREATE TABLE figures (shop_id INTEGER NOT NULL REFERENCES shops, month INTEGER NOT NULL, price REAL NOT NULL,"
               " received INTEGER NOT NULL, PRIMARY KEY (shop_id, month)) STRICT")
    rows = []
    for shop in range(400):
        moves = rng.random(months) < 0.6
        change = np.where(moves, rng.normal(0.4, 2.8, size=months), 0.0)
        price = level[shop] + np.cumsum(change)
        chance = 0.06 + 0.3 * dear[shop] + 0.5 * (change > 0)
        wait = np.where(rng.random(months) < chance, rng.integers(1, 3, size=months), 0)
        for k in np.flatnonzero(rng.random(months) > 0.02):
            month = TODAY - months + int(k)
            rows.append((shop + 1, month, round(float(price[k]), 1), month + 1 + int(wait[k])))
    regions, sizes = rng.choice(["north", "coast", "south"], 400), rng.choice(["small", "large"], 400)
    db.executemany("INSERT INTO shops VALUES (?, ?, ?)", [(i + 1, str(r), str(s)) for i, (r, s) in enumerate(zip(regions, sizes))])
    db.executemany("INSERT INTO figures VALUES (?, ?, ?, ?)", [rows[i] for i in rng.permutation(len(rows)) if rows[i][3] <= TODAY])
    db.commit()
    return db


if __name__ == "__main__":
    db = load()
    print("The screen today:")
    print("month     shops  average  change")
    for month, shops, average, change in db.execute(DASHBOARD).fetchall()[::-1]:
        print(f"{month // 12}-{month % 12 + 1:02} {shops:8} {average:8.2f} {change:+7.2f}")
    print("\nFrom the screen that a colleague saved a month ago: 2024-10, 261 shops, average 105.36, change -1.25")
