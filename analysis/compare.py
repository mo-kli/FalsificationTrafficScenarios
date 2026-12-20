"""Recalculate the archived trial statistics with the Python standard library."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).parent


def read_trials():
    with (HERE / "trials.csv").open() as stream:
        for row in csv.DictReader(stream):
            values = [int(row[str(i)]) for i in range(1, 19)]
            if any(n != -1 and n <= 0 for n in values):
                raise ValueError(row)
            good = [n for n in values if n > 0]
            key = row["method"], row["scenario"], row["c"]
            if row["method"] == "baseline":
                yield key, (len(good),)
            else:
                minutes = Decimal(row["minutes"]).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                yield key, (len(good), round(mean(good)), round(pstdev(good)), minutes)


def compare():
    with (HERE / "paper.csv").open() as stream:
        expected = {}
        for method, letter, c, count, avg, std, minutes in list(csv.reader(stream))[1:]:
            result = (int(count),)
            if minutes:
                result += (int(avg), int(std), Decimal(minutes))
            expected[method, letter, c] = result
    rows = list(read_trials())
    if len(rows) != 28 or dict(rows).keys() != expected.keys():
        raise ValueError("Expected 21 search and seven baseline rows")
    for key, result in rows:
        yield key, result, expected[key]


if __name__ == "__main__":
    print("method scenario c | successes mean_steps population_sd archived_minutes")
    for key, actual, paper in compare():
        print(*key, "|", *actual, "OK" if actual == paper else "paper " + " ".join(map(str, paper)))
