"""Export only the paper trial cells from specification_overview.xlsx."""
import csv
from pathlib import Path
import sys

from openpyxl import load_workbook

book = load_workbook(sys.argv[1], data_only=True)
with Path(__file__).with_name("trials.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["method", "scenario", "spec", "c", "minutes"] + list(range(1, 19)))
    for method, sheet, offsets in [("search", "result", range(3)),
                                   ("baseline", "result ablation", [1])]:
        for index, letter in enumerate("ABCDEFG"):
            spec = book["Scenario overview"].cell(index + 4, 3).value
            for offset in offsets:
                row = book[sheet][9 + 3 * index + offset]
                steps = [cell.value for cell in row[2:20]]
                assert all(isinstance(n, int) for n in steps), (sheet, letter, steps)
                writer.writerow([method, letter, spec, row[1].value, row[21].value] + steps)
