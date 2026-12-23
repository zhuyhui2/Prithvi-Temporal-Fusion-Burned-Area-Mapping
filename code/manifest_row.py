#!/usr/bin/env python3
"""Print selected TSV manifest fields as NUL-delimited values."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("usage: manifest_row.py MANIFEST ZERO_BASED_ROW FIELD [FIELD ...]")
    path = Path(sys.argv[1])
    index = int(sys.argv[2])
    fields = sys.argv[3:]
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if index < 0 or index >= len(rows):
        raise IndexError(f"Manifest row {index} outside [0,{len(rows) - 1}]")
    row = rows[index]
    for field in fields:
        if field not in row:
            raise KeyError(f"Missing manifest field: {field}")
        sys.stdout.write(row[field])
        sys.stdout.write("\0")


if __name__ == "__main__":
    main()
