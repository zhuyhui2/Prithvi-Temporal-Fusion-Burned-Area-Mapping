#!/usr/bin/env python3
"""Create a recovery manifest containing only unfinished held-out runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    report = Path(args.report).resolve()
    with source.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows:
        raise RuntimeError(f"Empty held-out manifest: {source}")

    complete = []
    incomplete = []
    for source_index, row in enumerate(rows):
        item = dict(row)
        item["source_index"] = str(source_index)
        run_complete = Path(row["run_dir"]) / "RUN_COMPLETE"
        if run_complete.is_file():
            complete.append(item)
        else:
            incomplete.append(item)

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in incomplete)

    payload = {
        "source_manifest": str(source),
        "recovery_manifest": str(output),
        "total_runs": len(rows),
        "already_complete": len(complete),
        "remaining": len(incomplete),
        "complete_source_indices": [int(row["source_index"]) for row in complete],
        "remaining_source_indices": [int(row["source_index"]) for row in incomplete],
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
