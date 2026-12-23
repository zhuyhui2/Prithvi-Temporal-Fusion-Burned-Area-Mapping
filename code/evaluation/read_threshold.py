#!/usr/bin/env python3
"""Print a validation-selected threshold from a Paper 1 calibration summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.summary.read_text(encoding="utf-8"))
    if "best_val_threshold" in payload:
        threshold = payload["best_val_threshold"]
    else:
        metrics = payload["metrics_micro"]
        threshold = metrics.get("optimal_threshold_IoU_1", metrics["threshold"])
    print(f"{float(threshold):.10f}")


if __name__ == "__main__":
    main()
