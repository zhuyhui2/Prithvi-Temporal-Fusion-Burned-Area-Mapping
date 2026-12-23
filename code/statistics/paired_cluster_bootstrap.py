#!/usr/bin/env python3
"""Paired cluster bootstrap and randomization test from per-chip confusion counts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


COUNT_FIELDS = ("tp", "fp", "fn", "tn")


def load(path: Path, cluster_field: str) -> dict[str, np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row[cluster_field]
            if not key:
                raise RuntimeError(f"Empty {cluster_field!r} in {path}")
            counts = np.asarray([int(row[field]) for field in COUNT_FIELDS], dtype=np.int64)
            grouped[key] = grouped.get(key, np.zeros(4, dtype=np.int64)) + counts
    if not grouped:
        raise RuntimeError(f"No rows in {path}")
    return grouped


def metric(counts: np.ndarray, name: str) -> np.ndarray:
    tp, fp, fn, tn = (counts[..., index] for index in range(4))
    if name == "iou1":
        denominator = tp + fp + fn
        return np.divide(tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    if name == "fpr":
        denominator = fp + tn
        return np.divide(fp, denominator, out=np.zeros_like(fp, dtype=float), where=denominator > 0)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--label-a", required=True)
    parser.add_argument("--label-b", required=True)
    parser.add_argument("--cluster-field", default="key")
    parser.add_argument("--metric", choices=("iou1", "fpr"), default="iou1")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    a = load(args.model_a, args.cluster_field)
    b = load(args.model_b, args.cluster_field)
    if set(a) != set(b):
        only_a = sorted(set(a) - set(b))[:5]
        only_b = sorted(set(b) - set(a))[:5]
        raise RuntimeError(f"Paired cluster mismatch; only_a={only_a}, only_b={only_b}")
    keys = sorted(a)
    counts_a = np.stack([a[key] for key in keys])
    counts_b = np.stack([b[key] for key in keys])
    observed = float(metric(counts_a.sum(axis=0), args.metric) - metric(counts_b.sum(axis=0), args.metric))

    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(keys), size=(args.iterations, len(keys)))
    sampled_a = counts_a[indices].sum(axis=1)
    sampled_b = counts_b[indices].sum(axis=1)
    differences = metric(sampled_a, args.metric) - metric(sampled_b, args.metric)
    ci_low, ci_high = np.quantile(differences, [0.025, 0.975])

    # Swap complete paired clusters under H0 to obtain a valid two-sided randomization p-value.
    swaps = rng.integers(0, 2, size=(args.iterations, len(keys)), dtype=np.int8).astype(bool)
    null_a = np.where(swaps[..., None], counts_b[None, :, :], counts_a[None, :, :]).sum(axis=1)
    null_b = np.where(swaps[..., None], counts_a[None, :, :], counts_b[None, :, :]).sum(axis=1)
    null_difference = metric(null_a, args.metric) - metric(null_b, args.metric)
    p_two_sided = float((np.count_nonzero(np.abs(null_difference) >= abs(observed)) + 1) / (args.iterations + 1))

    payload = {
        "label_a": args.label_a,
        "label_b": args.label_b,
        "model_a": str(args.model_a.resolve()),
        "model_b": str(args.model_b.resolve()),
        "metric": args.metric,
        "difference_definition": "A minus B",
        "cluster_field": args.cluster_field,
        "n_clusters": len(keys),
        "iterations": args.iterations,
        "seed": args.seed,
        "observed_difference": observed,
        "bootstrap_mean_difference": float(np.mean(differences)),
        "bootstrap_95_ci": [float(ci_low), float(ci_high)],
        "bootstrap_probability_a_gt_b": float(np.mean(differences > 0)),
        "paired_randomization_p_two_sided": p_two_sided,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
