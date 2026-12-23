#!/usr/bin/env python3
"""Calibrate or evaluate a Paper 1 U-TAE checkpoint without test-set tuning."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_utae import UtaeSegmentationModule, load_config
from utae_data import make_dataset


def counts_from_prediction(prediction: torch.Tensor, target: torch.Tensor) -> tuple[int, int, int, int, int]:
    prediction = prediction.detach().long().reshape(-1)
    target = target.detach().long().reshape(-1)
    valid = target != -1
    prediction = prediction[valid]
    target = target[valid]
    tp = int(((prediction == 1) & (target == 1)).sum().item())
    fp = int(((prediction == 1) & (target == 0)).sum().item())
    fn = int(((prediction == 0) & (target == 1)).sum().item())
    tn = int(((prediction == 0) & (target == 0)).sum().item())
    return tp, fp, fn, tn, int((~valid).sum().item())


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    epsilon = 1e-12
    iou_1 = tp / max(tp + fp + fn, epsilon)
    iou_0 = tn / max(tn + fp + fn, epsilon)
    precision = tp / max(tp + fp, epsilon)
    recall = tp / max(tp + fn, epsilon)
    return {
        "IoU_1": iou_1,
        "IoU_0": iou_0,
        "mIoU": 0.5 * (iou_0 + iou_1),
        "Precision_1": precision,
        "Recall_1": recall,
        "F1_1": 2.0 * precision * recall / max(precision + recall, epsilon),
        "Specificity": tn / max(tn + fp, epsilon),
        "FPR": fp / max(tn + fp, epsilon),
        "Pixel_Accuracy": (tp + tn) / max(tp + fp + fn + tn, epsilon),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def update_histograms(
    probability: torch.Tensor,
    target: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
) -> None:
    probability = probability.detach().float().reshape(-1)
    target = target.detach().long().reshape(-1)
    valid = target != -1
    probability = probability[valid].clamp_(0.0, 1.0)
    target = target[valid]
    bins = positive.numel()
    indices = torch.clamp((probability * (bins - 1)).long(), 0, bins - 1)
    positive += torch.bincount(indices[target == 1].cpu(), minlength=bins)
    negative += torch.bincount(indices[target == 0].cpu(), minlength=bins)


def probability_summary(positive: torch.Tensor, negative: torch.Tensor) -> dict[str, float | int]:
    positive_descending = positive.double().flip(0)
    negative_descending = negative.double().flip(0)
    tp = torch.cumsum(positive_descending, dim=0)
    fp = torch.cumsum(negative_descending, dim=0)
    total_positive = max(float(positive_descending.sum().item()), 1.0)
    fn = total_positive - tp
    precision = tp / torch.clamp(tp + fp, min=1.0)
    recall = tp / total_positive
    previous_recall = torch.cat([torch.zeros(1, dtype=recall.dtype), recall[:-1]])
    average_precision = torch.sum((recall - previous_recall) * precision)
    iou = tp / torch.clamp(tp + fp + fn, min=1.0)
    best_index = int(torch.argmax(iou).item())
    bins = positive.numel()
    best_bin = bins - 1 - best_index
    return {
        "PR_AUC_approx": float(average_precision.item()),
        "optimal_threshold_IoU_1": best_bin / float(bins - 1),
        "optimal_threshold_IoU_1_value": float(iou[best_index].item()),
        "probability_bins": int(bins),
    }


def metrics_at_histogram_threshold(
    positive: torch.Tensor, negative: torch.Tensor, threshold: float
) -> dict[str, float | int]:
    bins = positive.numel()
    start = int(round(float(threshold) * (bins - 1)))
    start = max(0, min(start, bins - 1))
    tp = int(positive[start:].sum().item())
    fp = int(negative[start:].sum().item())
    fn = int(positive[:start].sum().item())
    tn = int(negative[:start].sum().item())
    return metrics_from_counts(tp, fp, fn, tn)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_model(config: dict[str, Any], checkpoint: Path, device: torch.device) -> UtaeSegmentationModule:
    module = UtaeSegmentationModule.load_from_checkpoint(str(checkpoint), map_location=device)
    expected_channels = {"none": 0, "dnbr": 2, "full": 8}[config["data"]["physical_mode"]]
    if module.model.physical_channels != expected_channels:
        raise RuntimeError("Checkpoint physical branch does not match the supplied U-TAE config.")
    module = module.to(device)
    module.eval()
    return module


def make_loader(config: dict[str, Any], args: argparse.Namespace) -> tuple[Any, DataLoader]:
    data = config["data"]
    dataset = make_dataset(
        data_dir=args.data_dir or data["data_dir"],
        split_txt=args.split_txt,
        frame_order=data["frame_order"],
        physical_mode=data["physical_mode"],
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    return dataset, loader


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def save_prediction_bundle(
    output_dir: Path,
    key: str,
    probability: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> Path:
    """Save one geospatially keyed prediction bundle for reproducible figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    output_path = output_dir / f"{safe_key}.npz"
    np.savez_compressed(
        output_path,
        probability=probability.detach().cpu().float().squeeze(0).numpy().astype(np.float16),
        prediction=prediction.detach().cpu().squeeze(0).numpy().astype(np.uint8),
        target=target.detach().cpu().squeeze(0).numpy().astype(np.int8),
    )
    return output_path


def evaluate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_output_dir = (
        Path(args.prediction_output_dir).resolve() if args.prediction_output_dir else None
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = load_model(config, checkpoint, device)
    _, loader = make_loader(config, args)

    positive_hist = torch.zeros(args.probability_bins, dtype=torch.long)
    negative_hist = torch.zeros(args.probability_bins, dtype=torch.long)
    rows: list[dict[str, Any]] = []
    total_ignored = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            keys = batch.pop("key")
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = module._logits(batch)
            probability = torch.softmax(logits.float(), dim=1)[:, 1]
            target = batch["mask"]
            update_histograms(probability, target, positive_hist, negative_hist)
            if args.mode == "evaluate":
                prediction = (probability >= args.threshold).long()
                if prediction_output_dir is not None:
                    save_prediction_bundle(
                        prediction_output_dir,
                        str(keys[0]),
                        probability,
                        prediction,
                        target,
                    )
                tp, fp, fn, tn, ignored = counts_from_prediction(prediction, target)
                total_ignored += ignored
                rows.append(
                    {
                        "model_label": args.model_label,
                        "key": str(keys[0]),
                        "IoU_1": metrics_from_counts(tp, fp, fn, tn)["IoU_1"],
                        "mIoU": metrics_from_counts(tp, fp, fn, tn)["mIoU"],
                        "Precision_1": metrics_from_counts(tp, fp, fn, tn)["Precision_1"],
                        "Recall_1": metrics_from_counts(tp, fp, fn, tn)["Recall_1"],
                        "F1_1": metrics_from_counts(tp, fp, fn, tn)["F1_1"],
                        "Specificity": metrics_from_counts(tp, fp, fn, tn)["Specificity"],
                        "FPR": metrics_from_counts(tp, fp, fn, tn)["FPR"],
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "tn": tn,
                        "ignored": ignored,
                    }
                )
            if (index + 1) % 100 == 0:
                print(f"Evaluated {index + 1} chips for {args.model_label}")

    probability_metrics = probability_summary(positive_hist, negative_hist)
    if args.mode == "calibrate":
        threshold = float(probability_metrics["optimal_threshold_IoU_1"])
        aggregate = metrics_at_histogram_threshold(positive_hist, negative_hist, threshold)
    else:
        threshold = float(args.threshold)
        tp = sum(int(row["tp"]) for row in rows)
        fp = sum(int(row["fp"]) for row in rows)
        fn = sum(int(row["fn"]) for row in rows)
        tn = sum(int(row["tn"]) for row in rows)
        aggregate = metrics_from_counts(tp, fp, fn, tn)
    aggregate.update(probability_metrics)
    aggregate.update({"threshold": threshold, "n_chips": len(loader.dataset), "ignored": total_ignored})

    safe_label = "".join(character if character.isalnum() or character in "._-" else "_" for character in args.model_label)
    summary_path = output_dir / f"{safe_label}_{args.mode}_summary.json"
    summary = {
        "model_label": args.model_label,
        "dataset_label": args.dataset_label,
        "mode": args.mode,
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(checkpoint),
        "frame_order": config["data"]["frame_order"],
        "physical_mode": config["data"]["physical_mode"],
        "normalize_images": True,
        "mask_size": 512,
        "metrics_micro": aggregate,
        "per_chip_csv": "",
        "prediction_output_dir": (
            str(prediction_output_dir) if prediction_output_dir is not None else ""
        ),
    }
    if args.mode == "evaluate":
        per_chip_path = output_dir / f"{safe_label}_per_chip.csv"
        fields = [
            "model_label",
            "key",
            "IoU_1",
            "mIoU",
            "Precision_1",
            "Recall_1",
            "F1_1",
            "Specificity",
            "FPR",
            "tp",
            "fp",
            "fn",
            "tn",
            "ignored",
        ]
        write_csv(per_chip_path, rows, fields)
        summary["per_chip_csv"] = str(per_chip_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--dataset-label", required=True)
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--split-txt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("calibrate", "evaluate"), default="evaluate")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--probability-bins", type=int, default=1001)
    parser.add_argument("--prediction-output-dir", default="")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
