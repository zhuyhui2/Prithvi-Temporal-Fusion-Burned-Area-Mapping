# -*- coding: utf-8 -*-
"""Evaluate a trained burn-scar model and export per-chip metrics.

The script loads an existing TerraTorch/Lightning checkpoint and exports both
aggregate metrics and per-chip confusion counts.  It is deliberately independent
from HLS-specific sample-key parsing so ImpactMesh sample ids such as
``EMSR633_1_30TXQ_x658855_y4976645`` are preserved.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from terratorch.cli_tools import LightningInferenceModel
from terratorch.tasks.segmentation_tasks import to_segmentation_prediction


def add_module_paths(paths: list[str]) -> None:
    for value in paths:
        if not value:
            continue
        for item in str(value).split(":"):
            if not item:
                continue
            path = str(Path(item).resolve())
            if path not in sys.path:
                sys.path.insert(0, path)


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    return value


def resolve_test_batch_transform(datamodule):
    """Return the test-time batch transform Lightning would apply after transfer."""
    for attribute in ("test_aug", "aug"):
        transform = getattr(datamodule, attribute, None)
        if transform is not None:
            if not callable(transform):
                raise TypeError(
                    f"{type(datamodule).__name__}.{attribute} is not callable"
                )
            return transform, attribute
    return None, "none"


def tensor_to_python(value):
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.ndim == 0:
            return float(value.item())
        return [float(v) for v in value.flatten().tolist()]
    return value


def sanitize_checkpoint_for_inference(checkpoint: Path, output_dir: Path, model_label: str) -> Path:
    """Drop training-only loss keys that strict inference loaders can reject."""
    checkpoint = checkpoint.resolve()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = weights.get("state_dict") if isinstance(weights, dict) else None
    if state_dict is None:
        return checkpoint

    drop_keys = [
        key
        for key in state_dict
        if key == "criterion.weight"
        or key == "model.criterion.weight"
        or key.endswith(".criterion.weight")
    ]
    if not drop_keys:
        return checkpoint

    cleaned = deepcopy(weights)
    for key in drop_keys:
        cleaned["state_dict"].pop(key, None)

    safe_dir = output_dir / "_sanitized_checkpoints"
    safe_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_label)
    safe_path = safe_dir / f"{safe_label}_{checkpoint.name}"
    torch.save(cleaned, safe_path)
    print(f"Sanitized checkpoint for inference: removed {drop_keys} -> {safe_path}")
    return safe_path


def load_inference_model(config_path: Path, checkpoint_path: Path):
    original_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]
        return LightningInferenceModel.from_config(str(config_path), str(checkpoint_path))
    finally:
        sys.argv = original_argv


def runtime_inference_config(config_path: Path, output_dir: Path) -> Path:
    """Write a CLI-compatible inference config without changing the training YAML."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    # These fields are useful release metadata, but LightningInferenceModel
    # receives the checkpoint separately and its CLI schema does not accept
    # either key at the YAML root.
    for release_only_key in ("ckpt_path", "verbose"):
        config.pop(release_only_key, None)

    if not torch.cuda.is_available():
        trainer = config.setdefault("trainer", {})
        trainer["accelerator"] = "cpu"
        trainer["devices"] = 1
        trainer["precision"] = "32-true"

    runtime_path = output_dir / "_runtime_inference.yaml"
    runtime_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return runtime_path


def key_from_text(value: object) -> str | None:
    """Recover the canonical split key from a dataset filename or sample."""
    text = str(value)
    impact_match = re.search(
        r"(EMSR\d+_[A-Za-z0-9]+_\d{2}[A-Z]{3}_x\d+_y\d+)", text
    )
    if impact_match:
        return impact_match.group(1)
    for prefix in ("agharv", "stressfp"):
        match = re.search(rf"({prefix}_.+?)_HLS\.", text)
        if match:
            return match.group(1)
    hls_match = re.search(r"(T\d{2}[A-Z]{3}\.\d{7}\.v\d+)", text)
    if hls_match:
        return hls_match.group(1)
    return None


def sample_key(dataset, batch_idx: int) -> str:
    if hasattr(dataset, "sample_ids") and batch_idx < len(dataset.sample_ids):
        return str(dataset.sample_ids[batch_idx])
    if hasattr(dataset, "samples") and batch_idx < len(dataset.samples):
        sample = dataset.samples[batch_idx]
        if isinstance(sample, dict) and "key" in sample:
            return str(sample["key"])
        key = key_from_text(sample)
        if key:
            return key
    if hasattr(dataset, "keys") and batch_idx < len(dataset.keys):
        return str(dataset.keys[batch_idx])
    for attribute in ("images", "image_files", "files"):
        values = getattr(dataset, attribute, None)
        if values is None or batch_idx >= len(values):
            continue
        key = key_from_text(values[batch_idx])
        if key:
            return key
    return str(batch_idx)


def validate_dataset_keys(dataset, split_txt: str | None) -> None:
    """Fail closed if evaluator identifiers do not reproduce the frozen split."""
    if not split_txt:
        return
    expected = [
        line.strip()
        for line in Path(split_txt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observed = [sample_key(dataset, index) for index in range(len(dataset))]
    if len(observed) != len(set(observed)):
        raise RuntimeError("Evaluator recovered duplicate sample keys")
    if len(expected) != len(set(expected)):
        raise RuntimeError(f"Split contains duplicate sample keys: {split_txt}")
    if set(observed) != set(expected):
        only_observed = sorted(set(observed) - set(expected))[:5]
        only_expected = sorted(set(expected) - set(observed))[:5]
        raise RuntimeError(
            "Evaluator/split key mismatch: "
            f"n_observed={len(observed)}, n_expected={len(expected)}, "
            f"only_observed={only_observed}, only_expected={only_expected}"
        )


def counts_from_prediction(prediction: torch.Tensor, target: torch.Tensor, ignore_index: int | None):
    pred = prediction.detach().cpu().long().reshape(-1)
    tgt = target.detach().cpu().long().reshape(-1)
    valid = torch.ones_like(tgt, dtype=torch.bool)
    if ignore_index is not None:
        valid = tgt != ignore_index
    pred = pred[valid]
    tgt = tgt[valid]
    tp = int(((pred == 1) & (tgt == 1)).sum().item())
    fp = int(((pred == 1) & (tgt == 0)).sum().item())
    fn = int(((pred == 0) & (tgt == 1)).sum().item())
    tn = int(((pred == 0) & (tgt == 0)).sum().item())
    ignored = int((~valid).sum().item())
    return tp, fp, fn, tn, ignored


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    eps = 1e-12
    iou_1 = tp / max(tp + fp + fn, eps)
    iou_0 = tn / max(tn + fp + fn, eps)
    precision_1 = tp / max(tp + fp, eps)
    recall_1 = tp / max(tp + fn, eps)
    f1_1 = 2 * precision_1 * recall_1 / max(precision_1 + recall_1, eps)
    pixel_accuracy = (tp + tn) / max(tp + fp + fn + tn, eps)
    class_accuracy_0 = tn / max(tn + fp, eps)
    return {
        "IoU_1": iou_1,
        "IoU_0": iou_0,
        "mIoU": 0.5 * (iou_0 + iou_1),
        "Precision_1": precision_1,
        "Recall_1": recall_1,
        "F1_1": f1_1,
        "Pixel_Accuracy": pixel_accuracy,
        "Class_Accuracy_0": class_accuracy_0,
        "Class_Accuracy_1": recall_1,
        "Specificity": class_accuracy_0,
        "FPR": fp / max(fp + tn, eps),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def load_metadata(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "key" in fieldnames:
            key_column = "key"
        elif "sample_id" in fieldnames:
            key_column = "sample_id"
        else:
            raise RuntimeError(
                f"Metadata CSV {path} must contain either a 'key' or 'sample_id' column; "
                f"found {fieldnames}."
            )

        indexed = {}
        for row_number, row in enumerate(reader, start=2):
            key = (row.get(key_column) or "").strip()
            if not key:
                raise RuntimeError(
                    f"Metadata CSV {path} has an empty {key_column!r} at row {row_number}."
                )
            if key in indexed:
                raise RuntimeError(f"Metadata CSV {path} has duplicate key {key!r}.")
            indexed[key] = row
        return indexed


def safe_float(value):
    if value in (None, ""):
        return ""
    try:
        return float(value)
    except ValueError:
        return ""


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


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], field: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field, ""))].append(row)
    out = []
    for level, group_rows in sorted(groups.items(), key=lambda item: item[0]):
        tp = sum(int(r["tp"]) for r in group_rows)
        fp = sum(int(r["fp"]) for r in group_rows)
        fn = sum(int(r["fn"]) for r in group_rows)
        tn = sum(int(r["tn"]) for r in group_rows)
        metrics = metrics_from_counts(tp, fp, fn, tn)
        out.append(
            {
                "group": field,
                "level": level,
                "n_chips": len(group_rows),
                **metrics,
            }
        )
    return out


def infer_logits(task, batch, device):
    image = batch["image"]
    rest = {k: v for k, v in batch.items() if k not in {"image", "mask", "filename"}}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if hasattr(task, "handle_full_or_tiled_inference"):
            output = task.handle_full_or_tiled_inference(
                image,
                getattr(task, "tiled_inference_on_testing", False),
                **rest,
            )
        else:
            output = task.model(image, **rest)
    return output


def class_one_probability(model_output, target_size):
    if torch.is_tensor(model_output):
        logits = model_output
    elif hasattr(model_output, "output"):
        logits = model_output.output
    elif isinstance(model_output, dict) and "output" in model_output:
        logits = model_output["output"]
    else:
        raise TypeError(f"Cannot extract logits from {type(model_output)!r}")
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise RuntimeError(f"Expected binary logits [B,2,H,W], got {tuple(logits.shape)}")
    if logits.shape[-2:] != target_size:
        logits = F.interpolate(logits.float(), size=target_size, mode="bilinear", align_corners=False)
    return torch.softmax(logits.float(), dim=1)[:, 1]


def update_probability_histograms(probability, target, ignore_index, positive_hist, negative_hist):
    probability = probability.detach().float().reshape(-1)
    target = target.detach().long().reshape(-1)
    valid = torch.ones_like(target, dtype=torch.bool)
    if ignore_index is not None:
        valid &= target != ignore_index
    probability = probability[valid].clamp_(0.0, 1.0)
    target = target[valid]
    bins = positive_hist.numel()
    indices = torch.clamp((probability * (bins - 1)).long(), 0, bins - 1)
    positive_hist += torch.bincount(indices[target == 1].cpu(), minlength=bins)
    negative_hist += torch.bincount(indices[target == 0].cpu(), minlength=bins)


def probability_metrics(positive_hist, negative_hist):
    pos = positive_hist.double().flip(0)
    neg = negative_hist.double().flip(0)
    tp = torch.cumsum(pos, dim=0)
    fp = torch.cumsum(neg, dim=0)
    total_pos = max(float(pos.sum().item()), 1.0)
    fn = total_pos - tp
    precision = tp / torch.clamp(tp + fp, min=1.0)
    recall = tp / total_pos
    previous_recall = torch.cat([torch.zeros(1, dtype=recall.dtype), recall[:-1]])
    average_precision = torch.sum((recall - previous_recall) * precision)
    iou = tp / torch.clamp(tp + fp + fn, min=1.0)
    best_index = int(torch.argmax(iou).item())
    bins = positive_hist.numel()
    best_bin = bins - 1 - best_index
    return {
        "PR_AUC_approx": float(average_precision.item()),
        "optimal_threshold_IoU_1": best_bin / float(bins - 1),
        "optimal_threshold_IoU_1_value": float(iou[best_index].item()),
        "probability_bins": bins,
    }


def evaluate(args: argparse.Namespace) -> None:
    add_module_paths(args.module_path)
    add_module_paths([str(Path(args.config).resolve().parent)])

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.dataset_label.strip()).strip("_")
    if not dataset_slug:
        raise ValueError("--dataset-label must contain at least one filename-safe character")
    safe_model_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model_label).strip("_")
    output_stem = safe_model_label
    if output_stem != dataset_slug and not output_stem.endswith(f"_{dataset_slug}"):
        output_stem = f"{output_stem}_{dataset_slug}"
    original_checkpoint = Path(args.checkpoint).resolve()
    checkpoint = sanitize_checkpoint_for_inference(original_checkpoint, output_dir, args.model_label)

    configured_path = Path(args.config).resolve()
    runtime_config = runtime_inference_config(configured_path, output_dir)
    inference_model = load_inference_model(runtime_config, checkpoint)
    if checkpoint != original_checkpoint:
        checkpoint.unlink(missing_ok=True)
        try:
            checkpoint.parent.rmdir()
        except OSError:
            pass
    task = inference_model.model
    ignore_index = task.hparams.get("ignore_index", -1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = task.to(device)
    task.eval()

    datamodule = inference_model.datamodule
    if hasattr(datamodule, "batch_size"):
        datamodule.batch_size = 1
    if hasattr(datamodule, "num_workers"):
        datamodule.num_workers = args.num_workers
    if args.data_dir:
        data_dir = str(Path(args.data_dir).resolve())
        updated = False
        # TerraTorch's GenericNonGeoSegmentationDataModule stores the
        # constructor argument ``test_data_root`` as ``test_root``. Custom
        # Paper 1 modules retain either ``data_dir`` or ``test_data_root``.
        for attribute in ("data_dir", "test_data_root", "test_root"):
            if hasattr(datamodule, attribute):
                setattr(datamodule, attribute, data_dir)
                updated = True
        if not updated:
            raise AttributeError(
                f"Cannot override the evaluation data root for {type(datamodule).__name__}"
            )
    if args.split_txt:
        split_txt = str(Path(args.split_txt).resolve())
        updated = False
        for attribute in ("test_txt", "test_split"):
            if hasattr(datamodule, attribute):
                setattr(datamodule, attribute, split_txt)
                updated = True
        if not updated:
            raise AttributeError(
                f"Cannot override the evaluation split for {type(datamodule).__name__}"
            )
    datamodule.setup("test")
    dataset = datamodule.test_dataset
    validate_dataset_keys(dataset, args.split_txt)
    loader = datamodule.test_dataloader()
    test_batch_transform, test_batch_transform_name = resolve_test_batch_transform(datamodule)
    print(
        "Test-time batch transform: "
        f"{type(datamodule).__name__}.{test_batch_transform_name}"
    )

    metadata = load_metadata(Path(args.metadata_csv).resolve() if args.metadata_csv else None)
    prediction_output_dir = (
        Path(args.prediction_output_dir).resolve() if args.prediction_output_dir else None
    )
    rows: list[dict] = []
    positive_hist = torch.zeros(args.probability_bins, dtype=torch.long)
    negative_hist = torch.zeros(args.probability_bins, dtype=torch.long)

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = move_to_device(batch, device)
            if test_batch_transform is not None:
                batch = test_batch_transform(batch)
            target = task.squeeze_ground_truth(batch["mask"]).long()
            model_output = infer_logits(task, batch, device)
            probability = class_one_probability(model_output, target.shape[-2:])
            update_probability_histograms(
                probability, target, ignore_index, positive_hist, negative_hist
            )
            prediction = (probability >= args.threshold).long()

            key = sample_key(dataset, batch_idx)
            if prediction_output_dir is not None:
                save_prediction_bundle(
                    prediction_output_dir, key, probability, prediction, target
                )
            tp, fp, fn, tn, ignored = counts_from_prediction(prediction, target, ignore_index)
            metrics = metrics_from_counts(tp, fp, fn, tn)
            meta = metadata.get(key, {})
            event_id = key.split("_", 1)[0] if key.startswith("EMSR") else key
            mgrs = str(meta.get("mgrs_tile", ""))
            if not mgrs and key.startswith("EMSR") and len(key.split("_")) > 2:
                mgrs = key.split("_")[2]
            row = {
                "model_label": args.model_label,
                "key": key,
                "event_id": event_id,
                "mgrs_tile": mgrs,
                "center_lat": safe_float(meta.get("center_lat")),
                "center_lon": safe_float(meta.get("center_lon")),
                "t_year": meta.get("t_year", ""),
                "t_doy": meta.get("t_doy", ""),
                "date_source": meta.get("date_source", ""),
                "ignored": ignored,
                **metrics,
            }
            rows.append(row)
            if (batch_idx + 1) % 50 == 0:
                print(f"Evaluated {batch_idx + 1} {args.dataset_label} chips for {args.model_label}...")

    tp = sum(int(r["tp"]) for r in rows)
    fp = sum(int(r["fp"]) for r in rows)
    fn = sum(int(r["fn"]) for r in rows)
    tn = sum(int(r["tn"]) for r in rows)
    aggregate = metrics_from_counts(tp, fp, fn, tn)
    probability_summary = probability_metrics(positive_hist, negative_hist)
    aggregate.update(probability_summary)
    aggregate["threshold"] = args.threshold
    aggregate["n_chips"] = len(rows)
    aggregate["ignored"] = sum(int(r["ignored"]) for r in rows)

    per_chip_csv = output_dir / f"{output_stem}_per_chip.csv"
    summary_csv = output_dir / f"{output_stem}_group_summary.csv"
    summary_json = output_dir / f"{output_stem}_summary.json"

    per_chip_fields = [
        "model_label",
        "key",
        "event_id",
        "mgrs_tile",
        "center_lat",
        "center_lon",
        "t_year",
        "t_doy",
        "date_source",
        "IoU_1",
        "IoU_0",
        "mIoU",
        "Precision_1",
        "Recall_1",
        "F1_1",
        "Pixel_Accuracy",
        "Class_Accuracy_0",
        "Class_Accuracy_1",
        "Specificity",
        "FPR",
        "tp",
        "fp",
        "fn",
        "tn",
        "ignored",
    ]
    write_csv(per_chip_csv, rows, per_chip_fields)

    group_rows = []
    for field in ("event_id", "mgrs_tile", "t_year", "date_source"):
        group_rows.extend(summarize(rows, field))
    group_fields = [
        "group",
        "level",
        "n_chips",
        "IoU_1",
        "IoU_0",
        "mIoU",
        "Precision_1",
        "Recall_1",
        "F1_1",
        "Pixel_Accuracy",
        "Class_Accuracy_0",
        "Class_Accuracy_1",
        "Specificity",
        "FPR",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    write_csv(summary_csv, group_rows, group_fields)

    summary = {
        "model_label": args.model_label,
        "dataset_label": args.dataset_label,
        "config": str(Path(args.config).resolve()),
        "runtime_config": str(runtime_config),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "metadata_csv": str(Path(args.metadata_csv).resolve()) if args.metadata_csv else "",
        "data_dir": str(Path(args.data_dir).resolve()) if args.data_dir else "",
        "split_txt": str(Path(args.split_txt).resolve()) if args.split_txt else "",
        "prediction_output_dir": (
            str(prediction_output_dir) if prediction_output_dir is not None else ""
        ),
        "datamodule_class": type(datamodule).__name__,
        "test_batch_transform": test_batch_transform_name,
        "ignore_index": tensor_to_python(ignore_index) if torch.is_tensor(ignore_index) else ignore_index,
        "metrics_micro": aggregate,
        "per_chip_csv": str(per_chip_csv),
        "group_summary_csv": str(summary_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print("")
    print(f"{args.dataset_label} metrics for {args.model_label}")
    print("-" * 72)
    print(f"n_chips={len(rows)}")
    print(f"IoU_1={aggregate['IoU_1']:.10f}")
    print(f"mIoU={aggregate['mIoU']:.10f}")
    print(f"F1_1={aggregate['F1_1']:.10f}")
    print(f"Precision_1={aggregate['Precision_1']:.10f}")
    print(f"Recall_1={aggregate['Recall_1']:.10f}")
    print(f"Specificity={aggregate['Specificity']:.10f}")
    print(f"FPR={aggregate['FPR']:.10f}")
    print(f"PR_AUC_approx={aggregate['PR_AUC_approx']:.10f}")
    print(f"threshold={aggregate['threshold']:.6f}")
    print(f"optimal_threshold_IoU_1={aggregate['optimal_threshold_IoU_1']:.6f}")
    print(f"Saved per-chip CSV: {per_chip_csv}")
    print(f"Saved summary JSON: {summary_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--dataset-label", default="impactmesh")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-csv", default="")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--split-txt", default="")
    parser.add_argument("--module-path", action="append", default=[])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--probability-bins", type=int, default=1001)
    parser.add_argument("--prediction-output-dir", default="")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
