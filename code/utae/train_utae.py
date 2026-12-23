#!/usr/bin/env python3
"""Train the final-protocol U-TAE temporal control for Paper 1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
import yaml
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch import nn
from torch.utils.data import DataLoader

from utae_data import VALID_FRAMES, make_dataset
from utae_model import UtaeSegmenter, parameter_count


def metric_values(counts: torch.Tensor) -> dict[str, float]:
    tp, fp, fn, tn = (float(value) for value in counts.detach().cpu().tolist())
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
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def update_counts(counts: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor) -> None:
    prediction = prediction.detach().long()
    target = target.detach().long()
    valid = target != -1
    counts[0] += ((prediction == 1) & (target == 1) & valid).sum()
    counts[1] += ((prediction == 1) & (target == 0) & valid).sum()
    counts[2] += ((prediction == 0) & (target == 1) & valid).sum()
    counts[3] += ((prediction == 0) & (target == 0) & valid).sum()


class UtaeDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        train_txt: str,
        val_txt: str,
        test_txt: str,
        frame_order: list[str],
        physical_mode: str,
        batch_size: int,
        num_workers: int,
        train_augment: bool,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.train_txt = train_txt
        self.val_txt = val_txt
        self.test_txt = test_txt
        self.frame_order = tuple(frame_order)
        self.physical_mode = physical_mode
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.train_augment = bool(train_augment)

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self.train_dataset = make_dataset(
                self.data_dir, self.train_txt, self.frame_order, self.physical_mode, self.train_augment
            )
            self.val_dataset = make_dataset(
                self.data_dir, self.val_txt, self.frame_order, self.physical_mode, False
            )
        if stage in (None, "test"):
            self.test_dataset = make_dataset(
                self.data_dir, self.test_txt, self.frame_order, self.physical_mode, False
            )

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, shuffle=False)


class UtaeSegmentationModule(L.LightningModule):
    def __init__(self, model_config: dict[str, Any], training_config: dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = UtaeSegmenter(**model_config)
        weights = torch.tensor(training_config["class_weights"], dtype=torch.float32)
        self.register_buffer("class_weights", weights, persistent=True)
        self.training_config = training_config
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights, ignore_index=-1)
        self.val_counts: torch.Tensor | None = None
        self.test_counts: torch.Tensor | None = None

    def forward(
        self,
        image: torch.Tensor,
        positions: torch.Tensor | None = None,
        physical: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(image=image, positions=positions, physical=physical)

    def _logits(self, batch: dict[str, Any]) -> torch.Tensor:
        output = self(batch["image"], batch.get("positions"), batch.get("physical"))
        target = batch["mask"]
        if output.shape[-2:] != target.shape[-2:]:
            output = F.interpolate(output, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return output

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        logits = self._logits(batch)
        loss = self.criterion(logits, batch["mask"].long())
        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=batch["image"].shape[0])
        return loss

    def on_validation_epoch_start(self) -> None:
        self.val_counts = torch.zeros(4, dtype=torch.long, device=self.device)

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        logits = self._logits(batch)
        loss = self.criterion(logits, batch["mask"].long())
        if self.val_counts is None:
            raise RuntimeError("Validation counts were not initialized.")
        update_counts(self.val_counts, logits.argmax(dim=1), batch["mask"])
        self.log("val/loss", loss, on_step=False, on_epoch=True, batch_size=batch["image"].shape[0])
        return loss

    def on_validation_epoch_end(self) -> None:
        if self.val_counts is None:
            return
        metrics = metric_values(self.val_counts)
        self.log("val/IoU_1", metrics["IoU_1"], prog_bar=True, on_epoch=True)
        self.log("val/mIoU", metrics["mIoU"], prog_bar=False, on_epoch=True)

    def on_test_epoch_start(self) -> None:
        self.test_counts = torch.zeros(4, dtype=torch.long, device=self.device)

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        logits = self._logits(batch)
        if self.test_counts is None:
            raise RuntimeError("Test counts were not initialized.")
        update_counts(self.test_counts, logits.argmax(dim=1), batch["mask"])

    def on_test_epoch_end(self) -> None:
        if self.test_counts is None:
            return
        metrics = metric_values(self.test_counts)
        for name in ("IoU_1", "mIoU", "Precision_1", "Recall_1", "F1_1"):
            self.log(f"test/{name}", metrics[name], on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=float(self.training_config["lr"]),
            weight_decay=float(self.training_config["weight_decay"]),
        )


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML config: {path}")
    return config


def validate_config(config: dict[str, Any]) -> None:
    data = config["data"]
    frames = tuple(data["frame_order"])
    if frames not in (("t",), ("t_minus", "t"), ("t", "t_plus"), VALID_FRAMES):
        raise ValueError(f"Unsupported chronological frame_order={frames}")
    if data.get("normalize_images") is not True or int(data.get("mask_size", -1)) != 512:
        raise ValueError("U-TAE requires published normalization and native 512-pixel labels.")
    physical_mode = data["physical_mode"]
    expected_channels = {"none": 0, "dnbr": 2, "full": 8}[physical_mode]
    if int(config["model"]["physical_channels"]) != expected_channels:
        raise ValueError("physical_channels does not match physical_mode.")


def build_datamodule(config: dict[str, Any], args: argparse.Namespace) -> UtaeDataModule:
    data = dict(config["data"])
    data.update(
        {
            "data_dir": args.data_dir or data["data_dir"],
            "train_txt": args.train_txt or data["train_txt"],
            "val_txt": args.val_txt or data["val_txt"],
            "test_txt": args.test_txt or data["test_txt"],
            "num_workers": args.num_workers if args.num_workers is not None else data["num_workers"],
        }
    )
    return UtaeDataModule(
        data_dir=data["data_dir"],
        train_txt=data["train_txt"],
        val_txt=data["val_txt"],
        test_txt=data["test_txt"],
        frame_order=data["frame_order"],
        physical_mode=data["physical_mode"],
        batch_size=data["batch_size"],
        num_workers=data["num_workers"],
        train_augment=data["train_augment"],
    )


def tensor_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved


def run_smoke(config: dict[str, Any], args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = {
        "single_t": (("t",), "none", 0),
        "pre_2t": (("t_minus", "t"), "none", 0),
        "post_2t": (("t", "t_plus"), "none", 0),
        "chronological_3t": (VALID_FRAMES, "none", 0),
        "chronological_3t_dnbr": (VALID_FRAMES, "dnbr", 2),
        "chronological_3t_full": (VALID_FRAMES, "full", 8),
    }
    data_root = args.data_dir or config["data"]["data_dir"]
    split = args.train_txt or config["data"]["train_txt"]
    report: dict[str, Any] = {"device": str(device), "variants": {}}
    for name, (frames, physical_mode, physical_channels) in variants.items():
        dataset = make_dataset(data_root, split, frames, physical_mode, False)
        batch = next(iter(DataLoader(dataset, batch_size=1, num_workers=0)))
        model_config = dict(config["model"])
        model_config["physical_channels"] = physical_channels
        module = UtaeSegmentationModule(model_config, config["training"]).to(device)
        module.train()
        batch = tensor_batch(batch, device)
        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = module._logits(batch)
            loss = module.criterion(logits, batch["mask"].long())
        loss.backward()
        optimizer.step()
        report["variants"][name] = {
            "image_shape": list(batch["image"].shape),
            "mask_shape": list(batch["mask"].shape),
            "physical_shape": list(batch["physical"].shape) if "physical" in batch else [],
            "logits_shape": list(logits.shape),
            "loss": float(loss.detach().cpu()),
            "trainable_parameters": parameter_count(module.model),
        }
        del batch, module, optimizer, logits, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output = Path(args.run_dir) / "smoke_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


def run_training(config: dict[str, Any], args: argparse.Namespace) -> None:
    validate_config(config)
    L.seed_everything(args.seed, workers=True)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    training_config = dict(config["training"])
    if args.lr is not None:
        training_config["lr"] = float(args.lr)
    datamodule = build_datamodule(config, args)
    module = UtaeSegmentationModule(dict(config["model"]), training_config)
    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="best-epoch={epoch:02d}",
        monitor="val/IoU_1",
        mode="max",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    early_stopping = EarlyStopping(
        monitor="val/IoU_1",
        mode="max",
        patience=int(training_config["early_stopping_patience"]),
        min_delta=float(training_config["early_stopping_min_delta"]),
        check_finite=True,
    )
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    precision = "bf16-mixed" if accelerator == "gpu" else "32-true"
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        precision=precision,
        max_epochs=int(training_config["max_epochs"]),
        accumulate_grad_batches=int(training_config["accumulate_grad_batches"]),
        gradient_clip_val=float(training_config["gradient_clip_val"]),
        log_every_n_steps=int(training_config["log_every_n_steps"]),
        num_sanity_val_steps=0,
        deterministic="warn",
        logger=CSVLogger(save_dir=run_dir, name="lightning_logs"),
        callbacks=[checkpoint, early_stopping],
        enable_progress_bar=False,
    )
    trainer.fit(module, datamodule=datamodule)
    best_checkpoint = checkpoint.best_model_path
    if not best_checkpoint:
        raise RuntimeError("No validation-selected U-TAE checkpoint was written.")
    summary: dict[str, Any] = {
        "seed": int(args.seed),
        "variant": args.variant,
        "config": str(Path(args.config).resolve()),
        "run_dir": str(run_dir),
        "best_checkpoint": str(Path(best_checkpoint).resolve()),
        "best_val_iou1": float(checkpoint.best_model_score.detach().cpu()),
        "model_parameters": parameter_count(module.model),
        "frame_order": list(config["data"]["frame_order"]),
        "physical_mode": config["data"]["physical_mode"],
        "lr": float(training_config["lr"]),
        "normalize_images": True,
        "mask_size": 512,
        "test_metrics": {},
    }
    if not args.skip_test:
        test_results = trainer.test(module, datamodule=datamodule, ckpt_path=best_checkpoint)
        summary["test_metrics"] = {key: float(value) for key, value in test_results[0].items()}
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", default="utae")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--train-txt", default="")
    parser.add_argument("--val-txt", default="")
    parser.add_argument("--test-txt", default="")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.smoke:
        run_smoke(config, args)
    else:
        run_training(config, args)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    main()
