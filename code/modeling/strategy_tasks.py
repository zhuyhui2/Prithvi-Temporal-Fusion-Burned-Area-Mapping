# -*- coding: utf-8 -*-

from __future__ import annotations

import re
import sys
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback
from torch import nn

import change_fuse_model  # noqa: F401  # Register custom model factories for TerraTorch CLI.
from terratorch.cli_tools import LightningInferenceModel
from terratorch.models.model import ModelOutput
from terratorch.tasks.segmentation_tasks import SemanticSegmentationTask
from terratorch.utils import remove_unexpected_prefix


class FreezeEncoderExceptLastKCallback(Callback):
    """Freeze the encoder except the final K transformer blocks and final normalization layers."""

    def __init__(self, last_k_blocks: int = 6, train_norms: bool = True, verbose: bool = True):
        super().__init__()
        self.last_k_blocks = int(last_k_blocks)
        self.train_norms = bool(train_norms)
        self.verbose = bool(verbose)

    @staticmethod
    def _set_trainable(module: nn.Module, trainable: bool):
        for param in module.parameters():
            param.requires_grad_(trainable)

    @staticmethod
    def _get_encoder(pl_module):
        model = getattr(pl_module, "model", None)
        encoder = getattr(model, "encoder", None)
        if encoder is None:
            raise AttributeError("Could not find pl_module.model.encoder.")
        return encoder

    @staticmethod
    def _find_transformer_blocks(encoder: nn.Module):
        for _, module in encoder.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                first = module[0]
                if hasattr(first, "attn") and hasattr(first, "mlp"):
                    return module
        raise AttributeError("Could not locate a transformer block ModuleList on the encoder.")

    def on_fit_start(self, trainer, pl_module):
        encoder = self._get_encoder(pl_module)
        self._set_trainable(encoder, False)

        blocks = self._find_transformer_blocks(encoder)
        if self.last_k_blocks <= 0:
            selected_blocks = []
        else:
            selected_blocks = blocks[-self.last_k_blocks :]
        for block in selected_blocks:
            self._set_trainable(block, True)

        if self.train_norms:
            for name, module in encoder.named_modules():
                if "norm" in name.lower():
                    self._set_trainable(module, True)

        if self.verbose:
            trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
            total = sum(p.numel() for p in pl_module.parameters())
            print(
                f"[LastK] Encoder frozen except last {self.last_k_blocks} blocks "
                f"(train_norms={self.train_norms}). Trainable params: {trainable:,}/{total:,}"
            )


class SingleTInitializedTargetResidualSegmentationTask(SemanticSegmentationTask):
    """Segmentation task that initializes a target-dominant 2T model from a single-T checkpoint.

    This intentionally loads only shape-compatible `model.*` parameters. The new
    change residual branch therefore keeps its zero/small initialization, while
    the target-frame encoder, decoder, and head inherit the fine-tuned single-T
    solution.
    """

    RESIDUAL_BRANCH_TOKENS = (
        "change_encoder",
        "change_project",
        "change_gate",
        "fusion_refine",
        "residual_gate",
        "change_logit_head",
        "adapter_gate",
        "adapter_refine",
        "scale_projects",
        "scale_gates",
        "scale_refines",
        "metadata_film",
    )
    DECODER_HEAD_TOKENS = (
        "decoder",
        "head",
    )

    def __init__(
        self,
        model_args: dict | None = None,
        model_factory: str | None = None,
        model: torch.nn.Module | None = None,
        loss: str | list[str] | dict[str, float] | None = "ce",
        aux_heads: list[Any] | None = None,
        aux_loss: dict[str, float] | None = None,
        class_weights: list[float] | None = None,
        ignore_index: int | None = None,
        lr: float = 0.00003,
        optimizer: str | None = None,
        optimizer_hparams: dict | None = None,
        scheduler: str | None = None,
        scheduler_hparams: dict | None = None,
        freeze_backbone: bool = False,
        freeze_decoder: bool = False,
        freeze_head: bool = False,
        plot_on_val: bool | int = 10,
        class_names: list[str] | None = None,
        tiled_inference_parameters: dict | None = None,
        test_dataloaders_names: list[str] | None = None,
        lr_overrides: dict[str, float] | None = None,
        output_on_inference: str | list[str] = "prediction",
        output_most_probable: bool = True,
        path_to_record_metrics: str | None = None,
        tiled_inference_on_testing: bool = False,
        tiled_inference_on_validation: bool = False,
        single_t_checkpoint: str | None = None,
        trainable_mode: str = "all",
        verbose_init: bool = True,
        verify_neutral_initialization: bool = True,
    ) -> None:
        self.single_t_checkpoint = single_t_checkpoint
        self.trainable_mode = str(trainable_mode)
        self.verbose_init = bool(verbose_init)
        self.verify_neutral_initialization = bool(verify_neutral_initialization)
        self._init_loaded = False
        self._initialization_equivalence_checked = False
        self.initialization_report: dict[str, Any] = {}
        super().__init__(
            model_args=model_args,
            model_factory=model_factory,
            model=model,
            loss=loss,
            aux_heads=aux_heads,
            aux_loss=aux_loss,
            class_weights=class_weights,
            ignore_index=ignore_index,
            lr=lr,
            optimizer=optimizer,
            optimizer_hparams=optimizer_hparams,
            scheduler=scheduler,
            scheduler_hparams=scheduler_hparams,
            freeze_backbone=freeze_backbone,
            freeze_decoder=freeze_decoder,
            freeze_head=freeze_head,
            plot_on_val=plot_on_val,
            class_names=class_names,
            tiled_inference_parameters=tiled_inference_parameters,
            test_dataloaders_names=test_dataloaders_names,
            lr_overrides=lr_overrides,
            output_on_inference=output_on_inference,
            output_most_probable=output_most_probable,
            path_to_record_metrics=path_to_record_metrics,
            tiled_inference_on_testing=tiled_inference_on_testing,
            tiled_inference_on_validation=tiled_inference_on_validation,
        )

    def configure_models(self) -> None:
        super().configure_models()
        self._load_initial_checkpoint()
        self._apply_trainable_mode()

    @staticmethod
    def _is_residual_branch(name: str) -> bool:
        return any(token in name for token in SingleTInitializedTargetResidualSegmentationTask.RESIDUAL_BRANCH_TOKENS)

    @staticmethod
    def _is_decoder_or_head(name: str) -> bool:
        return any(token in name for token in SingleTInitializedTargetResidualSegmentationTask.DECODER_HEAD_TOKENS)

    def _load_initial_checkpoint(self) -> None:
        if self._init_loaded or not self.single_t_checkpoint:
            return

        checkpoint_path = Path(self.single_t_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"single_t_checkpoint does not exist: {checkpoint_path}")

        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        source_state = checkpoint.get("state_dict", checkpoint)
        target_state = self.state_dict()
        loadable = {}
        skipped = []

        for key, value in source_state.items():
            if not key.startswith("model."):
                skipped.append(key)
                continue
            target_value = target_state.get(key)
            if target_value is None or tuple(target_value.shape) != tuple(value.shape):
                skipped.append(key)
                continue
            loadable[key] = value

        missing, unexpected = self.load_state_dict(loadable, strict=False)
        required_base_keys = {
            key
            for key in target_state
            if key.startswith("model.") and not self._is_residual_branch(key)
        }
        missing_required = sorted(required_base_keys - set(loadable))
        if missing_required:
            raise RuntimeError(
                "Initializer checkpoint did not cover the complete base model: "
                f"loaded={len(loadable)}, required_base={len(required_base_keys)}, "
                f"missing_required={len(missing_required)}; first="
                + ", ".join(missing_required[:8])
            )
        if not loadable:
            raise RuntimeError(f"Initializer checkpoint contained no loadable model tensors: {checkpoint_path}")
        reloaded_state = self.state_dict()
        unequal_required = [
            key
            for key in required_base_keys
            if not torch.equal(reloaded_state[key].detach().cpu(), source_state[key].detach().cpu())
        ]
        if unequal_required:
            raise RuntimeError(
                "Initializer tensors changed during loading; first="
                + ", ".join(sorted(unequal_required)[:8])
            )
        self._init_loaded = True
        self.initialization_report = {
            "checkpoint": str(checkpoint_path),
            "loaded_model_tensors": len(loadable),
            "required_base_tensors": len(required_base_keys),
            "missing_required_base_tensors": len(missing_required),
            "unequal_required_base_tensors": len(unequal_required),
            "skipped_source_tensors": len(skipped),
        }

        if self.verbose_init:
            print(
                f"[SingleTInit] Loaded {len(loadable)} matching model tensors from {checkpoint_path}. "
                f"Required base coverage={len(required_base_keys)}/{len(required_base_keys)}. "
                f"Skipped={len(skipped)}, missing_after_partial_load={len(missing)}, unexpected={len(unexpected)}"
            )
            if skipped:
                print("[SingleTInit] First skipped keys:", ", ".join(skipped[:8]))

    @staticmethod
    def _output_tensor(output: Any) -> torch.Tensor:
        if isinstance(output, ModelOutput):
            return output.output
        if hasattr(output, "output"):
            return output.output
        if torch.is_tensor(output):
            return output
        raise TypeError(f"Unsupported model output for initialization audit: {type(output)!r}")

    def on_train_batch_start(self, batch: dict[str, Any], batch_idx: int) -> None:
        """Verify that the newly added evidence branch is neutral before update 1."""

        parent_hook = getattr(super(), "on_train_batch_start", None)
        if callable(parent_hook):
            parent_hook(batch, batch_idx)
        if (
            self._initialization_equivalence_checked
            or not self._init_loaded
            or not self.single_t_checkpoint
        ):
            return
        if not self.verify_neutral_initialization:
            self._initialization_equivalence_checked = True
            self.initialization_report["first_batch_equivalence_skipped"] = True
            report_path = Path(self.trainer.default_root_dir) / "initialization_report.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(self.initialization_report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return
        change = batch.get("change")
        if not torch.is_tensor(change):
            raise RuntimeError("Initialized change-fusion run did not receive a change tensor")

        was_training = self.model.training
        self.model.eval()
        kwargs = {
            name: batch[name]
            for name in ("temporal_coords", "location_coords")
            if name in batch
        }
        with torch.no_grad():
            actual = self._output_tensor(
                self.model(batch["image"], change=change, **kwargs)
            ).detach()
            neutral = self._output_tensor(
                self.model(batch["image"], change=torch.zeros_like(change), **kwargs)
            ).detach()
        self.model.train(was_training)
        max_abs_difference = float((actual.float() - neutral.float()).abs().max().cpu())
        tolerance = 1e-6
        if not torch.allclose(actual.float(), neutral.float(), atol=tolerance, rtol=tolerance):
            raise RuntimeError(
                "Zero-start initialization equivalence failed: "
                f"max_abs_difference={max_abs_difference:.8g}, tolerance={tolerance}"
            )
        self._initialization_equivalence_checked = True
        self.initialization_report.update(
            {
                "first_batch_change_vs_zero_max_abs_difference": max_abs_difference,
                "first_batch_equivalence_tolerance": tolerance,
                "first_batch_equivalence_passed": True,
            }
        )
        report_path = Path(self.trainer.default_root_dir) / "initialization_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(self.initialization_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if self.verbose_init:
            print(
                "[SingleTInit] First-batch zero-start equivalence passed; "
                f"max_abs_difference={max_abs_difference:.8g}"
            )

    def _apply_trainable_mode(self) -> None:
        mode = self.trainable_mode.lower()
        if mode in ("all", "none", ""):
            trainable = sum(param.numel() for param in self.parameters() if param.requires_grad)
            total = sum(param.numel() for param in self.parameters())
            if self.verbose_init:
                print(f"[SingleTInit] trainable_mode={mode or 'all'}: {trainable:,}/{total:,} trainable params")
            return

        if mode not in ("residual_only", "residual_decoder_head", "freeze_encoder"):
            raise ValueError(
                "Unsupported trainable_mode="
                f"{self.trainable_mode!r}. Use all, residual_only, residual_decoder_head, or freeze_encoder."
            )

        for _, param in self.named_parameters():
            param.requires_grad_(False)

        for name, param in self.named_parameters():
            if mode == "residual_only":
                param.requires_grad_(self._is_residual_branch(name))
            elif mode == "residual_decoder_head":
                param.requires_grad_(self._is_residual_branch(name) or self._is_decoder_or_head(name))
            elif mode == "freeze_encoder":
                param.requires_grad_(not name.startswith("model.encoder"))

        trainable = sum(param.numel() for param in self.parameters() if param.requires_grad)
        total = sum(param.numel() for param in self.parameters())
        if self.verbose_init:
            print(f"[SingleTInit] trainable_mode={mode}: {trainable:,}/{total:,} trainable params")
            examples = [name for name, param in self.named_parameters() if param.requires_grad][:12]
            print("[SingleTInit] Trainable examples:", ", ".join(examples))


class CheckpointInitializedPhysicalChangeSegmentationTask(
    SingleTInitializedTargetResidualSegmentationTask
):
    """Initialize a matching temporal backbone before learning a change branch.

    The inherited ``single_t_checkpoint`` CLI field is retained for compatibility
    with the shared Slurm runner, but the checkpoint may be a plain chronological
    2T or 3T model. Shape-compatible backbone, neck, decoder, and head tensors are
    loaded; newly introduced physical-change modules keep their zero/small
    initialization.
    """


class EnsembleDistilledSingleTInitializedSegmentationTask(SingleTInitializedTargetResidualSegmentationTask):
    """Single-T initialized 2T student trained with CE plus frozen ensemble-teacher KL."""

    def __init__(
        self,
        *args,
        teacher_config_a: str | None = None,
        teacher_checkpoint_a: str | None = None,
        teacher_config_b: str | None = None,
        teacher_checkpoint_b: str | None = None,
        teacher_alpha_a: float = 0.5,
        teacher_input_a: str = "target",
        teacher_input_b: str = "full",
        distill_weight: float = 0.3,
        distill_temperature: float = 2.0,
        **kwargs,
    ) -> None:
        self.teacher_config_a = teacher_config_a
        self.teacher_checkpoint_a = teacher_checkpoint_a
        self.teacher_config_b = teacher_config_b
        self.teacher_checkpoint_b = teacher_checkpoint_b
        self.teacher_alpha_a = float(teacher_alpha_a)
        self.teacher_input_a = str(teacher_input_a)
        self.teacher_input_b = str(teacher_input_b)
        self.distill_weight = float(distill_weight)
        self.distill_temperature = float(distill_temperature)
        self._teacher_store = {}
        self._teachers_loaded = False
        super().__init__(*args, **kwargs)

    @staticmethod
    def _drop_teacher_checkpoint_keys(checkpoint: dict[str, Any]) -> int:
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            return 0

        teacher_prefixes = ("_teacher_a.", "_teacher_b.", "_teacher_store.")
        dropped = 0
        for key in list(state_dict):
            if key.startswith(teacher_prefixes):
                state_dict.pop(key)
                dropped += 1
        return dropped

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        dropped = self._drop_teacher_checkpoint_keys(checkpoint)
        if dropped:
            print(f"[DistillTeacher] Dropped {dropped} teacher tensors before saving student checkpoint.")

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        dropped = self._drop_teacher_checkpoint_keys(checkpoint)
        if dropped:
            print(f"[DistillTeacher] Dropped {dropped} teacher tensors while loading student checkpoint.")

    @staticmethod
    def _checkpoint_model_state(checkpoint_path: Path):
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        weights = checkpoint.get("state_dict", checkpoint)
        weights = remove_unexpected_prefix(weights)
        model_weights = {}
        skipped = []
        for key, value in weights.items():
            parts = key.split(".")
            if parts[0] == "model":
                model_weights[".".join(parts[1:])] = value
            else:
                skipped.append(key)
        return model_weights, skipped

    @classmethod
    def _load_teacher(cls, config_path: str, checkpoint_path: str):
        config = Path(config_path)
        checkpoint = Path(checkpoint_path)
        if not config.exists():
            raise FileNotFoundError(f"Teacher config not found: {config}")
        if not checkpoint.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint}")

        config_parent = str(config.parent)
        if config_parent not in sys.path:
            sys.path.insert(0, config_parent)

        original_argv = sys.argv[:]
        try:
            sys.argv = [sys.argv[0]]
            inference_model = LightningInferenceModel.from_config(str(config), None)
        finally:
            sys.argv = original_argv

        task = inference_model.model
        model_weights, skipped = cls._checkpoint_model_state(checkpoint)
        missing, unexpected = task.model.load_state_dict(model_weights, strict=False)
        print(
            f"[DistillTeacher] Loaded teacher from {checkpoint}; "
            f"model_tensors={len(model_weights)}, skipped={len(skipped)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
        task.eval()
        for param in task.parameters():
            param.requires_grad_(False)
        return task

    def _ensure_teachers(self):
        if self._teachers_loaded:
            return
        required = {
            "teacher_config_a": self.teacher_config_a,
            "teacher_checkpoint_a": self.teacher_checkpoint_a,
            "teacher_config_b": self.teacher_config_b,
            "teacher_checkpoint_b": self.teacher_checkpoint_b,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(f"Missing distillation teacher settings: {missing}")

        self._teacher_store["a"] = self._load_teacher(self.teacher_config_a, self.teacher_checkpoint_a).to(self.device)
        self._teacher_store["b"] = self._load_teacher(self.teacher_config_b, self.teacher_checkpoint_b).to(self.device)
        self._teachers_loaded = True

    @staticmethod
    def _target_frame(x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[2] < 2:
            raise RuntimeError("Distillation expects [B, C, T, H, W] input with T ordered as [T-1, T].")
        return x[:, :, 1:2]

    @classmethod
    def _teacher_input(cls, x: torch.Tensor, mode: str) -> torch.Tensor:
        mode = str(mode).lower()
        if mode in ("target", "single_t", "t"):
            return cls._target_frame(x)
        if mode in ("full", "temporal", "2t"):
            return x
        raise ValueError(f"Unsupported teacher input mode {mode!r}; use target or full.")

    def _teacher_soft_target(self, x: torch.Tensor):
        self._ensure_teachers()
        temperature = self.distill_temperature
        with torch.no_grad():
            teacher_a_logits = self._teacher_store["a"](self._teacher_input(x, self.teacher_input_a)).output
            teacher_b_logits = self._teacher_store["b"](self._teacher_input(x, self.teacher_input_b)).output
            if teacher_a_logits.shape[-2:] != teacher_b_logits.shape[-2:]:
                teacher_a_logits = F.interpolate(teacher_a_logits, size=teacher_b_logits.shape[-2:], mode="bilinear")
            prob_a = F.softmax(teacher_a_logits / temperature, dim=1)
            prob_b = F.softmax(teacher_b_logits / temperature, dim=1)
            return self.teacher_alpha_a * prob_a + (1.0 - self.teacher_alpha_a) * prob_b

    def training_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> torch.Tensor:
        x = batch["image"]
        y = self.squeeze_ground_truth(batch["mask"])
        other_keys = batch.keys() - {"image", "mask", "filename"}
        rest = {k: batch[k] for k in other_keys}

        model_output: ModelOutput = self(x, **rest)
        loss = self.train_loss_handler.compute_loss(model_output, y, self.criterion, self.aux_loss)

        teacher_prob = self._teacher_soft_target(x)
        student_logits = model_output.output
        if teacher_prob.shape[-2:] != student_logits.shape[-2:]:
            teacher_prob = F.interpolate(teacher_prob, size=student_logits.shape[-2:], mode="bilinear")

        valid = y != self.hparams["ignore_index"] if self.hparams["ignore_index"] is not None else torch.ones_like(y, dtype=torch.bool)
        log_prob = F.log_softmax(student_logits / self.distill_temperature, dim=1)
        kl_map = F.kl_div(log_prob, teacher_prob, reduction="none").sum(dim=1)
        distill_loss = kl_map[valid].mean() * (self.distill_temperature**2)
        total_loss = loss["loss"] + self.distill_weight * distill_loss

        self.train_loss_handler.log_loss(self.log, loss_dict=loss, batch_size=y.shape[0])
        self.log("train/distill_kl", distill_loss, batch_size=y.shape[0], prog_bar=False)
        self.log("train/total_loss", total_loss, batch_size=y.shape[0], prog_bar=True)

        y_hat_hard = model_output.output.argmax(dim=1)
        self.train_metrics.update(y_hat_hard, y)
        return total_loss


class LayerDecaySemanticSegmentationTask(SemanticSegmentationTask):
    """SemanticSegmentationTask with ViT-style layer-wise learning-rate decay for the encoder."""

    def __init__(
        self,
        model_args: dict | None = None,
        model_factory: str | None = None,
        model: torch.nn.Module | None = None,
        loss: str | list[str] | dict[str, float] | None = "ce",
        aux_heads: list[Any] | None = None,
        aux_loss: dict[str, float] | None = None,
        class_weights: list[float] | None = None,
        ignore_index: int | None = None,
        lr: float = 0.00003,
        optimizer: str | None = None,
        optimizer_hparams: dict | None = None,
        scheduler: str | None = None,
        scheduler_hparams: dict | None = None,
        freeze_backbone: bool = False,
        freeze_decoder: bool = False,
        freeze_head: bool = False,
        plot_on_val: bool | int = 10,
        class_names: list[str] | None = None,
        tiled_inference_parameters: dict | None = None,
        test_dataloaders_names: list[str] | None = None,
        lr_overrides: dict[str, float] | None = None,
        output_on_inference: str | list[str] = "prediction",
        output_most_probable: bool = True,
        path_to_record_metrics: str | None = None,
        tiled_inference_on_testing: bool = False,
        tiled_inference_on_validation: bool = False,
        encoder_base_lr: float = 0.00003,
        non_encoder_lr: float = 0.00003,
        layer_decay: float = 0.8,
        encoder_nonblock_decay_power: int | None = None,
    ) -> None:
        self.encoder_base_lr = float(encoder_base_lr)
        self.non_encoder_lr = float(non_encoder_lr)
        self.layer_decay = float(layer_decay)
        self.encoder_nonblock_decay_power = encoder_nonblock_decay_power
        super().__init__(
            model_args=model_args,
            model_factory=model_factory,
            model=model,
            loss=loss,
            aux_heads=aux_heads,
            aux_loss=aux_loss,
            class_weights=class_weights,
            ignore_index=ignore_index,
            lr=lr,
            optimizer=optimizer,
            optimizer_hparams=optimizer_hparams,
            scheduler=scheduler,
            scheduler_hparams=scheduler_hparams,
            freeze_backbone=freeze_backbone,
            freeze_decoder=freeze_decoder,
            freeze_head=freeze_head,
            plot_on_val=plot_on_val,
            class_names=class_names,
            tiled_inference_parameters=tiled_inference_parameters,
            test_dataloaders_names=test_dataloaders_names,
            lr_overrides=lr_overrides,
            output_on_inference=output_on_inference,
            output_most_probable=output_most_probable,
            path_to_record_metrics=path_to_record_metrics,
            tiled_inference_on_testing=tiled_inference_on_testing,
            tiled_inference_on_validation=tiled_inference_on_validation,
        )

    @staticmethod
    def _encoder_block_index(name: str) -> int | None:
        match = re.search(r"\.encoder(?:\.[^.]+)*\.blocks\.(\d+)\.", name)
        if match is None:
            match = re.search(r"\.blocks\.(\d+)\.", name)
        return int(match.group(1)) if match is not None else None

    @staticmethod
    def _is_encoder_parameter(name: str) -> bool:
        return ".encoder." in name or name.startswith("model.encoder.")

    @staticmethod
    def _uses_weight_decay(name: str, param: torch.nn.Parameter) -> bool:
        lowered = name.lower()
        if param.ndim <= 1:
            return False
        return not any(token in lowered for token in ("bias", "norm", "bn"))

    def configure_optimizers(self):
        optimizer_hparams = dict(self.hparams.get("optimizer_hparams") or {})
        weight_decay = float(optimizer_hparams.pop("weight_decay", 0.05))
        betas = optimizer_hparams.pop("betas", (0.9, 0.999))
        eps = float(optimizer_hparams.pop("eps", 1e-8))

        named_params = [(name, param) for name, param in self.named_parameters() if param.requires_grad]
        block_indices = [idx for name, _ in named_params if (idx := self._encoder_block_index(name)) is not None]
        max_block = max(block_indices) if block_indices else 0
        nonblock_power = self.encoder_nonblock_decay_power
        if nonblock_power is None:
            nonblock_power = max_block + 1

        grouped = defaultdict(list)
        group_names = defaultdict(list)
        for name, param in named_params:
            if self._is_encoder_parameter(name):
                block_idx = self._encoder_block_index(name)
                if block_idx is None:
                    decay_power = nonblock_power
                else:
                    decay_power = max_block - block_idx
                lr = self.encoder_base_lr * (self.layer_decay**decay_power)
            else:
                lr = self.non_encoder_lr
            wd = weight_decay if self._uses_weight_decay(name, param) else 0.0
            key = (round(lr, 12), wd)
            grouped[key].append(param)
            if len(group_names[key]) < 3:
                group_names[key].append(name)

        param_groups = [
            {"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1]))
        ]

        print("[LayerDecay] optimizer parameter groups:")
        for group in param_groups:
            key = (round(group["lr"], 12), group["weight_decay"])
            n_params = sum(param.numel() for param in group["params"])
            examples = ", ".join(group_names[key])
            print(f"  lr={group['lr']:.8g}, wd={group['weight_decay']}: params={n_params:,}; e.g. {examples}")

        optimizer = torch.optim.AdamW(param_groups, betas=betas, eps=eps, **optimizer_hparams)
        if self.hparams.get("scheduler") is not None:
            raise ValueError("LayerDecaySemanticSegmentationTask currently expects scheduler: null.")
        return optimizer
