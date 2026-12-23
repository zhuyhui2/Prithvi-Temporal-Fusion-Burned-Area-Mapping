# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F
from torch import nn

from terratorch.models.encoder_decoder_factory import EncoderDecoderFactory
from terratorch.models.model import Model, ModelOutput
from terratorch.models.utils import center_crop, get_image_size, pad_images
from terratorch.registry import MODEL_FACTORY_REGISTRY


def freeze_module(module: nn.Module):
    for param in module.parameters():
        param.requires_grad_(False)


class ChangeFusePixelWiseModel(Model):
    """Late-fuse explicit spectral-change features with TerraTorch decoder features."""

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
    ):
        super().__init__()
        change_channels = int(change_channels)
        change_hidden_channels = int(change_hidden_channels)
        fusion_dropout = float(fusion_dropout)
        gate_init_bias = float(gate_init_bias)

        self.encoder = base_model.encoder
        self.decoder = base_model.decoder
        self.head = base_model.head
        self.neck = base_model.neck
        self.aux_heads = base_model.aux_heads
        self.rescale = base_model.rescale
        self.image_size_out = base_model.image_size_out
        self.patch_size = base_model.patch_size
        self.padding = base_model.padding

        decoder_channels = self.decoder.out_channels

        self.change_encoder = nn.Sequential(
            nn.Conv2d(change_channels, change_hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(change_hidden_channels),
            nn.GELU(),
            nn.Conv2d(change_hidden_channels, change_hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(change_hidden_channels),
            nn.GELU(),
        )
        self.change_project = nn.Sequential(
            nn.Conv2d(change_hidden_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )
        self.change_gate = nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1)
        nn.init.zeros_(self.change_gate.weight)
        nn.init.constant_(self.change_gate.bias, gate_init_bias)

        self.fusion_dropout = nn.Identity() if fusion_dropout == 0 else nn.Dropout2d(fusion_dropout)
        self.fusion_refine = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )

    def freeze_encoder(self):
        if hasattr(self.encoder, "freeze"):
            self.encoder.freeze()
        else:
            freeze_module(self.encoder)

    def freeze_decoder(self):
        freeze_module(self.decoder)
        freeze_module(self.change_encoder)
        freeze_module(self.change_project)
        freeze_module(self.change_gate)
        freeze_module(self.fusion_refine)

    def freeze_head(self):
        freeze_module(self.head)

    @staticmethod
    def _safe_index(numerator, denominator):
        valid = torch.abs(denominator) > 1e-6
        safe_denom = torch.where(valid, denominator, torch.ones_like(denominator))
        index = torch.where(valid, numerator / safe_denom, torch.zeros_like(numerator))
        return torch.nan_to_num(index, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _reflectance_for_indices(x):
        scale = 10000.0 if torch.max(torch.abs(x.detach())).item() > 2.0 else 1.0
        return x / scale

    @classmethod
    def _compute_change_from_image(cls, x):
        # x: [B, C, T, H, W], with T ordered as T-1, T.
        pre = cls._reflectance_for_indices(x[:, :, 0])
        post = cls._reflectance_for_indices(x[:, :, 1])

        red_pre, nir_pre, swir2_pre = pre[:, 2:3], pre[:, 3:4], pre[:, 5:6]
        red_post, nir_post, swir2_post = post[:, 2:3], post[:, 3:4], post[:, 5:6]

        nbr_pre = cls._safe_index(nir_pre - swir2_pre, nir_pre + swir2_pre)
        nbr_post = cls._safe_index(nir_post - swir2_post, nir_post + swir2_post)
        ndvi_pre = cls._safe_index(nir_pre - red_pre, nir_pre + red_pre)
        ndvi_post = cls._safe_index(nir_post - red_post, nir_post + red_post)

        d_nbr = (nbr_pre - nbr_post).clamp(-2.0, 2.0)
        d_nir = (nir_post - nir_pre).clamp(-1.0, 1.0)
        d_swir2 = (swir2_post - swir2_pre).clamp(-1.0, 1.0)
        d_ndvi = (ndvi_post - ndvi_pre).clamp(-2.0, 2.0)
        return torch.cat([d_nbr, d_nir, d_swir2, d_ndvi], dim=1)

    @staticmethod
    def _check_for_single_channel_and_squeeze(x):
        if x.shape[1] == 1:
            x = x.squeeze(1)
        return x

    def _encode_change(self, change, output_size):
        change_features = self.change_encoder(change)
        change_features = self.change_project(change_features)

        if change_features.shape[-2:] != output_size:
            change_features = F.interpolate(
                change_features,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )

        return change_features

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        """Run Prithvi on HLS bands and residual-gate explicit change features."""

        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x)

        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        gate = torch.sigmoid(self.change_gate(change_features))
        fused = decoder_output + self.fusion_dropout(gate * change_features)
        fused = self.fusion_refine(fused)
        mask = self.head(fused)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class MultiScaleChangeFusePixelWiseModel(ChangeFusePixelWiseModel):
    """Inject explicit change features into each decoder pyramid scale and the final decoder output."""

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        feature_channels=(768, 768, 768, 768),
    ):
        feature_channels = tuple(int(channels) for channels in feature_channels)
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )
        self.feature_channels = tuple(feature_channels)
        self.scale_projects = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(change_hidden_channels, channels, kernel_size=1),
                    nn.BatchNorm2d(channels),
                    nn.GELU(),
                )
                for channels in self.feature_channels
            ]
        )
        self.scale_gates = nn.ModuleList([nn.Conv2d(channels, channels, kernel_size=1) for channels in self.feature_channels])
        self.scale_refines = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.GELU(),
                )
                for channels in self.feature_channels
            ]
        )
        for gate in self.scale_gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, gate_init_bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.scale_projects)
        freeze_module(self.scale_gates)
        freeze_module(self.scale_refines)

    def _fuse_pyramid_features(self, features, change):
        if len(features) != len(self.feature_channels):
            raise RuntimeError(
                f"Expected {len(self.feature_channels)} pyramid features, got {len(features)}. "
                "Update feature_channels to match the selected neck outputs."
            )

        change_base = self.change_encoder(change)
        fused_features = []
        for feature, project, gate_layer, refine in zip(
            features,
            self.scale_projects,
            self.scale_gates,
            self.scale_refines,
            strict=True,
        ):
            change_at_scale = F.interpolate(
                change_base,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            change_at_scale = project(change_at_scale)
            gate = torch.sigmoid(gate_layer(change_at_scale))
            change_at_scale = self._match_feature_channels(change_at_scale, feature.shape[1])
            gate = self._match_feature_channels(gate, feature.shape[1])
            fused = feature + self.fusion_dropout(gate * change_at_scale)
            if fused.shape[1] == refine[0].in_channels:
                fused = refine(fused)
            fused_features.append(fused)
        return fused_features

    @staticmethod
    def _match_feature_channels(tensor, channels):
        current_channels = tensor.shape[1]
        if current_channels == channels:
            return tensor
        if current_channels > channels:
            return tensor[:, :channels]
        pad_shape = list(tensor.shape)
        pad_shape[1] = channels - current_channels
        padding = tensor.new_zeros(pad_shape)
        return torch.cat([tensor, padding], dim=1)

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        """Run Prithvi with multi-scale and late residual-gated change fusion."""

        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x)

        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)
        features = self._fuse_pyramid_features(features, change)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        gate = torch.sigmoid(self.change_gate(change_features))
        fused = decoder_output + self.fusion_dropout(gate * change_features)
        fused = self.fusion_refine(fused)
        mask = self.head(fused)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class DecoderAwareGateChangeFusePixelWiseModel(ChangeFusePixelWiseModel):
    """Use decoder context and change features jointly to gate the change residual."""

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )
        decoder_channels = self.decoder.out_channels
        self.context_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1),
        )
        nn.init.zeros_(self.context_gate[-1].weight)
        nn.init.constant_(self.context_gate[-1].bias, gate_init_bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.context_gate)

    def _fuse_decoder_output(self, decoder_output, change_features):
        gate_input = torch.cat([decoder_output, change_features], dim=1)
        gate = torch.sigmoid(self.context_gate(gate_input))
        fused = decoder_output + self.fusion_dropout(gate * change_features)
        return self.fusion_refine(fused)

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x)

        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        fused = self._fuse_decoder_output(decoder_output, change_features)
        mask = self.head(fused)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class DecoderAwareGateLogitChangeFusePixelWiseModel(DecoderAwareGateChangeFusePixelWiseModel):
    """Decoder-aware gated fusion plus a zero-initialized change residual logit head."""

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )
        decoder_channels = self.decoder.out_channels
        self.change_logit_head = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, 2, kernel_size=1),
        )
        nn.init.zeros_(self.change_logit_head[-1].weight)
        nn.init.zeros_(self.change_logit_head[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.change_logit_head)

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x)

        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        fused = self._fuse_decoder_output(decoder_output, change_features)
        mask = self.head(fused) + self.change_logit_head(change_features)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TargetAwareChangeFusePixelWiseModel(ChangeFusePixelWiseModel):
    """Fuse explicit pre-to-target change features with target-frame spectral context.

    The backbone still receives chronological [T-1, T] imagery. The extra target
    branch makes the segmentation objective explicit: T is the image whose burn
    scar mask is predicted, while the change branch supplies pre-to-target
    evidence such as dNBR.
    """

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        target_channels=7,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        target_gate_init_bias=-1.5,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )
        target_channels = int(target_channels)
        target_gate_init_bias = float(target_gate_init_bias)
        decoder_channels = self.decoder.out_channels

        self.target_encoder = nn.Sequential(
            nn.Conv2d(target_channels, change_hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(change_hidden_channels),
            nn.GELU(),
            nn.Conv2d(change_hidden_channels, change_hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(change_hidden_channels),
            nn.GELU(),
        )
        self.target_project = nn.Sequential(
            nn.Conv2d(change_hidden_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )
        self.context_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 3, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels * 2, kernel_size=1),
        )
        nn.init.zeros_(self.context_gate[-1].weight)
        with torch.no_grad():
            self.context_gate[-1].bias[:decoder_channels].fill_(gate_init_bias)
            self.context_gate[-1].bias[decoder_channels:].fill_(target_gate_init_bias)

        self.target_change_refine = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )
        self.change_logit_head = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, 2, kernel_size=1),
        )
        nn.init.zeros_(self.change_logit_head[-1].weight)
        nn.init.zeros_(self.change_logit_head[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.target_encoder)
        freeze_module(self.target_project)
        freeze_module(self.context_gate)
        freeze_module(self.target_change_refine)
        freeze_module(self.change_logit_head)

    @classmethod
    def _compute_target_context_from_image(cls, x):
        # x: [B, C, T, H, W], with T ordered as T-1, T.
        target = cls._reflectance_for_indices(x[:, :, 1])
        red, nir, swir1, swir2 = target[:, 2:3], target[:, 3:4], target[:, 4:5], target[:, 5:6]
        nbr = cls._safe_index(nir - swir2, nir + swir2).clamp(-1.0, 1.0)
        ndvi = cls._safe_index(nir - red, nir + red).clamp(-1.0, 1.0)
        ndmi = cls._safe_index(nir - swir1, nir + swir1).clamp(-1.0, 1.0)
        return torch.cat(
            [
                red.clamp(0.0, 1.5),
                nir.clamp(0.0, 1.5),
                swir1.clamp(0.0, 1.5),
                swir2.clamp(0.0, 1.5),
                nbr,
                ndvi,
                ndmi,
            ],
            dim=1,
        )

    def _encode_target_context(self, target_context, output_size):
        target_features = self.target_encoder(target_context)
        target_features = self.target_project(target_features)
        if target_features.shape[-2:] != output_size:
            target_features = F.interpolate(
                target_features,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return target_features

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)
        target_context = self._compute_target_context_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)
            target_context = pad_images(target_context, self.patch_size, self.padding)

        input_size = get_image_size(x)

        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        target_features = self._encode_target_context(target_context, decoder_output.shape[-2:])

        gate_input = torch.cat([decoder_output, change_features, target_features], dim=1)
        gates = torch.sigmoid(self.context_gate(gate_input))
        change_gate, target_gate = torch.chunk(gates, 2, dim=1)
        residual = change_gate * change_features + target_gate * target_features
        residual = self.fusion_dropout(residual)
        fused = self.target_change_refine(decoder_output + residual)
        mask = self.head(fused) + self.change_logit_head(change_features)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TargetDominantChangeResidualPixelWiseModel(ChangeFusePixelWiseModel):
    """Use T as the primary image and let pre-to-target change add a gated logit residual.

    The dataset still supplies chronological [T-1, T] imagery so explicit change
    features can be computed. Unlike the earlier target-aware model, the Prithvi
    backbone only sees the target frame. This keeps the model close to the strong
    single_t baseline and asks T-1 to help only through a zero-initialized residual
    branch.
    """

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )
        num_classes = int(num_classes)
        decoder_channels = self.decoder.out_channels
        self.change_residual_scale = float(change_residual_scale)

        self.residual_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, 1, kernel_size=1),
        )
        nn.init.zeros_(self.residual_gate[-1].weight)
        nn.init.constant_(self.residual_gate[-1].bias, gate_init_bias)

        self.change_logit_head = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(float(fusion_dropout)) if float(fusion_dropout) > 0 else nn.Identity(),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )
        nn.init.zeros_(self.change_logit_head[-1].weight)
        nn.init.zeros_(self.change_logit_head[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.residual_gate)
        freeze_module(self.change_logit_head)

    @staticmethod
    def _select_target_frame(x):
        if x.ndim != 5 or x.shape[2] < 2:
            raise RuntimeError(
                "TargetDominantChangeResidualPixelWiseModel expects image shape "
                "[B, C, T, H, W] with the target frame at temporal index 1."
            )
        return x[:, :, 1:2]

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)
        x_target = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_target = pad_images(x_target, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_target)

        features = self.encoder(x_target, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        base_mask = self.head(decoder_output)

        change_features = self._encode_change(change, decoder_output.shape[-2:])
        residual_gate = torch.sigmoid(self.residual_gate(torch.cat([decoder_output, change_features], dim=1)))
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = base_mask + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TemporalBackbonePhysicalChangeResidualPixelWiseModel(
    TargetDominantChangeResidualPixelWiseModel
):
    """Add physical-change evidence to a complete temporal backbone.

    Unlike the target-dominant model, the Prithvi encoder receives every image
    frame supplied by the dataset: chronological 2T or chronological 3T. The
    auxiliary change branch adds a gated logit residual whose final convolution
    is zero-initialized by the parent class. Loading a matching plain 2T/3T
    checkpoint therefore preserves its predictions exactly at initialization.
    """

    @staticmethod
    def _select_target_frame(x):
        if x.ndim != 5 or x.shape[2] not in (2, 3):
            raise RuntimeError(
                "TemporalBackbonePhysicalChangeResidualPixelWiseModel expects "
                "image shape [B, C, T, H, W] with T equal to 2 or 3."
            )
        return x

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        if change is None and x.ndim == 5 and x.shape[2] == 3:
            raise RuntimeError(
                "Chronological 3T physical-change fusion requires the dataset to "
                "supply concatenated pre and post change features."
            )
        return super().forward(x=x, change=change, **kwargs)


class TemporalBackboneDualBranchPhysicalChangeResidualPixelWiseModel(
    TargetDominantChangeResidualPixelWiseModel
):
    """Fuse pre- and post-event physical change through independent residual branches.

    ``change`` is ordered as ``[Cpre, Cpost]``.  Keeping separate encoders and
    gates lets the model learn asymmetric fire-onset and recovery evidence while
    the chronological 3T backbone remains the primary prediction path.  Both
    logit heads are zero-initialized, so a loaded plain-3T checkpoint is exactly
    reproduced before the first optimization step.
    """

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
    ):
        # The inherited branch is used for Cpre; change_channels is per branch.
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )
        self.change_channels_per_branch = int(change_channels)
        decoder_channels = self.decoder.out_channels

        self.post_change_encoder = nn.Sequential(
            nn.Conv2d(change_channels, change_hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(change_hidden_channels),
            nn.GELU(),
            nn.Conv2d(change_hidden_channels, change_hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(change_hidden_channels),
            nn.GELU(),
        )
        self.post_change_project = nn.Sequential(
            nn.Conv2d(change_hidden_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )
        self.post_residual_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, 1, kernel_size=1),
        )
        nn.init.zeros_(self.post_residual_gate[-1].weight)
        nn.init.constant_(self.post_residual_gate[-1].bias, gate_init_bias)
        self.post_change_logit_head = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(float(fusion_dropout)) if float(fusion_dropout) > 0 else nn.Identity(),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )
        nn.init.zeros_(self.post_change_logit_head[-1].weight)
        nn.init.zeros_(self.post_change_logit_head[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.post_change_encoder)
        freeze_module(self.post_change_project)
        freeze_module(self.post_residual_gate)
        freeze_module(self.post_change_logit_head)

    @staticmethod
    def _select_target_frame(x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise RuntimeError(
                "Dual-branch physical-change fusion expects chronological image "
                "shape [B, C, 3, H, W]."
            )
        return x

    def _encode_post_change(self, change, output_size):
        features = self.post_change_encoder(change)
        features = self.post_change_project(features)
        if features.shape[-2:] != output_size:
            features = F.interpolate(
                features,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return features

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        if change is None:
            raise RuntimeError(
                "Dual-branch 3T fusion requires concatenated pre- and post-change features."
            )
        expected_channels = 2 * self.change_channels_per_branch
        if change.ndim != 4 or change.shape[1] != expected_channels:
            raise RuntimeError(
                f"Expected change shape [B,{expected_channels},H,W] ordered as "
                f"[Cpre,Cpost], got {tuple(change.shape)}."
            )

        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)
        x_temporal = self._select_target_frame(x)
        pre_change, post_change = torch.split(
            change,
            self.change_channels_per_branch,
            dim=1,
        )

        if self.patch_size and self.padding is not None:
            x_temporal = pad_images(x_temporal, self.patch_size, self.padding)
            pre_change = pad_images(pre_change, self.patch_size, self.padding)
            post_change = pad_images(post_change, self.patch_size, self.padding)

        input_size = get_image_size(x_temporal)
        features = self.encoder(x_temporal, **kwargs)
        features = self.neck(features, image_size=input_size)
        decoder_output = self.decoder([feature.clone() for feature in features])
        base_mask = self.head(decoder_output)

        pre_features = self._encode_change(pre_change, decoder_output.shape[-2:])
        post_features = self._encode_post_change(post_change, decoder_output.shape[-2:])
        pre_gate = torch.sigmoid(
            self.residual_gate(torch.cat([decoder_output, pre_features], dim=1))
        )
        post_gate = torch.sigmoid(
            self.post_residual_gate(torch.cat([decoder_output, post_features], dim=1))
        )
        residual_logits = self.change_logit_head(pre_gate * pre_features)
        residual_logits = residual_logits + self.post_change_logit_head(post_gate * post_features)
        mask = base_mask + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")
        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([feature.clone() for feature in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output
        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TemporalBackbonePhysicalChangeAdapterPixelWiseModel(
    TargetDominantChangeResidualPixelWiseModel
):
    """Inject bidirectional physical change into complete temporal decoder features.

    The Prithvi encoder receives the complete chronological image sequence. A
    zero-initialized adapter injects explicit physical-change evidence into the
    decoder feature map before segmentation, while the existing zero-initialized
    logit residual remains available. The model therefore reproduces its plain
    temporal initializer exactly before optimization.
    """

    def __init__(
        self,
        base_model,
        change_channels=8,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )
        decoder_channels = self.decoder.out_channels
        self.adapter_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1),
        )
        nn.init.zeros_(self.adapter_gate[-1].weight)
        nn.init.constant_(self.adapter_gate[-1].bias, gate_init_bias)

        self.adapter_refine = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
            nn.Dropout2d(float(fusion_dropout)) if float(fusion_dropout) > 0 else nn.Identity(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1),
        )
        nn.init.zeros_(self.adapter_refine[-1].weight)
        nn.init.zeros_(self.adapter_refine[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.adapter_gate)
        freeze_module(self.adapter_refine)

    @staticmethod
    def _select_target_frame(x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise RuntimeError(
                "TemporalBackbonePhysicalChangeAdapterPixelWiseModel expects "
                "chronological image shape [B, C, 3, H, W]."
            )
        return x

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        if change is None:
            raise RuntimeError(
                "Chronological 3T physical-change adapter requires concatenated "
                "pre and post change features."
            )
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)
        x_temporal = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_temporal = pad_images(x_temporal, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_temporal)
        features = self.encoder(x_temporal, **kwargs)
        features = self.neck(features, image_size=input_size)
        decoder_output = self.decoder([feature.clone() for feature in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])

        adapter_gate = torch.sigmoid(
            self.adapter_gate(torch.cat([decoder_output, change_features], dim=1))
        )
        adapter_delta = self.adapter_refine(adapter_gate * change_features)
        adapted = decoder_output + adapter_delta

        residual_gate = torch.sigmoid(
            self.residual_gate(torch.cat([adapted, change_features], dim=1))
        )
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = self.head(adapted) + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")
        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)
        return ModelOutput(output=mask, auxiliary_heads={})


class TemporalBackboneMultiScalePhysicalChangePixelWiseModel(
    TargetDominantChangeResidualPixelWiseModel
):
    """Inject bidirectional physical change into every temporal neck scale.

    Each scale-specific change delta ends with a zero-initialized projection, so
    all pyramid features and final logits initially match the plain 3T model.
    """

    def __init__(
        self,
        base_model,
        change_channels=8,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
        num_feature_scales=4,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )
        self.num_feature_scales = int(num_feature_scales)
        self.scale_projects = nn.ModuleList()
        self.scale_gates = nn.ModuleList()
        for _ in range(self.num_feature_scales):
            self.scale_projects.append(
                nn.Sequential(
                    nn.Conv2d(
                        change_hidden_channels,
                        change_hidden_channels,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.BatchNorm2d(change_hidden_channels),
                    nn.GELU(),
                )
            )
            gate = nn.Sequential(
                nn.Conv2d(change_hidden_channels, change_hidden_channels, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(change_hidden_channels, 1, kernel_size=1),
            )
            nn.init.zeros_(gate[-1].weight)
            nn.init.zeros_(gate[-1].bias)
            self.scale_gates.append(gate)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.scale_projects)
        freeze_module(self.scale_gates)

    @staticmethod
    def _select_target_frame(x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise RuntimeError(
                "TemporalBackboneMultiScalePhysicalChangePixelWiseModel expects "
                "chronological image shape [B, C, 3, H, W]."
            )
        return x

    def _fuse_pyramid_features(self, features, change):
        if len(features) != self.num_feature_scales:
            raise RuntimeError(
                f"Expected {self.num_feature_scales} pyramid features, got {len(features)}."
            )
        change_base = self.change_encoder(change)
        fused = []
        for feature, project, gate_layer in zip(
            features,
            self.scale_projects,
            self.scale_gates,
            strict=True,
        ):
            change_at_scale = F.interpolate(
                change_base,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            change_at_scale = project(change_at_scale)
            scale = torch.tanh(gate_layer(change_at_scale))
            fused.append(feature + self.fusion_dropout(scale * feature))
        return fused

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        if change is None:
            raise RuntimeError(
                "Chronological 3T multi-scale physical-change fusion requires "
                "concatenated pre and post change features."
            )
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)
        x_temporal = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_temporal = pad_images(x_temporal, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_temporal)
        features = self.encoder(x_temporal, **kwargs)
        features = self.neck(features, image_size=input_size)
        features = self._fuse_pyramid_features(features, change)
        decoder_output = self.decoder([feature.clone() for feature in features])
        base_mask = self.head(decoder_output)

        change_features = self._encode_change(change, decoder_output.shape[-2:])
        residual_gate = torch.sigmoid(
            self.residual_gate(torch.cat([decoder_output, change_features], dim=1))
        )
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = base_mask + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")
        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)
        return ModelOutput(output=mask, auxiliary_heads={})


class TargetDominantTemporalAdapterPixelWiseModel(TargetDominantChangeResidualPixelWiseModel):
    """Target-frame backbone with a gated temporal adapter before the segmentation head.

    This is stronger than a logit-only residual: T still drives the Prithvi encoder,
    but pre-to-target change features can adapt decoder features before the head.
    The final adapter gate and residual logit head are initialized so the model
    starts very close to the fine-tuned single-T behavior.
    """

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )
        decoder_channels = self.decoder.out_channels
        self.adapter_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1),
        )
        nn.init.zeros_(self.adapter_gate[-1].weight)
        nn.init.constant_(self.adapter_gate[-1].bias, gate_init_bias)

        self.adapter_refine = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1),
        )
        nn.init.zeros_(self.adapter_refine[-1].weight)
        nn.init.zeros_(self.adapter_refine[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.adapter_gate)
        freeze_module(self.adapter_refine)

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)
        x_target = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_target = pad_images(x_target, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_target)

        features = self.encoder(x_target, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])

        adapter_gate = torch.sigmoid(self.adapter_gate(torch.cat([decoder_output, change_features], dim=1)))
        adapter_delta = self.adapter_refine(adapter_gate * change_features)
        adapted = decoder_output + self.fusion_dropout(adapter_delta)

        residual_gate = torch.sigmoid(self.residual_gate(torch.cat([adapted, change_features], dim=1)))
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = self.head(adapted) + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TargetDominantMultiScaleChangeResidualPixelWiseModel(TargetDominantChangeResidualPixelWiseModel):
    """Target-frame backbone with multi-scale pre-to-target change residuals.

    The Prithvi encoder still receives only the target frame. The pre-frame
    contributes through explicit change features injected into the neck pyramid
    before decoding, plus the final gated change logit residual.
    """

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
        feature_channels=(768, 768, 768, 768),
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )
        self.feature_channels = tuple(int(channels) for channels in feature_channels)
        self.scale_projects = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(change_hidden_channels, channels, kernel_size=1),
                    nn.BatchNorm2d(channels),
                    nn.GELU(),
                )
                for channels in self.feature_channels
            ]
        )
        self.scale_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels * 2, channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, kernel_size=1),
                )
                for channels in self.feature_channels
            ]
        )
        self.scale_refines = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, kernel_size=1),
                )
                for channels in self.feature_channels
            ]
        )
        for gate in self.scale_gates:
            nn.init.zeros_(gate[-1].weight)
            nn.init.constant_(gate[-1].bias, gate_init_bias)
        for refine in self.scale_refines:
            nn.init.zeros_(refine[-1].weight)
            nn.init.zeros_(refine[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.scale_projects)
        freeze_module(self.scale_gates)
        freeze_module(self.scale_refines)

    def _fuse_pyramid_features(self, features, change):
        if len(features) != len(self.feature_channels):
            raise RuntimeError(
                f"Expected {len(self.feature_channels)} pyramid features, got {len(features)}. "
                "Update feature_channels to match the selected neck outputs."
            )

        change_base = self.change_encoder(change)
        fused_features = []
        for feature, project, gate_layer, refine in zip(
            features,
            self.scale_projects,
            self.scale_gates,
            self.scale_refines,
            strict=True,
        ):
            change_at_scale = F.interpolate(
                change_base,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            change_at_scale = project(change_at_scale)
            gate_feature = self._match_feature_channels(feature, change_at_scale.shape[1])
            gate = torch.sigmoid(gate_layer(torch.cat([gate_feature, change_at_scale], dim=1)))
            change_at_scale = self._match_feature_channels(change_at_scale, feature.shape[1])
            gate = self._match_feature_channels(gate, feature.shape[1])
            change_delta = refine(gate * change_at_scale)
            fused = feature + self.fusion_dropout(change_delta)
            fused_features.append(fused)
        return fused_features

    @staticmethod
    def _match_feature_channels(tensor, channels):
        current_channels = tensor.shape[1]
        if current_channels == channels:
            return tensor
        if current_channels > channels:
            return tensor[:, :channels]
        pad_shape = list(tensor.shape)
        pad_shape[1] = channels - current_channels
        padding = tensor.new_zeros(pad_shape)
        return torch.cat([tensor, padding], dim=1)

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)
        x_target = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_target = pad_images(x_target, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_target)

        features = self.encoder(x_target, **kwargs)
        features = self.neck(features, image_size=input_size)
        features = self._fuse_pyramid_features(features, change)

        decoder_output = self.decoder([f.clone() for f in features])
        base_mask = self.head(decoder_output)

        change_features = self._encode_change(change, decoder_output.shape[-2:])
        residual_gate = torch.sigmoid(self.residual_gate(torch.cat([decoder_output, change_features], dim=1)))
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = base_mask + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TargetDominantMetadataHybridPixelWiseModel(TargetDominantMultiScaleChangeResidualPixelWiseModel):
    """Target-dominant TL model with multi-scale change, adapter, and metadata FiLM.

    The TL backbone still receives the target frame plus Prithvi time/location
    coordinates. This branch also uses those coordinates explicitly to modulate
    decoder and change features before the temporal adapter and residual logit
    head. The metadata modulation is zero-initialized so the model starts close
    to the single-T initialized residual model.
    """

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
        feature_channels=(768, 768, 768, 768),
        metadata_hidden_channels=128,
        metadata_film_scale=0.1,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
            feature_channels=feature_channels,
        )
        decoder_channels = self.decoder.out_channels
        metadata_hidden_channels = int(metadata_hidden_channels)
        self.metadata_film_scale = float(metadata_film_scale)

        self.metadata_film = nn.Sequential(
            nn.Linear(5, metadata_hidden_channels),
            nn.GELU(),
            nn.Linear(metadata_hidden_channels, decoder_channels * 4),
        )
        nn.init.zeros_(self.metadata_film[-1].weight)
        nn.init.zeros_(self.metadata_film[-1].bias)

        self.adapter_gate = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=1),
        )
        nn.init.zeros_(self.adapter_gate[-1].weight)
        nn.init.constant_(self.adapter_gate[-1].bias, gate_init_bias)

        self.adapter_refine = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.metadata_film)
        freeze_module(self.adapter_gate)
        freeze_module(self.adapter_refine)

    @staticmethod
    def _metadata_vector(kwargs, batch_size: int, device, dtype):
        temporal_coords = kwargs.get("temporal_coords")
        location_coords = kwargs.get("location_coords")

        zeros = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        year_norm = zeros
        doy_sin = zeros
        doy_cos = zeros
        lat_norm = zeros
        lon_norm = zeros

        if temporal_coords is not None:
            temporal_coords = temporal_coords.to(device=device, dtype=dtype)
            if temporal_coords.ndim == 2:
                temporal_coords = temporal_coords.unsqueeze(0)
            target_time = temporal_coords[:, -1, :]
            year_norm = ((target_time[:, 0:1] - 2020.0) / 10.0).clamp(-2.0, 2.0)
            doy = target_time[:, 1:2].clamp(1.0, 366.0)
            angle = 2.0 * torch.pi * (doy - 1.0) / 366.0
            doy_sin = torch.sin(angle)
            doy_cos = torch.cos(angle)

        if location_coords is not None:
            location_coords = location_coords.to(device=device, dtype=dtype)
            if location_coords.ndim == 1:
                location_coords = location_coords.unsqueeze(0)
            lat_norm = (location_coords[:, 0:1] / 90.0).clamp(-1.5, 1.5)
            lon_norm = (location_coords[:, 1:2] / 180.0).clamp(-1.5, 1.5)

        return torch.cat([year_norm, doy_sin, doy_cos, lat_norm, lon_norm], dim=1)

    def _apply_metadata_film(self, decoder_output, change_features, kwargs):
        batch_size, channels = decoder_output.shape[:2]
        metadata = self._metadata_vector(kwargs, batch_size, decoder_output.device, decoder_output.dtype)
        film = self.metadata_film(metadata).view(batch_size, 4, channels, 1, 1)
        dec_gamma, dec_beta, chg_gamma, chg_beta = film.unbind(dim=1)
        scale = self.metadata_film_scale
        decoder_output = decoder_output * (1.0 + scale * torch.tanh(dec_gamma)) + scale * dec_beta
        change_features = change_features * (1.0 + scale * torch.tanh(chg_gamma)) + scale * chg_beta
        return decoder_output, change_features

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)
        x_target = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_target = pad_images(x_target, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_target)

        features = self.encoder(x_target, **kwargs)
        features = self.neck(features, image_size=input_size)
        features = self._fuse_pyramid_features(features, change)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        decoder_output, change_features = self._apply_metadata_film(decoder_output, change_features, kwargs)

        adapter_gate = torch.sigmoid(self.adapter_gate(torch.cat([decoder_output, change_features], dim=1)))
        adapted = decoder_output + self.fusion_dropout(adapter_gate * change_features)
        adapted = self.adapter_refine(adapted)

        residual_gate = torch.sigmoid(self.residual_gate(torch.cat([adapted, change_features], dim=1)))
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = self.head(adapted) + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)

        aux_outputs = {}
        for name, decoder in self.aux_heads.items():
            aux_output = decoder([f.clone() for f in features])
            if self.rescale and aux_output.shape[-2:] != input_size:
                aux_output = F.interpolate(aux_output, size=input_size, mode="bilinear")
            aux_output = self._check_for_single_channel_and_squeeze(aux_output)
            aux_output = center_crop(aux_output, image_size_out)
            aux_outputs[name] = aux_output

        return ModelOutput(output=mask, auxiliary_heads=aux_outputs)


class TemporalBackboneMetadataHybridPixelWiseModel(
    TemporalBackbonePhysicalChangeAdapterPixelWiseModel
):
    """Zero-start metadata-conditioned change adapter on chronological TL 3T.

    The TL encoder receives every frame. FiLM conditions the decoder and change
    features on target-frame metadata before a zero-initialized adapter delta and
    logit residual. Loading a matching plain TL3 checkpoint therefore preserves
    its output exactly at initialization.
    """

    def __init__(
        self,
        base_model,
        change_channels=8,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_classes=2,
        metadata_hidden_channels=128,
        metadata_film_scale=0.1,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )
        decoder_channels = self.decoder.out_channels
        self.metadata_film_scale = float(metadata_film_scale)
        self.metadata_film = nn.Sequential(
            nn.Linear(5, int(metadata_hidden_channels)),
            nn.GELU(),
            nn.Linear(int(metadata_hidden_channels), decoder_channels * 4),
        )
        nn.init.zeros_(self.metadata_film[-1].weight)
        nn.init.zeros_(self.metadata_film[-1].bias)

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.metadata_film)

    @staticmethod
    def _select_target_frame(x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise RuntimeError(
                "TemporalBackboneMetadataHybridPixelWiseModel expects "
                "chronological image shape [B, C, 3, H, W]."
            )
        return x

    @staticmethod
    def _metadata_vector(kwargs, batch_size: int, device, dtype):
        temporal_coords = kwargs.get("temporal_coords")
        location_coords = kwargs.get("location_coords")

        zeros = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        year_norm = zeros
        doy_sin = zeros
        doy_cos = zeros
        lat_norm = zeros
        lon_norm = zeros

        if temporal_coords is not None:
            temporal_coords = temporal_coords.to(device=device, dtype=dtype)
            if temporal_coords.ndim == 2:
                temporal_coords = temporal_coords.unsqueeze(0)
            if temporal_coords.shape[1] != 3:
                raise RuntimeError(
                    "Temporal metadata must match chronological [T-1, T, T+1]."
                )
            target_time = temporal_coords[:, 1, :]
            year_norm = ((target_time[:, 0:1] - 2020.0) / 10.0).clamp(-2.0, 2.0)
            doy = target_time[:, 1:2].clamp(1.0, 366.0)
            angle = 2.0 * torch.pi * (doy - 1.0) / 366.0
            doy_sin = torch.sin(angle)
            doy_cos = torch.cos(angle)

        if location_coords is not None:
            location_coords = location_coords.to(device=device, dtype=dtype)
            if location_coords.ndim == 1:
                location_coords = location_coords.unsqueeze(0)
            lat_norm = (location_coords[:, 0:1] / 90.0).clamp(-1.5, 1.5)
            lon_norm = (location_coords[:, 1:2] / 180.0).clamp(-1.5, 1.5)

        return torch.cat([year_norm, doy_sin, doy_cos, lat_norm, lon_norm], dim=1)

    def _apply_metadata_film(self, decoder_output, change_features, kwargs):
        batch_size, channels = decoder_output.shape[:2]
        metadata = self._metadata_vector(
            kwargs,
            batch_size,
            decoder_output.device,
            decoder_output.dtype,
        )
        film = self.metadata_film(metadata).view(batch_size, 4, channels, 1, 1)
        dec_gamma, dec_beta, chg_gamma, chg_beta = film.unbind(dim=1)
        scale = self.metadata_film_scale
        decoder_output = decoder_output * (1.0 + scale * torch.tanh(dec_gamma)) + scale * dec_beta
        change_features = change_features * (1.0 + scale * torch.tanh(chg_gamma)) + scale * chg_beta
        return decoder_output, change_features

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        if change is None:
            raise RuntimeError(
                "Chronological TL 3T metadata hybrid requires concatenated "
                "pre-event and post-event physical-change features."
            )
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)
        x_temporal = self._select_target_frame(x)

        if self.patch_size and self.padding is not None:
            x_temporal = pad_images(x_temporal, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x_temporal)
        features = self.encoder(x_temporal, **kwargs)
        features = self.neck(features, image_size=input_size)
        decoder_output = self.decoder([feature.clone() for feature in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        decoder_output, change_features = self._apply_metadata_film(
            decoder_output,
            change_features,
            kwargs,
        )

        adapter_gate = torch.sigmoid(
            self.adapter_gate(torch.cat([decoder_output, change_features], dim=1))
        )
        adapter_delta = self.adapter_refine(adapter_gate * change_features)
        adapted = decoder_output + adapter_delta

        residual_gate = torch.sigmoid(
            self.residual_gate(torch.cat([adapted, change_features], dim=1))
        )
        residual_logits = self.change_logit_head(residual_gate * change_features)
        mask = self.head(adapted) + self.change_residual_scale * residual_logits

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")
        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)
        return ModelOutput(output=mask, auxiliary_heads={})


class NoGateChangeFusePixelWiseModel(ChangeFusePixelWiseModel):
    """Ablation that removes the learned sigmoid gate and keeps residual addition."""

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x)
        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        fused = decoder_output + self.fusion_dropout(change_features)
        fused = self.fusion_refine(fused)
        mask = self.head(fused)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)
        return ModelOutput(output=mask, auxiliary_heads={})


class ConcatChangeFusePixelWiseModel(ChangeFusePixelWiseModel):
    """Ablation that replaces residual gated fusion with direct concat/project fusion."""

    def __init__(
        self,
        base_model,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
    ):
        super().__init__(
            base_model=base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )
        decoder_channels = self.decoder.out_channels
        self.concat_project = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
            nn.Dropout2d(float(fusion_dropout)) if float(fusion_dropout) > 0 else nn.Identity(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
        )

    def freeze_decoder(self):
        super().freeze_decoder()
        freeze_module(self.concat_project)

    def forward(self, x: torch.Tensor, change: torch.Tensor | None = None, **kwargs) -> ModelOutput:
        image_size_out = self.image_size_out or kwargs.get("image_size", None) or get_image_size(x)

        if change is None:
            change = self._compute_change_from_image(x)

        if self.patch_size and self.padding is not None:
            x = pad_images(x, self.patch_size, self.padding)
            change = pad_images(change, self.patch_size, self.padding)

        input_size = get_image_size(x)
        features = self.encoder(x, **kwargs)
        features = self.neck(features, image_size=input_size)

        decoder_output = self.decoder([f.clone() for f in features])
        change_features = self._encode_change(change, decoder_output.shape[-2:])
        fused = self.concat_project(torch.cat([decoder_output, change_features], dim=1))
        mask = self.head(fused)

        if self.rescale and mask.shape[-2:] != input_size:
            mask = F.interpolate(mask, size=input_size, mode="bilinear")

        mask = self._check_for_single_channel_and_squeeze(mask)
        mask = center_crop(mask, image_size_out)
        return ModelOutput(output=mask, auxiliary_heads={})


@MODEL_FACTORY_REGISTRY.register
class ChangeFuseEncoderDecoderFactory:
    """Build a TerraTorch EncoderDecoder model and wrap it with change fusion."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("ChangeFuseEncoderDecoderFactory currently supports segmentation only.")

        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return ChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )


@MODEL_FACTORY_REGISTRY.register
class MultiScaleChangeFuseEncoderDecoderFactory:
    """Build ChangeFuse with pyramid-scale change injection plus late gated fusion."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        feature_channels=(768, 768, 768, 768),
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("MultiScaleChangeFuseEncoderDecoderFactory currently supports segmentation only.")

        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return MultiScaleChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            feature_channels=feature_channels,
        )


@MODEL_FACTORY_REGISTRY.register
class NoGateChangeFuseEncoderDecoderFactory:
    """Build ChangeFuse without the learned sigmoid gate."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("NoGateChangeFuseEncoderDecoderFactory currently supports segmentation only.")
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return NoGateChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )


@MODEL_FACTORY_REGISTRY.register
class ConcatChangeFuseEncoderDecoderFactory:
    """Build ChangeFuse with direct concat/project fusion instead of residual gated fusion."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("ConcatChangeFuseEncoderDecoderFactory currently supports segmentation only.")
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return ConcatChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )


@MODEL_FACTORY_REGISTRY.register
class DecoderAwareGateChangeFuseEncoderDecoderFactory:
    """Build ChangeFuse with a decoder-aware residual gate."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("DecoderAwareGateChangeFuseEncoderDecoderFactory currently supports segmentation only.")

        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return DecoderAwareGateChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )


@MODEL_FACTORY_REGISTRY.register
class DecoderAwareGateLogitChangeFuseEncoderDecoderFactory:
    """Build decoder-aware ChangeFuse with an additional change residual logit head."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("DecoderAwareGateLogitChangeFuseEncoderDecoderFactory currently supports segmentation only.")

        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return DecoderAwareGateLogitChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
        )


@MODEL_FACTORY_REGISTRY.register
class TargetAwareChangeFuseEncoderDecoderFactory:
    """Build target-aware ChangeFuse with T-frame spectral context and change residuals."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        target_channels=7,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        target_gate_init_bias=-1.5,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("TargetAwareChangeFuseEncoderDecoderFactory currently supports segmentation only.")

        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TargetAwareChangeFusePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            target_channels=target_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            target_gate_init_bias=target_gate_init_bias,
        )


@MODEL_FACTORY_REGISTRY.register
class TargetDominantChangeResidualEncoderDecoderFactory:
    """Build target-frame-dominant segmentation with a gated change residual."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("TargetDominantChangeResidualEncoderDecoderFactory currently supports segmentation only.")

        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TargetDominantChangeResidualPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )


@MODEL_FACTORY_REGISTRY.register
class TemporalBackbonePhysicalChangeResidualEncoderDecoderFactory:
    """Build complete 2T/3T encoding with a zero-initialized change residual."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError(
                "TemporalBackbonePhysicalChangeResidualEncoderDecoderFactory "
                "currently supports segmentation only."
            )

        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TemporalBackbonePhysicalChangeResidualPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )


@MODEL_FACTORY_REGISTRY.register
class TemporalBackboneDualBranchPhysicalChangeResidualEncoderDecoderFactory:
    """Build chronological 3T encoding with independent Cpre/Cpost residuals."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError(
                "TemporalBackboneDualBranchPhysicalChangeResidualEncoderDecoderFactory "
                "currently supports segmentation only."
            )
        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TemporalBackboneDualBranchPhysicalChangeResidualPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )


@MODEL_FACTORY_REGISTRY.register
class TemporalBackbonePhysicalChangeAdapterEncoderDecoderFactory:
    """Build complete 3T encoding with zero-initialized decoder change adaptation."""

    def build_model(
        self,
        task,
        change_channels=8,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError(
                "TemporalBackbonePhysicalChangeAdapterEncoderDecoderFactory "
                "currently supports segmentation only."
            )
        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TemporalBackbonePhysicalChangeAdapterPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )


@MODEL_FACTORY_REGISTRY.register
class TemporalBackboneMultiScalePhysicalChangeEncoderDecoderFactory:
    """Build complete 3T encoding with zero-initialized multi-scale change deltas."""

    def build_model(
        self,
        task,
        change_channels=8,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        num_feature_scales=4,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError(
                "TemporalBackboneMultiScalePhysicalChangeEncoderDecoderFactory "
                "currently supports segmentation only."
            )
        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TemporalBackboneMultiScalePhysicalChangePixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
            num_feature_scales=num_feature_scales,
        )


@MODEL_FACTORY_REGISTRY.register
class TargetDominantTemporalAdapterEncoderDecoderFactory:
    """Build target-frame-dominant segmentation with a gated temporal adapter."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("TargetDominantTemporalAdapterEncoderDecoderFactory currently supports segmentation only.")

        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TargetDominantTemporalAdapterPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
        )


@MODEL_FACTORY_REGISTRY.register
class TargetDominantMultiScaleChangeResidualEncoderDecoderFactory:
    """Build target-frame segmentation with multi-scale gated change residuals."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        feature_channels=(768, 768, 768, 768),
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("TargetDominantMultiScaleChangeResidualEncoderDecoderFactory supports segmentation only.")

        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TargetDominantMultiScaleChangeResidualPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
            feature_channels=feature_channels,
        )


@MODEL_FACTORY_REGISTRY.register
class TargetDominantMetadataHybridEncoderDecoderFactory:
    """Build target-dominant TL model with metadata-conditioned hybrid change fusion."""

    def build_model(
        self,
        task,
        change_channels=4,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        feature_channels=(768, 768, 768, 768),
        metadata_hidden_channels=128,
        metadata_film_scale=0.1,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError("TargetDominantMetadataHybridEncoderDecoderFactory supports segmentation only.")

        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TargetDominantMetadataHybridPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
            feature_channels=feature_channels,
            metadata_hidden_channels=metadata_hidden_channels,
            metadata_film_scale=metadata_film_scale,
        )


@MODEL_FACTORY_REGISTRY.register
class TemporalBackboneMetadataHybridEncoderDecoderFactory:
    """Build chronological TL 3T with metadata-conditioned bidirectional change fusion."""

    def build_model(
        self,
        task,
        change_channels=8,
        change_hidden_channels=64,
        fusion_dropout=0.05,
        gate_init_bias=-2.0,
        change_residual_scale=1.0,
        metadata_hidden_channels=128,
        metadata_film_scale=0.1,
        **kwargs,
    ):
        if task.lower() != "segmentation":
            raise ValueError(
                "TemporalBackboneMetadataHybridEncoderDecoderFactory supports segmentation only."
            )

        num_classes = int(kwargs.get("num_classes", 2))
        base_model = EncoderDecoderFactory().build_model(task, **kwargs)
        return TemporalBackboneMetadataHybridPixelWiseModel(
            base_model,
            change_channels=change_channels,
            change_hidden_channels=change_hidden_channels,
            fusion_dropout=fusion_dropout,
            gate_init_bias=gate_init_bias,
            change_residual_scale=change_residual_scale,
            num_classes=num_classes,
            metadata_hidden_channels=metadata_hidden_channels,
            metadata_film_scale=metadata_film_scale,
        )
