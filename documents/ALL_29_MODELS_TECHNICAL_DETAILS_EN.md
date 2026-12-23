# Technical details and distinctions of all 29 models

English release edition: 2026-09-28. Based on the Chinese technical document
dated 2026-08-23. Model inventory: `results/final_tables/PAPER1_ALL_29_MODELS_MASTER_RESULTS.csv`.
Paths below are relative to the release root.

## 1. Purpose and scope

The 29 entries are architecture or training-protocol variants, not 29 seeds.
This document describes each model's input, backbone, explicit change features,
fusion location, initialization, trainable components, closest comparator,
and experimental purpose. It is a technical translation adapted to the portable
release: Chinese names are omitted, paths are updated, and pre/post-target
imagery is not assumed to be verified pre/post-fire imagery.

Some training templates contain `single_t_checkpoint: null`. In the original
experiment, the runner supplied the corresponding seed's validation-selected
parent checkpoint. This is a template placeholder, not evidence that the
trained model lacked initialization. The training task checks base tensor
names/shapes and tests neutral change-branch output before updating parameters.
Fresh training requires explicit parent checkpoint resolution; the historical
Slurm orchestration is not included in this streamlined package.

`configs/resolved_runs/` records the selected released runs. A top-level
`ckpt_path` points to an already-trained checkpoint, not a fresh initialization.
Only one selected checkpoint per trainable variant is distributed, together
with one additional Post-2T initialization dependency. Reproducing all original
seeds or held-out runs requires retraining; numerical evidence is retained.

## 2. Shared data and training conventions

- Local imagery: HLS S30, native 512 x 512 pixels at 30 m.
- Band order: BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2,
  corresponding to B02/B03/B04/B8A/B11/B12.
- T is the target image. T-1 initially uses [T-90,T-60] days; T+1 uses
  [T+60,T+90]. Windows expand as necessary, with an outer limit of 180 days.
  These are pre/post-target composites; verified ignition dates are not available
  for every local chip. They must not automatically be called pre/post-fire.
- A complete sample contains all three images and a mask. Target valid coverage
  must reach 95%; temporal coverage is measured within valid target support.
- Images use the published BurnScars six-band means/standard deviations.
  Invalid image pixels are zero after standardization.
- Labels: 0 = not burned; 1 = burn scar; -1 = ignored/missing.
  Losses and metrics ignore -1.
- Seeds 0, 1, and 2 are independent random runs, not different data splits.
- Each training run selects its best checkpoint using validation only.
- Custom Prithvi models use Prithvi-EO-2.0-300M, without TL metadata embeddings.
- The Prithvi matrix uses four feature levels and a UNetDecoder. The
  official-recipe comparator uses a narrower decoder than the custom baseline.

## 3. Physical features and fusion terminology

Compute change on surface reflectance, before image standardization:

```text
NBR  = (NIR - SWIR2) / (NIR + SWIR2)
NDVI = (NIR - Red)   / (NIR + Red)
dNBR   = NBR(earlier)   - NBR(later)
dNIR   = NIR(later)    - NIR(earlier)
dSWIR2 = SWIR2(later)  - SWIR2(earlier)
dNDVI  = NDVI(later)   - NDVI(earlier)
C = [dNBR, dNIR, dSWIR2, dNDVI]
```

The implementation applies numerical safeguards and clipping; consult
`code/modeling/burnscar_temporal_2t_change_dataset.py` for exact operations.
Cpre describes T-1 -> T; Cpost describes T -> T+1. Full bidirectional change
has eight channels, [Cpre(4), Cpost(4)]; bidirectional dNBR has two channels.
Invalid change pixels are explicitly zeroed.

Direct temporal fusion sends multiple images into the backbone.
Target-dominant fusion sends only T into the backbone, with other times
contributing through auxiliary change evidence. Residual-logit fusion corrects
output logits. Adapter fusion modifies decoder features. Multi-scale fusion
modifies multiple feature-pyramid levels.

## 4. Overview

| No. | Model | Main image path | Explicit change | Distinction |
|---:|---|---|---|---|
| 1 | Published official BurnScars | T | None | Fixed published task checkpoint |
| 2 | Matched official-recipe Single-T | T | None | Official-style recipe retrained on the designated split |
| 3 | Prithvi Single-T | T | None | Custom single-frame baseline |
| 4 | Plain Pre-2T | T-1,T | None | Direct earlier-context fusion |
| 5 | Plain Post-2T | T,T+1 | None | Direct later-context fusion |
| 6 | Chronological 3T | T-1,T,T+1 | None | Direct chronological fusion |
| 7 | Chronological 3T + D4 | T-1,T,T+1 | None | Adds D4 augmentation |
| 8 | Target-Residual 2T | T | Cpre | Gated residual logits |
| 9 | Temporal Adapter 2T | T | Cpre | Decoder-feature adaptation plus residual logits |
| 10 | Bidirectional Target-Residual 3T | T | Cpre,Cpost | T-only main path with both change directions |
| 11 | Pre-2T + Physical Change | T-1,T | Cpre | Direct 2T plus explicit earlier change |
| 12 | Post-2T + Physical Change | T,T+1 | Cpost | Direct 2T plus explicit later change |
| 13 | 3T Physical Branch-Only | Full 3T | Cpre,Cpost | Freeze the entire main prediction path |
| 14 | 3T Physical End-to-End | Full 3T | Cpre,Cpost | Train main and auxiliary paths jointly |
| 15 | 3T Physical Freeze-Encoder | Full 3T | Cpre,Cpost | Freeze only the Prithvi encoder |
| 16 | 3T Physical Adapter | Full 3T | Cpre,Cpost | Decoder-feature and logit corrections |
| 17 | 3T Physical Multi-Scale | Full 3T | Cpre,Cpost | Corrections at multiple pyramid levels |
| 18 | 3T + Cpre Only | Full 3T | Cpre | Remove explicit later change only |
| 19 | 3T + Cpost Only | Full 3T | Cpost | Remove explicit earlier change only |
| 20 | 3T + Bidirectional dNBR | Full 3T | Two dNBR channels | Shared change encoder |
| 21 | Dual-Branch Full-Change 3T | Full 3T | Separate Cpre/Cpost | Two change encoders/gates/heads |
| 22 | Dual-Branch dNBR 3T | Full 3T | Separate pre/post dNBR | Low-dimensional dual-branch variant |
| 23 | Dual-Branch Full-Change Last-4 | Full 3T | Separate Cpre/Cpost | Warm-start model 21; unfreeze last four blocks |
| 24 | U-TAE Single-T | T | None | Independent lightweight architecture |
| 25 | U-TAE Pre-2T | T-1,T | None | Earlier-context U-TAE |
| 26 | U-TAE Post-2T | T,T+1 | None | Later-context U-TAE |
| 27 | U-TAE Chronological 3T | T-1,T,T+1 | None | Three-frame temporal attention |
| 28 | U-TAE 3T + dNBR | Full 3T | Two dNBR channels | Late physical-feature concatenation |
| 29 | U-TAE 3T + Full Physical | Full 3T | Eight change channels | Full late physical-feature branch |

## 5. Published reference and single-frame baselines

### 1. Published official BurnScars

ID: `published_official_burnscars`.
Input: six-band T only. The published [Prithvi-EO-2.0-300M-BurnScars](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars) task checkpoint includes a trained Prithvi encoder, UNetDecoder, and binary head.
This study performs frozen inference, not retraining. Validation determines
an operating threshold that is then fixed for test/external evaluation.
Unlike model 2, this checkpoint may have seen original BurnScars samples;
it is not a leakage-free matched held-out baseline. Its role is a published
reference, particularly for independent external evaluation.

### 2. Matched official-recipe Single-T

ID: `matched_official_recipe_single_t`.
Input: T only. Initialize from the general Prithvi-EO-2.0-300M backbone,
not the published task checkpoint. Feature indices are [5,11,17,23];
UNetDecoder channels are [512,256,128,64]. Training uses D4 augmentation,
cross-entropy, AdamW at 1e-4, at most 100 epochs, ReduceLROnPlateau,
and best-checkpoint selection by `val/loss`.
Its decoder, augmentation, learning rate, and selection criterion differ from
model 3. It is the matched official-style baseline for local and held-out tests,
not a claim of bit-identical reproduction of the publisher's weights.

### 3. Prithvi Single-T

ID: `prithvi_single_t`.
Input: T; `backbone_num_frames=1`. Four Prithvi feature levels feed a
UNetDecoder with channels [768,768,768,768]. Training uses CE weights
[1.0,1.5], AdamW at 3e-5, weight decay 0.05, at most 50 epochs,
no D4, and validation-IoU checkpoint selection.
It shares the backbone with model 2 but not the full training recipe.
Its purpose is to establish whether temporal or change modules improve
over using only the target image.

## 6. Direct Prithvi temporal fusion

### 4. Plain Pre-2T

ID: `prithvi_plain_pre_2t`.
Both [T-1,T] enter Prithvi; `backbone_num_frames=2`. There are no explicit
change indices. Training uses CE weights [1.0,1.2], AdamW at 2e-5,
weight decay 0.05, and 50 epochs. Relative to Single-T, the architectural
change adds earlier context; learning rate and class weights also differ.
The experiment tests whether earlier background provides useful evidence.

### 5. Plain Post-2T

ID: `prithvi_plain_post_2t`.
Both [T,T+1] enter Prithvi; there is no explicit change branch.
Training follows Plain Pre-2T. The main difference is replacing earlier
context with later context, testing persistence/recovery information.

### 6. Chronological 3T

ID: `prithvi_chronological_3t`.
Input: [T-1,T,T+1], `backbone_num_frames=3`; no explicit change features.
Training uses CE weights [1.0,1.2], AdamW at 3e-5, weight decay 0.05,
and 50 epochs. Both contextual frames are available without prescribing
how changes are used. This is the direct 3T comparator and parent checkpoint
for initialized 3T physical-change variants.

### 7. Chronological 3T + D4

ID: `prithvi_3t_d4`.
Input and architecture match model 6. D4 augmentation applies synchronized
90-degree rotations and reflections to imagery and labels. Learning rate
3e-5, weight decay 0.05, and the 50-epoch limit remain unchanged.
This is an augmentation ablation, not a new fusion architecture; it tests
whether spatial-invariance regularization is sufficient to improve 3T.

## 7. Target-dominant residual and adapter models

### 8. Target-Residual 2T

ID: `prithvi_target_residual_2t`.
Only T enters Prithvi. A 64-channel change encoder processes Cpre, projects
it into decoder feature space, and uses a sigmoid gate to produce binary
residual logits: final logits = Single-T logits + gated change logits.
Initialize from the same-seed Single-T best checkpoint; zero-initialize the
change logit head. `trainable_mode=residual_only` freezes the Single-T path
and trains the change branch at 1e-4 for 35 epochs.
Unlike Plain Pre-2T, earlier imagery cannot directly alter the backbone
representation. This tests constrained target-dominant fusion and is the
high-local-performance residual comparator in the reported results.

### 9. Temporal Adapter 2T

ID: `prithvi_temporal_adapter_2t`.
The T-only backbone and same-seed Single-T initialization match model 8.
Cpre first modifies decoder features through a gated adapter before the
segmentation head; residual-logit correction is also retained.
Training uses `residual_only`, 1e-4, and 35 epochs.
Unlike output-only residual correction, this allows feature-level adaptation,
increasing flexibility and weakening the constraint on the final prediction.

### 10. Bidirectional Target-Residual 3T

ID: `prithvi_bidirectional_target_residual_3t`.
The backbone still receives T only. A single auxiliary encoder receives
[Cpre(4),Cpost(4)]. Initialize from same-seed Single-T best; zero-initialize
the change head and train only the residual branch at 1e-4 for 35 epochs.
Relative to model 8 it adds later persistence/recovery evidence. Unlike
chronological 3T, neither contextual image enters the foundation backbone.
It is a leading external-transfer point-estimate comparator in the source
results, not evidence of universally significant superiority.

## 8. Temporal backbones with one change branch

### 11. Pre-2T + Physical Change

ID: `prithvi_pre2_prechange_e2e`.
The main path receives [T-1,T]; Cpre feeds a gated residual-logit branch.
Initialize from same-seed Plain Pre-2T best and zero-initialize the change
head. `trainable_mode=all` jointly fine-tunes both paths for 35 epochs,
with main learning rate 1e-5 and change-module rate 1e-4.
The difference from Plain Pre-2T is explicit physical evidence in addition
to implicitly learned temporal features.

### 12. Post-2T + Physical Change

ID: `prithvi_post2_postchange_e2e`.
The main path receives [T,T+1]; Cpost feeds the residual-logit branch.
Initialize from same-seed Plain Post-2T best; use end-to-end fine-tuning
and the learning-rate settings of model 11. The temporal direction changes
from T-1 -> T to T -> T+1. The release retains an extra seed-0 Plain Post-2T
initializer because the selected model requires it.

### 13. 3T Physical Branch-Only

ID: `prithvi_3t_physical_branch_only`.
Full chronological 3T enters the backbone; one change encoder receives
eight-channel [Cpre,Cpost] and produces gated residual logits.
Initialize from same-seed chronological 3T best, with a zero-initialized
change head. `residual_only` freezes the entire base encoder/decoder/head.
Unlike target-dominant model 10, the frozen base already sees all three frames.
This isolates the additional value of physical change without adapting the base.

### 14. 3T Physical End-to-End

ID: `prithvi_3t_physical_e2e`.
Full 3T plus one eight-channel change encoder; initialize from same-seed
chronological 3T and zero-initialize the residual head.
`trainable_mode=all` trains encoder, decoder, head, and change branch jointly,
using main rate 1e-5, change rate 1e-4, and 35 epochs.
Unlike Branch-Only, the base representation adapts to the auxiliary evidence.
Greater trainable capacity can also increase small-sample overfitting risk.

### 15. 3T Physical Freeze-Encoder

ID: `prithvi_3t_physical_freeze_encoder`.
Full 3T enters Prithvi; one change encoder receives eight channels.
Initialize from same-seed chronological 3T best with a zero-initialized change
head. Initialization checks require complete base-tensor coverage and equal
initial predictions for actual versus zero change input.
Only `model.encoder` is frozen; decoder, segmentation head, and change branch
remain trainable. Main rate is 3e-5, change-module rate 1e-4, weight decay 0.01,
and training lasts at most 35 epochs.
Unlike Branch-Only, decoder/head adaptation is allowed; unlike End-to-End,
the foundation encoder remains fixed. It is the paper's balanced focal model
across accuracy, held-out transfer, and false-alarm control, not a universal winner.

### 16. 3T Physical Adapter

ID: `prithvi_3t_physical_adapter`.
Full 3T is the main path. Eight-channel physical features produce a gated
decoder-feature delta; adapted features pass through the segmentation head,
with gated residual logits also retained. Initialize from same-seed 3T;
zero-initialize the final adapter layer and residual head.
Fine-tune end-to-end for 35 epochs at main rate 1e-5 and change rate 1e-4.
Unlike model 14, changes interact with decoder features as well as logits.

### 17. 3T Physical Multi-Scale

ID: `prithvi_3t_physical_multiscale`.
The main path uses full 3T and a feature pyramid. Eight-channel change features
are projected into multiple neck/pyramid scales, using independently gated,
zero-initialized deltas; a residual-logit output is also available.
Initialize from same-seed 3T and train end-to-end at main rate 1e-5 and
change rate 1e-4. Unlike the final-decoder adapter, change enters several
coarse-to-fine feature levels, testing hierarchical shape/boundary fusion.

### 18. 3T + Cpre Only

ID: `prithvi_3t_cpre_only`.
The main backbone still receives full 3T, including T+1. Only the explicit
change branch is restricted to four-channel Cpre. Initialize from 3T best
and fine-tune the single residual branch and base end-to-end at main rate 1e-5.
This removes explicit Cpost, not all later-image information.

### 19. 3T + Cpost Only

ID: `prithvi_3t_cpost_only`.
The backbone still receives full 3T, including T-1. The change branch receives
four-channel Cpost only; initialization and training follow model 18.
This compares the relative value of explicit earlier versus later change,
while holding the direct temporal input fixed.

### 20. 3T + Bidirectional dNBR

ID: `prithvi_3t_bidirectional_dnbr_only`.
Full 3T is the main input. [dNBRpre,dNBRpost] jointly enter one change
encoder/gate/head. Initialize from 3T best; train end-to-end at main rate
1e-5 and change rate 1e-4. Relative to full physical E2E, auxiliary input
shrinks from eight channels to two. Unlike model 22, both directions share
the encoder; the freezing strategy also differs.

## 9. Dual-branch physical-change variants

### 21. Dual-Branch Full-Change 3T

ID: `prithvi_3t_dual_full_freeze`.
Full 3T enters Prithvi. Cpre and Cpost each have their own four-channel
encoder, projection, gate, and logit head; their residual logits sum to
correct the base prediction. Initialize from same-seed 3T best and zero both
logit heads. `freeze_encoder` freezes Prithvi while decoder/head and both
change branches train. Unlike model 15's shared eight-channel encoder,
this preserves directional asymmetry between earlier change and later response.

### 22. Dual-Branch dNBR 3T

ID: `prithvi_3t_dual_dnbr_freeze`.
Main path and freezing match model 21. Each change branch receives only its
own dNBR channel. Main rate is 3e-5, change rates 1e-4, and the limit is
35 epochs. Relative to model 21, dNIR/dSWIR2/dNDVI are removed. Relative to
model 20, directions remain separate and the main encoder is frozen rather
than jointly fine-tuned. This is a low-dimensional physical-change comparator
with strong held-out mean performance in the source results.

### 23. Dual-Branch Full-Change Last-4

ID: `prithvi_3t_dual_full_last4`.
Stage 1 trains same-seed model 21. Stage 2 warm-starts its best checkpoint,
retains both change branches, and unfreezes only the last four transformer
blocks and normalization layers; earlier blocks stay frozen.
Stage 2 uses 15 epochs, base rate 1e-5, change rate 5e-5, and weight decay
0.01. It tests limited high-level adaptation rather than full encoder tuning.

## 10. Independent U-TAE architecture

Here, "independent" means independent of Prithvi, not a newly invented
architecture. These six models are locally adapted U-TAE baselines trained in
this study, not official upstream checkpoints or an exact reproduction of the
upstream implementation. Cite Sainte Fare Garnot and Landrieu, *Panoptic
Segmentation of Satellite Image Time Series with Convolutional Temporal
Attention Networks* (ICCV 2021), and the
[official repository](https://github.com/VSainteuf/utae-paps).

The local implementation retains shared spatial encoding, lightweight temporal
attention, and attention-weighted skip aggregation. It uses six-band binary
segmentation, GroupNorm/GELU blocks and fixed temporal stacks; the dNBR/full
physical variants additionally concatenate a learned change-feature branch
before the prediction head. These are implementation and task adaptations,
so comparisons must not be described as testing the unchanged official U-TAE.
The training entry point initializes these models without upstream pretrained
weights. The release manifest identifies the selected local run and seed.
See `LICENSES/THIRD_PARTY_NOTICES.md` for upstream attribution, the MIT notice,
and the limits of the available source-provenance records.

U-TAE is not a Prithvi variant. It applies a shared spatial convolutional
encoder to each time point, per-pixel multi-head Lightweight Temporal Attention
at the bottleneck, attention-weighted aggregation of multi-scale skips, and
a U-Net-style decoder. The configuration uses widths [64,64,64,128],
16 heads, attention dimension 256, and key dimension 4.

All six variants use D4-style rotations/reflections, AdamW at 3e-4,
weight decay 1e-4, CE weights [1.0,1.2], at most 60 epochs, and
validation-IoU early stopping. Differences from Prithvi therefore reflect
both architecture and training recipe, not a backbone-only controlled ablation.
Temporal positions use actual relative composite dates when available;
legacy external data without these tags use protocol fallback positions.
The parameter counts below are those reported by the source technical inventory.

### 24. U-TAE Single-T

ID: `utae_single_t`. Input: T only; temporal attention reduces to single-frame
aggregation. No explicit change branch. Reported trainable parameters: 1,400,514.
Compared with Prithvi Single-T, it uses a much smaller convolutional architecture
and a different training recipe; this is not a parameter-matched comparison.

### 25. U-TAE Pre-2T

ID: `utae_pre_2t`. Input: [T-1,T] with relative acquisition positions.
No explicit physical change; attention learns time weights. Reported trainable
parameters: 1,400,514. It adds earlier context to model 24; unlike Prithvi
Pre-2T, frames are combined by U-TAE attention rather than foundation-model tokens.

### 26. U-TAE Post-2T

ID: `utae_post_2t`. Input: [T,T+1] with relative acquisition positions.
No explicit change; reported trainable parameters: 1,400,514.
Relative to model 25, context changes from earlier to later while architecture
and training recipe remain the same.

### 27. U-TAE Chronological 3T

ID: `utae_chronological_3t`. Input: [T-1,T,T+1]. Per-pixel temporal weights
combine three frames and their skip features. No explicit change branch;
reported trainable parameters: 1,400,514. It is the principal non-foundation
temporal baseline, using a shared spatial encoder and explicit temporal attention.

### 28. U-TAE 3T + dNBR

ID: `utae_3t_bidirectional_dnbr`.
The main path is chronological U-TAE 3T. Two-channel [dNBRpre,dNBRpost]
passes through a two-layer convolutional physical branch. Its output is
concatenated with the final high-resolution decoder feature before classification;
it does not enter temporal attention. Reported trainable parameters: 1,428,866.
Relative to model 27, the additional component is late physical-feature fusion.

### 29. U-TAE 3T + Full Physical

ID: `utae_3t_full_physical`.
Chronological U-TAE 3T is augmented with eight-channel [Cpre,Cpost] through
a separate convolutional branch and the same late concatenation as model 28.
Reported trainable parameters: 1,430,594. The difference from model 28 is
two versus eight physical channels. Unlike Prithvi physical variants, there is
no zero-initialized gated residual or two-stage initialization from plain 3T;
U-TAE and its physical branch train jointly from scratch.

## 11. Commonly confused comparisons

- Plain Pre-2T sends both frames to Prithvi; Target-Residual 2T sends only T
  to Prithvi and uses Cpre as an auxiliary correction.
- Branch-Only freezes encoder, decoder, and head; Freeze-Encoder freezes only
  the encoder; End-to-End trains all components.
- 3T Physical E2E has a full-3T backbone input; Bidirectional Target-Residual
  3T has a T-only backbone input despite using evidence from three times.
- Single-branch bidirectional dNBR shares an encoder across two channels;
  Dual-Branch dNBR separates them and uses a different trainable-mode setting.
- Adapter fusion acts at the final decoder feature; Multi-Scale fusion acts
  at multiple pyramid levels.
- Published official is a fixed external task checkpoint; matched official
  is retrained from the general backbone on the designated train/validation split.

## 12. Source code and configurations

- Training templates: `configs/templates/local_matrix/`.
- Published reference: `configs/templates/reference/`.
- Selected-run configurations: `configs/resolved_runs/`.
- Portable checkpoint paths: `models/MODEL_RELEASE_MANIFEST.csv`.
- Additional dependencies: `models/INITIALIZER_DEPENDENCIES.csv`.
- Physical features: `code/modeling/burnscar_temporal_2t_change_dataset.py`.
- Fusion factories: `code/modeling/change_fuse_model.py`.
- Initialization and trainability checks: `code/modeling/strategy_tasks.py`.
- U-TAE architecture: `code/utae/utae_model.py`.
- U-TAE training/evaluation: `code/utae/train_utae.py`.
- Final metrics: `results/final_tables/PAPER1_ALL_29_MODELS_MASTER_RESULTS.csv`.

The checkpoint recommendation CSV retains original HPC provenance paths;
use the model release manifest and resolved YAMLs for portable package paths.
An initialization check described here is part of the training implementation,
not a claim that every archived run was independently re-executed during translation.

## 13. Interpretation and reporting

The main paper can emphasize published/matched official, Single-T,
Plain Pre/Post-2T, chronological 3T, Target-Residual 2T, Physical Freeze-Encoder,
Bidirectional Target-Residual 3T, Dual-Branch dNBR, and U-TAE Full Physical;
the remaining variants support mechanism ablations.

The defensible claim is not that more timestamps always improve performance.
Direct stacking is not consistently superior; constrained target-dominant or
physical-change fusion can exploit temporal evidence while preserving useful
base representations. Physical Freeze-Encoder is a balanced operating point
across the reported protocols, not a universal winner on all metrics or domains.
Consult final numerical tables and uncertainty estimates rather than interpreting
the model descriptions as claims of statistically significant superiority.
