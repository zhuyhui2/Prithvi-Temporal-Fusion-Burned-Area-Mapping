# All 29 model configurations

Numbers follow the [technical guide](../documents/ALL_29_MODELS_TECHNICAL_DETAILS_EN.md). The Figure 6 column gives the row in the manuscript’s cross-protocol ranking. The ten rows are a subset of the full experiment.

Select a template to inspect the experiment design or a seed to open its resolved run. The official reference uses a fixed [upstream checkpoint](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars). File sizes below exclude initialization weights.

| No. | Configuration | ID and template | Selected seed | Checkpoint (GiB) | Fig. 6 |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Published official BurnScars | [`published_official_burnscars`](../configs/templates/reference/published_official_burnscars_native512.yaml) | — | Upstream | 9 |
| 2 | Matched official-recipe Single-T | [`matched_official_recipe_single_t`](../configs/templates/local_matrix/matched_official_recipe_single_t.yaml) | [0](../configs/resolved_runs/matched_official_recipe_single_t_seed0.yaml) | 3.624 | 8 |
| 3 | Prithvi Single-T | [`prithvi_single_t`](../configs/templates/local_matrix/prithvi_single_t.yaml) | [1](../configs/resolved_runs/prithvi_single_t_seed1.yaml) | 4.083 | 5 |
| 4 | Plain Pre-2T | [`prithvi_plain_pre_2t`](../configs/templates/local_matrix/prithvi_plain_pre_2t.yaml) | [2](../configs/resolved_runs/prithvi_plain_pre_2t_seed2.yaml) | 4.460 | 7 |
| 5 | Plain Post-2T | [`prithvi_plain_post_2t`](../configs/templates/local_matrix/prithvi_plain_post_2t.yaml) | [1](../configs/resolved_runs/prithvi_plain_post_2t_seed1.yaml) | 4.460 | — |
| 6 | Chronological 3T | [`prithvi_chronological_3t`](../configs/templates/local_matrix/prithvi_chronological_3t.yaml) | [0](../configs/resolved_runs/prithvi_chronological_3t_seed0.yaml) | 4.942 | 3 |
| 7 | Chronological 3T + D4 | [`prithvi_3t_d4`](../configs/templates/local_matrix/prithvi_3t_d4.yaml) | [1](../configs/resolved_runs/prithvi_3t_d4_seed1.yaml) | 4.942 | — |
| 8 | Target-Residual 2T | [`prithvi_target_residual_2t`](../configs/templates/local_matrix/prithvi_target_residual_2t.yaml) | [1](../configs/resolved_runs/prithvi_target_residual_2t_seed1.yaml) | 1.462 | 6 |
| 9 | Temporal Adapter 2T | [`prithvi_temporal_adapter_2t`](../configs/templates/local_matrix/prithvi_temporal_adapter_2t.yaml) | [1](../configs/resolved_runs/prithvi_temporal_adapter_2t_seed1.yaml) | 1.547 | — |
| 10 | Bidirectional Target-Residual 3T | [`prithvi_bidirectional_target_residual_3t`](../configs/templates/local_matrix/prithvi_bidirectional_target_residual_3t.yaml) | [1](../configs/resolved_runs/prithvi_bidirectional_target_residual_3t_seed1.yaml) | 1.462 | 4 |
| 11 | Pre-2T + Physical Change | [`prithvi_pre2_prechange_e2e`](../configs/templates/local_matrix/prithvi_pre2_prechange_e2e.yaml) | [2](../configs/resolved_runs/prithvi_pre2_prechange_e2e_seed2.yaml) | 4.560 | — |
| 12 | Post-2T + Physical Change | [`prithvi_post2_postchange_e2e`](../configs/templates/local_matrix/prithvi_post2_postchange_e2e.yaml) | [0](../configs/resolved_runs/prithvi_post2_postchange_e2e_seed0.yaml) | 4.560 | — |
| 13 | 3T Physical Branch-Only | [`prithvi_3t_physical_branch_only`](../configs/templates/local_matrix/prithvi_3t_physical_branch_only.yaml) | [0](../configs/resolved_runs/prithvi_3t_physical_branch_only_seed0.yaml) | 1.749 | — |
| 14 | 3T Physical End-to-End | [`prithvi_3t_physical_e2e`](../configs/templates/local_matrix/prithvi_3t_physical_e2e.yaml) | [0](../configs/resolved_runs/prithvi_3t_physical_e2e_seed0.yaml) | 5.042 | — |
| 15 | 3T Physical Freeze-Encoder | [`prithvi_3t_physical_freeze_encoder`](../configs/templates/local_matrix/prithvi_3t_physical_freeze_encoder.yaml) | [0](../configs/resolved_runs/prithvi_3t_physical_freeze_encoder_seed0.yaml) | 2.777 | 1 |
| 16 | 3T Physical Adapter | [`prithvi_3t_physical_adapter`](../configs/templates/local_matrix/prithvi_3t_physical_adapter.yaml) | [0](../configs/resolved_runs/prithvi_3t_physical_adapter_seed0.yaml) | 5.127 | — |
| 17 | 3T Physical Multi-Scale | [`prithvi_3t_physical_multiscale`](../configs/templates/local_matrix/prithvi_3t_physical_multiscale.yaml) | [0](../configs/resolved_runs/prithvi_3t_physical_multiscale_seed0.yaml) | 5.044 | — |
| 18 | 3T + Cpre Only | [`prithvi_3t_cpre_only`](../configs/templates/local_matrix/prithvi_3t_cpre_only.yaml) | [0](../configs/resolved_runs/prithvi_3t_cpre_only_seed0.yaml) | 5.042 | — |
| 19 | 3T + Cpost Only | [`prithvi_3t_cpost_only`](../configs/templates/local_matrix/prithvi_3t_cpost_only.yaml) | [0](../configs/resolved_runs/prithvi_3t_cpost_only_seed0.yaml) | 5.042 | — |
| 20 | 3T + Bidirectional dNBR | [`prithvi_3t_bidirectional_dnbr_only`](../configs/templates/local_matrix/prithvi_3t_bidirectional_dnbr_only.yaml) | [0](../configs/resolved_runs/prithvi_3t_bidirectional_dnbr_only_seed0.yaml) | 5.042 | — |
| 21 | Dual-Branch Full-Change 3T | [`prithvi_3t_dual_full_freeze`](../configs/templates/local_matrix/prithvi_3t_dual_full_freeze.yaml) | [0](../configs/resolved_runs/prithvi_3t_dual_full_freeze_seed0.yaml) | 2.855 | — |
| 22 | Dual-Branch dNBR 3T | [`prithvi_3t_dual_dnbr_freeze`](../configs/templates/local_matrix/prithvi_3t_dual_dnbr_freeze.yaml) | [0](../configs/resolved_runs/prithvi_3t_dual_dnbr_freeze_seed0.yaml) | 2.855 | 2 |
| 23 | Dual-Branch Full-Change Last-4 | [`prithvi_3t_dual_full_last4`](../configs/templates/local_matrix/prithvi_3t_dual_full_last4.yaml) | [0](../configs/resolved_runs/prithvi_3t_dual_full_last4_seed0.yaml) | 3.231 | — |
| 24 | U-TAE Single-T | [`utae_single_t`](../configs/templates/local_matrix/utae_single_t.yaml) | [0](../configs/resolved_runs/utae_single_t_seed0.yaml) | 0.016 | — |
| 25 | U-TAE Pre-2T | [`utae_pre_2t`](../configs/templates/local_matrix/utae_pre_2t.yaml) | [2](../configs/resolved_runs/utae_pre_2t_seed2.yaml) | 0.016 | — |
| 26 | U-TAE Post-2T | [`utae_post_2t`](../configs/templates/local_matrix/utae_post_2t.yaml) | [0](../configs/resolved_runs/utae_post_2t_seed0.yaml) | 0.016 | — |
| 27 | U-TAE Chronological 3T | [`utae_chronological_3t`](../configs/templates/local_matrix/utae_chronological_3t.yaml) | [1](../configs/resolved_runs/utae_chronological_3t_seed1.yaml) | 0.016 | — |
| 28 | U-TAE 3T + dNBR | [`utae_3t_bidirectional_dnbr`](../configs/templates/local_matrix/utae_3t_bidirectional_dnbr.yaml) | [2](../configs/resolved_runs/utae_3t_bidirectional_dnbr_seed2.yaml) | 0.016 | — |
| 29 | U-TAE 3T + Full Physical | [`utae_3t_full_physical`](../configs/templates/local_matrix/utae_3t_full_physical.yaml) | [0](../configs/resolved_runs/utae_3t_full_physical_seed0.yaml) | 0.016 | 10 |

The paper uses *spectral* for several variants named *physical* in the original release. The matched official-recipe model was retrained locally. The published reference uses the original IBM/NASA weights.

## Initialization dependencies

The legacy field `single_t_checkpoint` can also refer to a temporal parent model. The [catalog](catalog.json) records the actual file paths. Inspect a chain with `python tools/models.py show MODEL_ID --with-initializers`.

| Selected run | Initializer |
| --- | --- |
| `prithvi_target_residual_2t` | `models/local_28_models/prithvi_single_t/model.ckpt` |
| `prithvi_temporal_adapter_2t` | `models/local_28_models/prithvi_single_t/model.ckpt` |
| `prithvi_bidirectional_target_residual_3t` | `models/local_28_models/prithvi_single_t/model.ckpt` |
| `prithvi_pre2_prechange_e2e` | `models/local_28_models/prithvi_plain_pre_2t/model.ckpt` |
| `prithvi_post2_postchange_e2e` | `models/training_initializers/prithvi_plain_post_2t_seed0/model.ckpt` |
| `prithvi_3t_physical_branch_only` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_physical_e2e` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_physical_freeze_encoder` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_physical_adapter` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_physical_multiscale` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_cpre_only` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_cpost_only` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_bidirectional_dnbr_only` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_dual_full_freeze` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_dual_dnbr_freeze` | `models/local_28_models/prithvi_chronological_3t/model.ckpt` |
| `prithvi_3t_dual_full_last4` | `models/local_28_models/prithvi_3t_dual_full_freeze/model.ckpt` |
