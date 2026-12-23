# Running the burned-area experiments

## Environment and inputs

Use the repository root as your working directory. The [environment snapshot](../reproducibility/requirements-lock.txt) records the original Linux GPU stack, including PyTorch 2.5.1+cu121, Lightning 2.6.1 and TerraTorch 1.2.7. Install compatible PyTorch, torchvision and torchaudio builds for your hardware first. Review CUDA-specific pins before using the snapshot on another platform. Prithvi configurations with `backbone_pretrained: true` may also need the upstream backbone in the local cache or network access to it.

```bash
export PYTHONPATH="$PWD/code/modeling:$PWD/code/utae${PYTHONPATH:+:$PYTHONPATH}"
```

Obtain the restricted [Zenodo files](https://doi.org/10.5281/zenodo.23028982) and arrange them as follows. Keep the split files from the release.

| Relative path | Expected contents |
| --- | --- |
| `data/new729/Samples/` | 729 sets of `<key>_merged_t-1.tif`, `<key>_merged.tif`, `<key>_merged_t+1.tif` and `<key>.mask.tif` |
| `data/new729/splits/` | `train.txt`, `val.txt`, `test.txt` |
| `data/impactmesh_hls30m_v2/Samples/` | 50 external samples |
| `data/agriculture_harvest_negative/Samples/` | 26 agricultural negatives |
| `data/hls_nonburn_stress/Samples/` | 38 non-burn stress samples |

The local HLS chips have 512 × 512 pixels at 30 m. Channels are B02, B03, B04, B8A, B11 and B12. The labels are 0 for unburned, 1 for burned and −1 for ignored pixels. Earlier and later frames are relative to the target observation. Their dates alone do not establish the timing of a fire. See [preprocessing](../code/modeling/burnscar_preprocessing.py) and the [technical guide](ALL_29_MODELS_TECHNICAL_DETAILS_EN.md).

## Evaluate a selected Prithvi checkpoint

This Bash example uses the validation split to choose the threshold, then applies it to the test split. Authenticate locally with Hugging Face before fetching a model. The checkpoint helper supports [all locally trained variants](../models/README.md).

```bash
set -e
id=prithvi_3t_physical_freeze_encoder
python tools/models.py fetch "$id" --with-initializers
cfg="configs/resolved_runs/${id}_seed0.yaml"
ckpt="models/local_28_models/$id/model.ckpt"
out="outputs/$id"
common=(--config "$cfg" --checkpoint "$ckpt" --model-label "$id"
        --module-path code/modeling --data-dir data/new729/Samples)
python code/evaluation/evaluate_standard.py "${common[@]}" \
  --dataset-label val --split-txt data/new729/splits/val.txt --output-dir "$out/val"
threshold=$(python code/evaluation/read_threshold.py "$out/val/${id}_val_summary.json")
python code/evaluation/evaluate_standard.py "${common[@]}" \
  --dataset-label test --split-txt data/new729/splits/test.txt \
  --threshold "$threshold" --output-dir "$out/test"
```

For a different Prithvi variant, change the ID and use its selected seed from the [index](../models/README.md). For the published reference, supply the original compatible task checkpoint and the [reference YAML](../configs/templates/reference/published_official_burnscars_native512.yaml) directly to the evaluator.

## Evaluate U-TAE

```bash
set -e
id=utae_3t_full_physical
python tools/models.py fetch "$id"
out="outputs/$id"
common=(--config "configs/resolved_runs/${id}_seed0.yaml"
        --checkpoint "models/local_28_models/$id/model.ckpt"
        --model-label "$id" --data-dir data/new729/Samples)
python code/evaluation/evaluate_utae.py "${common[@]}" --mode calibrate \
  --dataset-label val --split-txt data/new729/splits/val.txt --output-dir "$out/val"
threshold=$(python code/evaluation/read_threshold.py "$out/val/${id}_calibrate_summary.json")
python code/evaluation/evaluate_utae.py "${common[@]}" --mode evaluate \
  --dataset-label test --split-txt data/new729/splits/test.txt \
  --threshold "$threshold" --output-dir "$out/test"
```

Use the same validation threshold for external and negative-set evaluations. The reported test-set optimum is diagnostic only. The evaluation scripts write summaries and per-chip results under the requested output directory.

## Training and further checks

For a U-TAE smoke test after setting up the environment and data, run

```bash
python code/utae/train_utae.py \
  --config configs/templates/local_matrix/utae_3t_full_physical.yaml \
  --variant utae_3t_full_physical --seed 0 --run-dir runs/utae_check --smoke
```

For full U-TAE training, omit `--smoke` and use a fresh run directory for each seed. For Prithvi, use the [training templates](../configs/templates/local_matrix/) with TerraTorch. Some templates leave `single_t_checkpoint` unset. Resolve the corresponding parent for the same seed and partition before training. A resolved run's root `ckpt_path` identifies trained weights. Reusing a local model to initialize a held-out experiment can contaminate the evaluation.

The [original release tests](../tests/run_release_checks.py) expect **all** local checkpoints and data. Run `python tests/run_release_checks.py` only after installing those files. For a source-only checkout use `python tools/models.py check` and `python tests/test_catalog.py`.

## Source and scope

The [source checksums](../reproducibility/source_files.json) cover the unchanged implementation, YAML files, license files, manifest, portability notes and dependency snapshot. The [technical guide](ALL_29_MODELS_TECHNICAL_DETAILS_EN.md) and the two original release tests were read from [the pinned revision](https://huggingface.co/zhuyhui2/burned-area-temporal-fusion-models/tree/46769ef437e25eeba9e0a82dc2b30c0c7ca873bd). The technical guide differs from the earlier checksum manifest. Its references to `results/` point to the Hugging Face release. The GitHub software citation uses the full manuscript title.

The source distribution includes [data preparation](../code/data_build/), [evaluation](../code/evaluation/), [bootstrap analyses](../code/statistics/) and [reporting](../code/reporting/). Historical orchestration and reporting utilities may reference earlier datasets, cluster paths or run registries. Inspect their inputs before running them elsewhere. See the [portability notes](../PORTABILITY_NOTES.md).
