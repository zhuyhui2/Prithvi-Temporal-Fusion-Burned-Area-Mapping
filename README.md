# Temporal fusion for burned-area mapping

[Manuscript](paper/Zhu_et_al_Temporal_Fusion_Manuscript.pdf) · [All 29 configurations](models/README.md) · [Technical guide](documents/ALL_29_MODELS_TECHNICAL_DETAILS_EN.md) · [Data on Zenodo](https://doi.org/10.5281/zenodo.23028982) · [Weights on Hugging Face](https://huggingface.co/zhuyhui2/burned-area-temporal-fusion-models)

How much do earlier and later observations help identify burned areas in a target image? We compare direct temporal encoding, target-centered residual fusion and explicit spectral-change branches using Harmonized Landsat and Sentinel-2 (HLS) imagery. The experiments test how well these approaches transfer to new years, geographic regions and independent fire events, and how often they misclassify unburned land.

The repository covers **29 configurations**. Shared Python modules implement the model families. Each configuration has its own YAML file.

| Experiments | Count | Where to start |
| --- | ---: | --- |
| Published Prithvi-EO-2.0-300M-BurnScars reference | 1 | [Inference configuration](configs/templates/reference/published_official_burnscars_native512.yaml) and [upstream weights](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars) |
| Locally trained Prithvi models, including the matched official recipe | 22 | [Model factories](code/modeling/change_fuse_model.py), [initialization and freezing](code/modeling/strategy_tasks.py) and [templates](configs/templates/local_matrix/) |
| U-TAE controls | 6 | [Architecture](code/utae/utae_model.py), [data handling](code/utae/utae_data.py) and [training](code/utae/train_utae.py) |

## Find a model

The [model index](models/README.md) links every study ID to its template, selected seed and resolved configuration. For example, **3T Spectral Freeze-Encoder** uses [`prithvi_3t_physical_freeze_encoder`](configs/templates/local_matrix/prithvi_3t_physical_freeze_encoder.yaml). **Dual-Branch dNBR 3T** uses [`prithvi_3t_dual_dnbr_freeze`](configs/templates/local_matrix/prithvi_3t_dual_dnbr_freeze.yaml). The release uses *physical* in several IDs where the paper uses *spectral*.

![Figure 6. Within-protocol ranks of ten selected models. Target-Residual 2T leads locally, Dual-Branch dNBR 3T leads on the held-out and two specificity tests, and Bidirectional Target-Residual 3T leads on ImpactMesh-v2.](paper/figure6.png)

**Figure 6** compares ten of the 29 configurations. Rank 1 is best within each column. The published reference lacks a held-out result because overlap with its original training set could not be ruled out. The matched official recipe was retrained within each split. See the [ten rows in figure order](models/figure6_models.csv) for exact IDs and file hashes.

## Inspect the release offline

Run these commands from the project root with Python 3.10 or later. No data, model downloads or GPU are required.

```bash
python tools/models.py list
python tools/models.py show prithvi_3t_physical_freeze_encoder --with-initializers
python tools/models.py check
python tests/test_catalog.py
```

## Obtain data and weights

**Data.** The [Zenodo dataset, version 1](https://doi.org/10.5281/zenodo.23028982) contains the imagery, masks and data partitions. The record is public and file access is restricted. Request access through Zenodo and keep the original directory structure. The local set has 729 chips (475 training, 145 validation and 109 test). Independent datasets comprise 50 ImpactMesh-v2 chips from 17 events in 11 countries, 26 unburned agricultural chips and 38 HLS non-burn stress cases.

**Weights.** The [Hugging Face study release](https://huggingface.co/zhuyhui2/burned-area-temporal-fusion-models/tree/46769ef437e25eeba9e0a82dc2b30c0c7ca873bd) requires authorized access. It provides one validation-selected checkpoint per locally trained configuration and one additional training initializer. The 28 selected checkpoints total about 90.2 GB. Download only the models you need. The official reference is supplied separately by [IBM and NASA](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars).

```bash
python -m pip install huggingface_hub
hf auth login
python tools/models.py fetch utae_3t_full_physical
python tools/models.py verify utae_3t_full_physical
```

The tool uses a pinned revision and verifies size and SHA-256. Add `--with-initializers` when a configuration requires its parent weights. See the [checkpoint catalog](models/catalog.json) and the [original selection manifest](models/MODEL_RELEASE_MANIFEST.csv). Keep credentials and signed links out of Git. Load only trusted checkpoints.

## Run an experiment

Follow the [evaluation and training guide](documents/RUNNING.md) for the data layout, environment, validation threshold and separate Prithvi and U-TAE examples. See the [portability notes](PORTABILITY_NOTES.md) before using historical HPC scripts.

The [resolved runs](configs/resolved_runs/) support evaluation of one selected run per locally trained model. The paper reports statistics over three training seeds and separate retraining for the four temporal and two geographic holdouts. Reproducing those results requires additional runs. A selected local checkpoint cannot substitute for a held-out model.

## Manuscript and citation

Yuanhui Zhu, Soe W. Myint, Peng Fu, Peilei Fan, Ronald C. Estoque, Su Han, and Shubham Kumar Singh. [*Disturbance Trajectories and Structured Temporal Fusion for Transferable Burned-Area Mapping with an Earth Observation Foundation Model*](paper/Zhu_et_al_Temporal_Fusion_Manuscript.pdf). Manuscript under review at *Science of Remote Sensing*.

The [MIT license](LICENSE) covers the author's original source code. The manuscript, figures, imagery, upstream code and weights retain their respective rights and terms. See [third-party notices](LICENSES/THIRD_PARTY_NOTICES.md) and [software citation metadata](CITATION.cff).
