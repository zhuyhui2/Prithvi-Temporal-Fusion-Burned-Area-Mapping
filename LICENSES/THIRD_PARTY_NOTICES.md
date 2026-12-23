# Third-Party Data and Model Notices

The root MIT license applies to Yuanhui Zhu's original source code only.
It does not replace upstream licenses for third-party code, data, imagery, or
weights, including fine-tuned weights derived from upstream models. Retain
upstream copyright and license notices. The inventory below is not a completed
redistribution audit or a blanket MIT license for every file in this package.

- HLS Burn Scars dataset: CC BY 4.0, DOI 10.57967/hf/0956.
- ImpactMesh-Fire source dataset: CC BY 4.0; retain ESA/Copernicus EMS attribution.
- NASA HLS imagery: NASA Earth science data-use policy applies.
- Prithvi-EO-2.0-300M and the published BurnScars model: Apache-2.0 upstream models.
- TerraTorch and other Python dependencies retain their upstream licenses.

Review the linked upstream repositories and data cards before public release.

## Source-license verification (2026-09-28)

This is a source-based release review, not legal advice or a certification of
every file's chain of title. Current upstream pages were checked; historical
download revisions and all copied-code origins have not been fully traced.

### Prithvi weights and TerraTorch

Both upstream model cards explicitly declare Apache-2.0:
- https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M
- https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars

The packaged Prithvi checkpoints are study-trained/fine-tuned derivatives, not
unmodified upstream weights. Their changes include task fine-tuning and, where
specified by the model configuration, temporal and physical-change modules.
The manifest and technical details identify the corresponding model variants.
Preserve upstream Apache-2.0 rights and notices; the root MIT license is not a
replacement license for these inherited weights. Apache-2.0 permits distribution
and modification subject to its conditions, including a license copy, retained
attribution, modification notices, and any applicable upstream NOTICE content.
See `APACHE-2.0.txt`. Do not imply IBM, NASA, or upstream author endorsement.

TerraTorch also uses Apache-2.0:
https://github.com/IBM/terratorch/blob/main/LICENSE
Installed dependencies are not themselves bundled environments. Any copied
dependency code still requires its own applicable attribution. A historical
revision-by-revision NOTICE and copied-source audit remains outstanding.

### HLS Burn Scars and new729

The source dataset card declares CC BY 4.0:
https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars
Credit: Christopher Phillips, Sujit Roy, Ankur Kumar, and Rahul Ramachandran,
HLS Foundation Burnscars Dataset (2023), https://doi.org/10.57967/hf/0956 .
The card identifies HLS imagery and MTBS-derived labels.

The released new729 collection is a filtered subset with reconstructed temporal
context and study-specific splits; it is not the unchanged original dataset.
Retain source attribution and the license link, and identify these modifications.
CC BY 4.0 permits sharing and adaptation, including commercial reuse, subject to
attribution and its other terms: https://creativecommons.org/licenses/by/4.0/ .

### ImpactMesh-derived labels and rebuilt HLS imagery

The ImpactMesh-Fire source card explicitly declares CC BY 4.0:
https://huggingface.co/datasets/ibm-esa-geospatial/ImpactMesh-Fire
Credit ImpactMesh (IBM, DLR, ESA Phi-lab) and its Copernicus EMS annotation source:
Copernicus Emergency Management Service, copyright European Union, 2012-2025
(as credited by the upstream dataset card), https://emergency.copernicus.eu/ .

The packaged HLS-30 m subset uses selected event locations/labels with newly
assembled HLS temporal imagery and reprojected labels; it is not a redistribution
of the complete original Sentinel-1/Sentinel-2/DEM collection. Selection,
reprojection and temporal reconstruction are study modifications. Retain the
CC BY 4.0 link and source credits for the derived labels. The source card's
DEM-specific license must not be generalized to these HLS-only image stacks.

### NASA HLS and negative evaluation samples

HLS distribution: https://hls.gsfc.nasa.gov/data-access-and-tools/
NASA use guidance:
https://www.earthdata.nasa.gov/engage/open-data-services-software/data-use-policy
NASA provides open access and requests citation; its guidance explicitly
preserves restrictions attached to non-NASA content. Do not label all mixed
NASA/Copernicus assets as MIT or assume every component is public domain.
Retain HLS source dates/product identifiers in the supplied provenance records.
Agriculture and non-burn stress masks are study evaluation annotations, not
official NASA labels. Their imagery remains subject to source data terms.

### Remaining limits before public release

The verified source licenses support redistribution with conditions; they do
not establish that all historical source notices have already been preserved.
Outstanding checks include exact upstream revision/NOTICE provenance, any
unrecorded copied code, and institutional rights in study-created annotations
and weights. No closed-source or noncommercial-only condition was found in the
principal model/dataset cards checked here. This statement is limited to those
sources and is not a blanket clearance of every package asset.

## U-TAE attribution and checkpoint provenance

Architecture reference: Vivien Sainte Fare Garnot and Loic Landrieu,
*Panoptic Segmentation of Satellite Image Time Series with Convolutional
Temporal Attention Networks*, ICCV 2021.
Official code and paper link: https://github.com/VSainteuf/utae-paps
Upstream license: https://github.com/VSainteuf/utae-paps/blob/main/LICENSE

The six `utae_*` entries in `models/MODEL_RELEASE_MANIFEST.csv` are locally
trained, validation-selected baseline checkpoints from this study, not weights
released by the U-TAE authors. The packaged training entry point constructs the
model without loading upstream U-TAE pretrained weights and selects a checkpoint
by validation IoU. It does not use a Prithvi backbone.

`code/utae/utae_model.py` is a compact local adaptation of the U-TAE design,
not an unchanged copy of the official implementation. Local differences include
six-band binary segmentation, GroupNorm/GELU convolution blocks, fixed temporal
stacks, and optional late-fused physical-change branches. Historical line-by-line
derivation is not established by the available records; no clean-room provenance
claim is made. The upstream copyright and full MIT notice are retained below
for upstream-derived material. This attribution does not establish the license
of unrelated datasets or weights in the package.

### Upstream U-TAE MIT notice

MIT License

Copyright (c) 2021 VSainteuf

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
