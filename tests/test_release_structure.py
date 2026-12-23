from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_model_and_config_counts():
    assert len(list((ROOT / "models/local_28_models").glob("*/model.ckpt"))) == 28
    assert len(list((ROOT / "configs/templates/local_matrix").glob("*.yaml"))) == 28
    assert len(list((ROOT / "configs/templates/reference").glob("*.yaml"))) == 1


def test_new729_four_file_contract():
    samples = ROOT / "data/new729/Samples"
    masks = sorted(samples.glob("*.mask.tif"))
    assert len(masks) == 729
    for mask in masks:
        stem = mask.name.removesuffix(".mask.tif")
        assert (samples / f"{stem}_merged.tif").is_file()
        assert (samples / f"{stem}_merged_t-1.tif").is_file()
        assert (samples / f"{stem}_merged_t+1.tif").is_file()


def test_external_sample_counts():
    expected = {
        "impactmesh_hls30m_v2": 50,
        "agriculture_harvest_negative": 26,
        "hls_nonburn_stress": 38,
    }
    for name, count in expected.items():
        masks = list((ROOT / f"data/{name}/Samples").glob("*.mask.tif"))
        assert len(masks) == count
