"""Manager-level smoke test for compute_sttc on the synthetic fixture."""

import numpy as np


def test_compute_sttc_synthetic_smoke(synthetic_manager):
    data = synthetic_manager.compute_sttc(dt=10.0, output_type="ms", fs=40000.0)
    n_pairs = data["sttc"].size
    assert n_pairs >= 1
    for key in (
        "cluster1_id",
        "cluster2_id",
        "cluster1_size",
        "cluster2_size",
        "1_dt_2",
        "2_dt_1",
        "1_before_2",
        "2_before_1",
    ):
        assert data[key].shape == (n_pairs,)
    # the synthetic units are far too sparse for tile saturation at 10 ms,
    # so every coefficient must be a finite number in the admissible range
    assert np.isfinite(data["sttc"]).all()
    assert ((data["sttc"] >= -1.0) & (data["sttc"] <= 1.0)).all()
    # the coincidence diagnostics never exceed their train sizes
    assert (data["1_dt_2"] <= data["cluster1_size"]).all()
    assert (data["2_dt_1"] <= data["cluster2_size"]).all()
