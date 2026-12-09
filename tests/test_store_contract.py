"""Contract tests: the same manager battery must produce identical results on
the HDF5 backend and the pure-NumPy `InMemoryStore` (via
`AcqManager.from_store`). This is the proof that the analysis layer is
format-agnostic — the seam the future NWB backend will implement against.
"""

import numpy as np
import pytest

from invivosuite.acq import SpkLFPManager
from invivosuite.acq.store import InMemoryStore

from .conftest import FS, N_CHANS


@pytest.fixture
def memory_manager(synthetic_dataset, synthetic_path):
    """`SpkLFPManager` on an `InMemoryStore`, configured like the HDF5
    `synthetic_manager` fixture."""
    _path, ks_dir = synthetic_path
    acqs, *_ = synthetic_dataset
    store = InMemoryStore(acqs, sample_rate=FS)
    manager = SpkLFPManager.from_store(store)
    manager.set_filter(
        "lfp",
        filter_type="butterworth_zero",
        order=4,
        highpass=0.5,
        lowpass=300,
        sample_rate=1000,
    )
    manager.set_filter(
        "spike",
        filter_type="butterworth_zero",
        order=4,
        highpass=300,
        sample_rate=FS,
    )
    manager.compute_virtual_ref("cmr", probe="all")
    manager.compute_virtual_ref("car", probe="all")
    manager.set_cwt(f0=4, f1=120, fn=60, scaling="log")
    manager.set_csd_geometry(np.arange(N_CHANS) * 50.0, probe="all")
    manager.set_channel_map(np.arange(N_CHANS), probe="all")
    manager.load_kilosort(ks_dir, matlab_indexing=True)
    manager.set_callback(lambda msg: None)
    return manager


def test_wideband_matches_hdf5(synthetic_manager, memory_manager):
    for ref_type in ("none", "cmr", "car"):
        hdf5 = synthetic_manager.acq(0, "wideband", ref_type=ref_type)
        memory = memory_manager.acq(0, "wideband", ref_type=ref_type)
        np.testing.assert_array_equal(hdf5, memory)


def test_lfp_pipeline_matches_hdf5(synthetic_manager, memory_manager):
    hdf5 = synthetic_manager.acq(3, "lfp", ref_type="none")
    memory = memory_manager.acq(3, "lfp", ref_type="none")
    np.testing.assert_array_equal(hdf5, memory)


def test_multichan_matches_hdf5(synthetic_manager, memory_manager):
    hdf5 = synthetic_manager.multichan_acq(
        "wideband", ref_type="cmr", map_channel=False
    )
    memory = memory_manager.multichan_acq(
        "wideband", ref_type="cmr", map_channel=False
    )
    np.testing.assert_array_equal(hdf5, memory)


def test_settings_and_metadata_match(synthetic_manager, memory_manager):
    assert synthetic_manager.get_filter("lfp") == memory_manager.get_filter("lfp")
    assert synthetic_manager.get_spectral_settings("cwt") == (
        memory_manager.get_spectral_settings("cwt")
    )
    assert synthetic_manager.start == memory_manager.start
    assert synthetic_manager.end == memory_manager.end
    assert synthetic_manager.shape == memory_manager.shape
    assert synthetic_manager.probes == memory_manager.probes
    assert synthetic_manager.sample_rate(0) == memory_manager.sample_rate(0)
    np.testing.assert_array_equal(
        synthetic_manager.virtual_ref("cmr", "all"),
        memory_manager.virtual_ref("cmr", "all"),
    )
    np.testing.assert_array_equal(
        synthetic_manager.probe_channels("all"),
        memory_manager.probe_channels("all"),
    )
    np.testing.assert_array_equal(
        synthetic_manager.channel_map("all"),
        memory_manager.channel_map("all"),
    )


def test_spike_times_match(synthetic_manager, memory_manager):
    for cid in (0, 1):
        np.testing.assert_array_equal(
            synthetic_manager.get_cluster_spike_times(cid),
            memory_manager.get_cluster_spike_times(cid),
        )


def test_memory_store_state_roundtrip():
    store = InMemoryStore(np.zeros((2, 10), dtype=np.int16))
    store.set_namespace("lfp", {"a": 1, "b": None, "c": "x"})
    assert store.get_namespace("lfp") == {"a": 1, "b": None, "c": "x"}
    assert store.get_namespace("missing") is None
    store.set_value("lfp_bursts", "tol", 0.5)
    assert store.get_value("lfp_bursts", "tol") == 0.5
    with pytest.raises(KeyError):
        store.get_value("lfp_bursts", "missing")
    store.set_data("csd", "all", np.arange(4.0))
    np.testing.assert_array_equal(store.get_data("csd", "all"), np.arange(4.0))
    with pytest.raises(AttributeError):
        store.get_data("missing", "all")
    store.set_window(3, 9)
    assert store.get_window() == (3, 9)
    store.set_probe("p0", [0, 2])
    np.testing.assert_array_equal(store.probe_channels("p0"), [0, 2])
    assert store.list_probes() == ["all", "p0"]
    store.set_virtual_ref("cmr", "all", np.ones(10))
    np.testing.assert_array_equal(store.virtual_ref("cmr", "all"), np.ones(10))


def test_hdf5_filter_none_sentinel_roundtrip(synthetic_manager):
    # None settings must read back as None through the HDF5 "None" sentinel.
    fdict = synthetic_manager.get_filter("lfp")
    assert fdict["high_width"] is None
    assert fdict["order"] == 4
