"""Tests for the YAML sidecar analysis-state backend.

`YamlState` keeps every analysis setting/result in a human-readable
``<recording>.invivo.yaml`` next to the recording: round-trip fidelity,
adoption of legacy in-file HDF5 state on first open, and persistence across
manager instances.
"""

import numpy as np
import pytest

from invivosuite.acq import AcqManager, SpkLFPManager
from invivosuite.acq.store import YamlState

from .conftest import FS, N_CHANS, N_SAMPLES


def test_scalar_and_none_roundtrip(tmp_path):
    state = YamlState(tmp_path / "rec.invivo.yaml")
    state.set_namespace(
        "lfp",
        {
            "order": 4,
            "highpass": 0.5,
            "high_width": None,
            "notch_filter": False,
            "window": "hann",
        },
    )
    namespace = state.get_namespace("lfp")
    assert namespace["order"] == 4
    assert isinstance(namespace["order"], int)
    assert namespace["highpass"] == 0.5
    assert namespace["high_width"] is None  # native null, no "None" sentinel
    assert namespace["notch_filter"] is False
    assert state.get_namespace("missing") is None
    assert state.get_value("lfp", "order") == 4
    with pytest.raises(KeyError):
        state.get_value("lfp", "missing")
    with pytest.raises(KeyError):
        state.get_value("missing", "order")
    with pytest.raises(KeyError):
        state.get_attrs("missing")


def test_data_roundtrip(tmp_path):
    state = YamlState(tmp_path / "rec.invivo.yaml")
    geometry = np.arange(N_CHANS, dtype=np.float32) * 50.0
    state.set_data("csd", "all", geometry)
    read_back = state.get_data("csd", "all")
    np.testing.assert_allclose(read_back, geometry)
    assert read_back.dtype == np.float64  # floats normalize to float64
    state.set_data("lfp_bursts", "3", np.array([10, 20, 30], dtype=np.int64))
    np.testing.assert_array_equal(state.get_data("lfp_bursts", "3"), [10, 20, 30])
    with pytest.raises(AttributeError):
        state.get_data("missing", "all")
    with pytest.raises(AttributeError):
        state.get_data("csd", "missing")


def test_window_roundtrip(tmp_path):
    state = YamlState(tmp_path / "rec.invivo.yaml")
    with pytest.raises(KeyError):
        state.get_window()
    state.set_window(5, 100)
    assert state.get_window() == (5, 100)


def test_yaml_manager_adopts_legacy_infile_state(synthetic_path):
    """Opening a legacy in-file recording with state="yaml" adopts its
    settings once; the in-file copies stay untouched as a readable record."""
    hdf5_path, _ks_dir = synthetic_path
    legacy = SpkLFPManager(hdf5_path)
    legacy.set_filter(
        "lfp",
        filter_type="butterworth_zero",
        order=4,
        highpass=0.5,
        lowpass=300,
        sample_rate=1000,
    )
    legacy.compute_virtual_ref("cmr", probe="all")  # recording-side (HDF5)
    legacy.set_cwt(f0=4, f1=120, fn=60, scaling="log")
    legacy.set_channel_map(np.arange(N_CHANS), probe="all")

    yaml_path = hdf5_path.with_suffix(".invivo.yaml")
    assert not yaml_path.exists()
    manager = SpkLFPManager(hdf5_path, state="yaml")
    assert yaml_path.exists()
    # Adopted in-file settings:
    assert manager.get_filter("lfp")["highpass"] == 0.5
    assert manager.get_filter("lfp")["high_width"] is None
    assert manager.get_spectral_settings("cwt")["f0"] == 4
    np.testing.assert_array_equal(manager.channel_map("all"), np.arange(N_CHANS))
    assert (manager.start, manager.end) == (0, N_SAMPLES)
    # Recording-side reads still go through the HDF5 store:
    np.testing.assert_allclose(
        manager.virtual_ref("cmr", "all"), legacy.virtual_ref("cmr", "all")
    )


def test_yaml_manager_persists_across_instances(synthetic_path):
    """Edits through a YAML-state manager persist and are independent of the
    legacy in-file copies."""
    hdf5_path, _ks_dir = synthetic_path
    legacy = SpkLFPManager(hdf5_path)
    legacy.set_filter("lfp", filter_type="butterworth_zero", order=4, sample_rate=1000)

    manager = SpkLFPManager(hdf5_path, state="yaml")
    manager.set_filter(
        "lfp", filter_type="butterworth_zero", order=8, highpass=1.0, sample_rate=1000
    )
    reopened = SpkLFPManager(hdf5_path, state="yaml")
    assert reopened.get_filter("lfp")["order"] == 8
    assert reopened.get_filter("lfp")["highpass"] == 1.0
    # The legacy HDF5 copy is untouched (still order=4):
    legacy_view = SpkLFPManager(hdf5_path)
    assert legacy_view.get_filter("lfp")["order"] == 4


def test_yaml_state_with_fresh_recording(tmp_path):
    """A recording created through a YAML-state manager gets its analysis
    window mirrored into the YAML and its settings persist."""
    from .conftest import build_recording

    rng = np.random.default_rng(0)
    acqs, *_ = build_recording(rng)
    path = tmp_path / "fresh.hdf5"
    manager = AcqManager(path, state="yaml")
    manager.create_hdf5_file(
        acqs=acqs,
        wb_channels=np.arange(N_CHANS),
        sample_rates=np.full(N_CHANS, FS),
        coeffs=np.ones(N_CHANS),
        timestamps=np.zeros(N_CHANS),
        units=np.array([b"uV"] * N_CHANS),
        enabled=np.ones(N_CHANS, dtype=np.int16),
        identifier="fresh",
    )
    assert (manager.start, manager.end) == (0, N_SAMPLES)
    manager.set_filter("lfp", order=4, highpass=0.5, sample_rate=1000)
    reopened = AcqManager(path, state="yaml")
    assert reopened.get_filter("lfp")["highpass"] == 0.5
    assert (reopened.start, reopened.end) == (0, N_SAMPLES)
    assert reopened.store.n_samples == N_SAMPLES


def test_explicit_yaml_state_instance(synthetic_path):
    """An `AnalysisState` instance is accepted directly as the state backend."""
    hdf5_path, _ks_dir = synthetic_path
    custom = YamlState(hdf5_path.with_name("custom-settings.yaml"))
    manager = SpkLFPManager(hdf5_path, state=custom)
    manager.state.set_value("lfp_bursts", "tol", 0.25)
    assert custom.get_value("lfp_bursts", "tol") == 0.25
    with pytest.raises(ValueError):
        SpkLFPManager(hdf5_path, state="nonsense")
