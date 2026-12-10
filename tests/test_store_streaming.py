"""Streaming (memory-bounded) creation of homebrew HDF5 recordings.

`HDF5Store.create(acqs=None, n_samples=...)` preallocates the acquisition
dataset so recordings can be converted one channel at a time (peak memory =
one channel, e.g. during PL2 conversion); the result must be
indistinguishable from the classic full-array path.
"""

import h5py
import numpy as np
import pytest

from invivosuite.acq import AcqManager
from invivosuite.acq.store import HDF5Store

from .conftest import FS, N_CHANS, N_SAMPLES


def _write_streaming(path, acqs):
    manager = AcqManager(path)
    store = manager.store
    store.create(
        acqs=None,
        wb_channels=np.arange(N_CHANS),
        n_samples=N_SAMPLES,
        identifier="synthetic",
    )
    for channel in range(N_CHANS):
        store.write_channel(channel, acqs[channel])
    store.set_recording_metadata(
        wb_channels=np.arange(N_CHANS),
        sample_rates=np.full(N_CHANS, FS),
        coeffs=np.ones(N_CHANS),
        timestamps=np.zeros(N_CHANS),
        units=np.array([b"uV"] * N_CHANS),
        enabled=np.ones(N_CHANS, dtype=np.int16),
    )
    store.compute_means()
    return store


def _write_full(path, acqs):
    manager = AcqManager(path)
    manager.create_hdf5_file(
        acqs=acqs,
        wb_channels=np.arange(N_CHANS),
        sample_rates=np.full(N_CHANS, FS),
        coeffs=np.ones(N_CHANS),
        timestamps=np.zeros(N_CHANS),
        units=np.array([b"uV"] * N_CHANS),
        enabled=np.ones(N_CHANS, dtype=np.int16),
        identifier="synthetic",
    )
    return manager.store


def test_streaming_creation_matches_full_array(tmp_path, synthetic_dataset):
    (acqs, *_rest) = synthetic_dataset
    streaming = _write_streaming(tmp_path / "streaming.hdf5", acqs)
    full = _write_full(tmp_path / "full.hdf5", acqs)
    with h5py.File(streaming.path, "r") as a, h5py.File(full.path, "r") as b:
        for name in (
            "acqs",
            "coeffs",
            "sample_rate",
            "timestamps",
            "units",
            "enabled",
            "wb_channels",
            "means",
        ):
            np.testing.assert_array_equal(a[name][()], b[name][()])
        assert a.attrs["id"] == b.attrs["id"]
        assert a.attrs["start"] == b.attrs["start"]
        assert a.attrs["end"] == b.attrs["end"]


def test_streaming_write_channel_length_guard(tmp_path, synthetic_dataset):
    (acqs, *_rest) = synthetic_dataset
    store = _write_streaming(tmp_path / "s.hdf5", acqs)
    with pytest.raises(ValueError):
        store.write_channel(0, acqs[0][:-5])


def test_streaming_requires_n_samples(tmp_path):
    store = HDF5Store(tmp_path / "x.hdf5")
    with pytest.raises(ValueError):
        store.create(acqs=None, wb_channels=np.arange(2))


def test_streaming_rejects_ai_tuple(tmp_path):
    store = HDF5Store(tmp_path / "x.hdf5")
    with pytest.raises(ValueError):
        store.create(
            acqs=None,
            wb_channels=np.arange(2),
            n_samples=10,
            ai=(
                np.zeros((1, 10), np.int16),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1, dtype="S4"),
                np.zeros(1),
            ),
        )


def test_write_ai_channel_creates_group(tmp_path):
    store = HDF5Store(tmp_path / "x.hdf5")
    store.create(acqs=None, wb_channels=np.arange(2), n_samples=10, identifier="x")
    store.write_ai_channel(0, np.arange(5, dtype=np.int16), n_channels=2)
    store.write_ai_channel(1, np.arange(5, dtype=np.int16) * 2)
    np.testing.assert_array_equal(store.get_data("ai", "acq")[0], np.arange(5))
    np.testing.assert_array_equal(
        store.get_data("ai", "acq")[1], np.arange(5) * 2
    )
    with pytest.raises(ValueError):
        store.write_ai_channel(0, np.arange(7, dtype=np.int16))


def test_full_array_create_requires_metadata(tmp_path):
    store = HDF5Store(tmp_path / "x.hdf5")
    with pytest.raises(ValueError):
        store.create(
            acqs=np.zeros((2, 10), np.int16),
            wb_channels=np.arange(2),
        )
