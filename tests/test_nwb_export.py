"""NWB export tests (optional pynwb dependency; skipped when absent).

`export_nwb` converts a homebrew HDF5 recording to NWB: the wideband
channels become an `ElectricalSeries` streamed block-by-block (peak memory
is one block) and the analog-input (AI) channels — e.g. optogenetic laser
drives — become one `TimeSeries` per channel in ``acquisition``.
`add_kilosort_units` appends Kilosort output to the written file after
spike sorting.
"""

from datetime import datetime, timezone

import numpy as np
import pytest

pytest.importorskip("pynwb")

from pynwb import NWBHDF5IO  # noqa: E402

from invivosuite.acq import (  # noqa: E402
    AcqManager,
    InMemoryStore,
    add_kilosort_units,
    export_nwb,
)

from .conftest import (  # noqa: E402
    AI_COEFFS,
    AI_FS,
    AI_NAMES,
    AI_TIMESTAMPS,
    FS,
    N_CHANS,
    N_SAMPLES,
)


def _read_export(path):
    """Extract plain values from an NWB file (datasets copied before close)."""
    with NWBHDF5IO(str(path), "r") as io:
        nwbfile = io.read()
        series = nwbfile.acquisition["wideband"]
        out = {
            "data": np.asarray(series.data[()]),
            "rate": float(series.rate),
            "starting_time": float(series.starting_time),
            "conversion": float(series.conversion),
            "offset": float(series.offset),
            "channel_conversion": np.asarray(series.channel_conversion[()]),
            "n_electrodes": len(nwbfile.electrodes.id),
            "electrode_columns": list(nwbfile.electrodes.colnames),
            "identifier": str(nwbfile.identifier),
            "session_start_time": nwbfile.session_start_time,
            "ai": {},
        }
        if nwbfile.subject is not None:
            out["subject"] = {
                "subject_id": nwbfile.subject.subject_id,
                "sex": nwbfile.subject.sex,
                "genotype": nwbfile.subject.genotype,
            }
        for name, ts in nwbfile.acquisition.items():
            if name == "wideband":
                continue
            out["ai"][name] = {
                "data": np.asarray(ts.data[()]),
                "rate": float(ts.rate),
                "starting_time": float(ts.starting_time),
                "conversion": float(ts.conversion),
                "unit": str(ts.unit),
            }
    return out

def test_export_wideband_roundtrip(tmp_path, synthetic_ai_path):
    hdf5_path, _ks_dir, _ais = synthetic_ai_path
    nwb_path = export_nwb(hdf5_path, tmp_path / "out.nwb", block_samples=1000)
    result = _read_export(nwb_path)
    manager = AcqManager(hdf5_path)
    acqs = manager.store.read_raw(None)
    manager.close()
    np.testing.assert_array_equal(result["data"], acqs.T)
    assert result["data"].dtype == np.int16
    assert result["rate"] == FS
    assert result["starting_time"] == 0.0
    assert result["conversion"] == 1.0
    assert result["offset"] == 0.0
    np.testing.assert_allclose(
        result["channel_conversion"], np.ones(N_CHANS) * 1e-6
    )
    assert result["n_electrodes"] == N_CHANS
    assert "wb_channel" in result["electrode_columns"]
    assert "invivo_mean_v" in result["electrode_columns"]


def test_export_analog_signals_roundtrip(tmp_path, synthetic_ai_path):
    hdf5_path, _ks_dir, ais = synthetic_ai_path
    nwb_path = export_nwb(hdf5_path, tmp_path / "out.nwb")
    result = _read_export(nwb_path)
    assert set(result["ai"]) == {n.decode("ascii") for n in AI_NAMES}
    first = result["ai"]["AI0-BlueLaser"]
    np.testing.assert_array_equal(first["data"], ais[0])
    assert first["conversion"] == AI_COEFFS[0]
    assert first["rate"] == AI_FS
    assert first["starting_time"] == AI_TIMESTAMPS[0]
    assert first["unit"] == "V"
    second = result["ai"]["AI1-RedLaser"]
    np.testing.assert_array_equal(second["data"], ais[1])
    assert second["conversion"] == AI_COEFFS[1]
    assert second["starting_time"] == AI_TIMESTAMPS[1]


def test_export_without_analog_channels(tmp_path, synthetic_path):
    hdf5_path, _ks_dir = synthetic_path
    nwb_path = export_nwb(hdf5_path, tmp_path / "out.nwb")
    result = _read_export(nwb_path)
    assert result["ai"] == {}
    np.testing.assert_array_equal(
        result["data"], AcqManager(hdf5_path).store.read_raw(None).T
    )


def test_export_analog_name_fallback(tmp_path):
    path = tmp_path / "nonames.hdf5"
    manager = AcqManager(path)
    manager.create_hdf5_file(
        acqs=np.zeros((2, 10), np.int16),
        wb_channels=np.arange(2),
        sample_rates=np.full(2, 100.0),
        coeffs=np.ones(2),
        timestamps=np.zeros(2),
        units=np.array([b"uV"] * 2),
        enabled=np.ones(2, np.int16),
        identifier="nonames",
    )
    manager.store.set_data(
        "ai", "acq", np.arange(20, dtype=np.int16).reshape(2, 10)
    )
    manager.store.set_data("ai", "fs", np.array([100.0, 100.0]))
    manager.store.set_data("ai", "coeffs", np.array([1.0, 2.0]))
    manager.store.set_data("ai", "units", np.array([b"V", b"V"]))
    manager.store.set_data("ai", "timestamps", np.array([0.0, 1.0]))
    manager.close()
    nwb_path = export_nwb(path, tmp_path / "out.nwb")
    result = _read_export(nwb_path)
    assert set(result["ai"]) == {"AI0", "AI1"}
    assert result["ai"]["AI1"]["conversion"] == 2.0
    assert result["ai"]["AI1"]["starting_time"] == 1.0


def test_export_streaming_block_equivalence(tmp_path, synthetic_ai_path):
    hdf5_path, _ks_dir, _ais = synthetic_ai_path
    small = _read_export(
        export_nwb(
            hdf5_path,
            tmp_path / "small.nwb",
            block_samples=401,  # 160000 = 399*401 + 1: ragged final block
            overwrite=True,
        )
    )
    large = _read_export(
        export_nwb(
            hdf5_path,
            tmp_path / "large.nwb",
            block_samples=N_SAMPLES,
            overwrite=True,
        )
    )
    np.testing.assert_array_equal(small["data"], large["data"])

def test_export_from_in_memory_store(tmp_path):
    acqs = np.arange(1500, dtype=np.int16).reshape(3, 500)
    manager = AcqManager.from_store(InMemoryStore(acqs, sample_rate=1000.0))
    nwb_path = manager.export_nwb(tmp_path / "mem.nwb")
    result = _read_export(nwb_path)
    np.testing.assert_array_equal(result["data"], acqs.T)
    assert result["rate"] == 1000.0
    assert result["ai"] == {}
    assert result["n_electrodes"] == 3


def test_export_file_metadata(tmp_path, synthetic_ai_path):
    hdf5_path, _ks_dir, _ais = synthetic_ai_path
    manager = AcqManager(hdf5_path)
    manager.set_file_attr("date", "2023_02_17")
    manager.set_file_attr("sex", "M")
    manager.set_file_attr("id", "M123")
    manager.set_file_attr("genotype", "WT")
    manager.close()
    nwb_path = export_nwb(hdf5_path, tmp_path / "out.nwb")
    result = _read_export(nwb_path)
    assert result["identifier"] == "M123"
    assert result["session_start_time"] == datetime(
        2023, 2, 17, tzinfo=timezone.utc
    )
    assert result["subject"]["subject_id"] == "M123"
    assert result["subject"]["sex"] == "M"
    assert result["subject"]["genotype"] == "WT"


def test_export_refuses_overwrite(tmp_path, synthetic_path):
    hdf5_path, _ks_dir = synthetic_path
    nwb_path = export_nwb(hdf5_path, tmp_path / "out.nwb")
    with pytest.raises(FileExistsError):
        export_nwb(hdf5_path, nwb_path)
    export_nwb(hdf5_path, nwb_path, overwrite=True)


def test_export_uniform_rate_assert(tmp_path):
    path = tmp_path / "mixed.hdf5"
    manager = AcqManager(path)
    manager.create_hdf5_file(
        acqs=np.zeros((2, 10), np.int16),
        wb_channels=np.arange(2),
        sample_rates=np.array([1000.0, 2000.0]),
        coeffs=np.ones(2),
        timestamps=np.zeros(2),
        units=np.array([b"uV"] * 2),
        enabled=np.ones(2, np.int16),
        identifier="mixed",
    )
    manager.close()
    with pytest.raises(ValueError, match="uniform rate"):
        export_nwb(path, tmp_path / "out.nwb")


def test_manager_export_nwb_default_path(tmp_path, synthetic_path):
    hdf5_path, _ks_dir = synthetic_path
    manager = AcqManager(hdf5_path)
    nwb_path = manager.export_nwb()
    assert nwb_path == hdf5_path.with_suffix(".nwb")
    assert nwb_path.exists()


def test_add_kilosort_units(tmp_path, synthetic_ai_path, synthetic_dataset):
    hdf5_path, ks_dir, _ais = synthetic_ai_path
    nwb_path = export_nwb(hdf5_path, tmp_path / "out.nwb")
    _acqs, spike_times, spike_clusters, amplitudes, templates = (
        synthetic_dataset
    )
    add_kilosort_units(nwb_path, ks_dir, matlab_indexing=True)
    with NWBHDF5IO(str(nwb_path), "r") as io:
        nwbfile = io.read()
        units = nwbfile.units
        colnames = list(units.colnames)
        n_units = len(units.id)
        spike_time_rows = [np.asarray(row) for row in units["spike_times"][:]]
        template_ids = [int(t) for t in units["template_id"][:]]
        waveform_means = [np.asarray(w) for w in units["waveform_mean"][:]]
        amplitudes_col = [float(a) for a in units["amplitude"][:]]
        accepted_col = [bool(a) for a in units["accepted"][:]]
    clusters = np.unique(spike_clusters)
    assert n_units == clusters.size
    assert "template_id" in colnames
    assert "waveform_mean" in colnames
    for row, cluster in enumerate(clusters):
        expected = spike_times[spike_clusters == cluster].astype(float) / FS
        np.testing.assert_allclose(
            np.sort(spike_time_rows[row]),
            np.sort(expected),
            rtol=0,
            atol=1e-9,
        )
        assert template_ids[row] == cluster
        np.testing.assert_allclose(
            waveform_means[row], templates[cluster], rtol=1e-6
        )
        assert amplitudes_col[row] == pytest.approx(
            float(np.mean(amplitudes[spike_clusters == cluster]))
        )
        assert accepted_col[row] is True
    with pytest.raises(ValueError, match="Units table"):
        add_kilosort_units(nwb_path, ks_dir, matlab_indexing=True)

