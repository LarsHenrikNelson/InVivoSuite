"""Shared pytest fixtures: a small synthetic HDF5 recording with an injected
gamma/theta LFP, spike trains with known templates, and a fake Kilosort
directory. Everything downstream (spike removal, CSD, spike-phase analysis)
can be tested without real recordings. Generation lives in
`invivosuite.functions.simulation.laminar_sim` (single source of truth).
"""

import numpy as np
import pytest

from invivosuite.acq import AcqManager, SpkLFPManager
from invivosuite.functions.simulation.laminar_sim import build_laminar_recording

FS = 40_000
N_CHANS = 8
N_SAMPLES = FS * 4
GAMMA_HZ = 60.0
THETA_HZ = 8.0
CLUSTER0_CHAN = 4
CLUSTER1_CHAN = 2


def build_recording(rng):
    """(n_chans, n_samples) int16 acquisition matrix with LFP + injected
    spikes, plus the bookkeeping arrays."""
    data = build_laminar_recording(
        n_chans=N_CHANS,
        fs=FS,
        duration_s=N_SAMPLES / FS,
        gamma_hz=GAMMA_HZ,
        theta_hz=THETA_HZ,
        gamma_phase_per_chan=1.0,
        spike_rates=(20.0, 8.0),
        cluster_channels=[CLUSTER0_CHAN, CLUSTER1_CHAN],
        seed=42,
    )
    return (
        data["acqs"],
        data["spike_times"],
        data["spike_clusters"],
        data["amplitudes"],
        data["templates"],
    )


@pytest.fixture(scope="session")
def synthetic_dataset():
    rng = np.random.default_rng(42)
    return build_recording(rng)



@pytest.fixture
def synthetic_path(tmp_path, synthetic_dataset):
    """HDF5 file + fake Kilosort directory on disk."""
    acqs, spike_times, spike_clusters, amplitudes, templates = synthetic_dataset
    hdf5_path = tmp_path / "synthetic.hdf5"
    ks_dir = tmp_path / "ks"
    ks_dir.mkdir()
    manager = AcqManager(hdf5_path)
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
    # Identity channel map: multichan_acq reads it even when map_channel=False.
    manager.set_channel_map(np.arange(N_CHANS), probe="all")
    # Kilosort files. NOTE: spike_times are stored 1-indexed (Matlab style);
    # SpkManager subtracts 1 at load time when `matlab_indexing=True` (opted
    # into in the synthetic_manager fixture below; the default False is correct
    # for Kilosort 4, whose spike times are already 0-based).
    np.save(ks_dir / "spike_times.npy", (spike_times + 1).astype(np.int64))
    np.save(ks_dir / "spike_clusters.npy", spike_clusters)
    np.save(ks_dir / "spike_templates.npy", spike_clusters)  # 1 template per cluster map
    np.save(ks_dir / "templates.npy", templates)
    np.save(ks_dir / "amplitudes.npy", amplitudes)
    return hdf5_path, ks_dir


AI_FS = 1000.0
AI_N_SAMPLES = 4000
AI_COEFFS = (0.5, 0.25)
AI_TIMESTAMPS = (0.0, 0.25)
AI_NAMES = (b"AI0-BlueLaser", b"AI1-RedLaser")


@pytest.fixture
def synthetic_ai_path(tmp_path, synthetic_dataset):
    """HDF5 file built through the streaming creation path, with two analog
    input (AI) channels — sine waves as recorded from optogenetic stimulus
    drives — plus a fake Kilosort directory for the units-append tests."""
    acqs, spike_times, spike_clusters, amplitudes, templates = synthetic_dataset
    hdf5_path = tmp_path / "synthetic_ai.hdf5"
    ks_dir = tmp_path / "ks"
    ks_dir.mkdir()
    manager = AcqManager(hdf5_path)
    store = manager.store
    store.create(
        acqs=None,
        wb_channels=np.arange(N_CHANS),
        n_samples=N_SAMPLES,
        identifier="synthetic-ai",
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
    t = np.arange(AI_N_SAMPLES) / AI_FS
    ais = np.stack(
        [
            np.sin(2 * np.pi * 10.0 * t) * 1000.0,
            np.sin(2 * np.pi * 500.0 * t) * 1000.0,
        ]
    ).astype(np.int16)
    store.write_ai_channel(0, ais[0], n_channels=ais.shape[0])
    store.write_ai_channel(1, ais[1])
    store.set_ai_metadata(
        fs=np.full(ais.shape[0], AI_FS),
        coeffs=np.asarray(AI_COEFFS),
        units=np.array([b"V"] * ais.shape[0]),
        timestamps=np.asarray(AI_TIMESTAMPS),
        names=np.asarray(AI_NAMES),
    )
    # Kilosort files. NOTE: spike_times are stored 1-indexed (Matlab style);
    # matlab_indexing=True converts them at load (see synthetic_path).
    np.save(ks_dir / "spike_times.npy", (spike_times + 1).astype(np.int64))
    np.save(ks_dir / "spike_clusters.npy", spike_clusters)
    np.save(ks_dir / "spike_templates.npy", spike_clusters)
    np.save(ks_dir / "templates.npy", templates)
    np.save(ks_dir / "amplitudes.npy", amplitudes)
    return hdf5_path, ks_dir, ais


@pytest.fixture
def synthetic_manager(tmp_path, synthetic_path):
    """Loaded SpkLFPManager (the full spike + LFP analysis stack) with filter
    settings and virtual references ready."""
    hdf5_path, ks_dir = synthetic_path
    manager = SpkLFPManager(hdf5_path)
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
    # CWT settings for the spike-phase machinery (fs supplied at use time).
    manager.set_cwt(f0=4, f1=120, fn=60, scaling="log")
    # Default CSD geometry: a linear probe with 50 um contacts.
    manager.set_csd_geometry(np.arange(N_CHANS) * 50.0, probe="all")
    # The fixture stores Matlab-style 1-indexed spike times (see synthetic_path),
    # so opt in to the 1-based -> 0-based correction at load.
    manager.load_kilosort(ks_dir, matlab_indexing=True)
    manager.set_callback(lambda msg: None)
    return manager
