"""Synthetic recording builders shared by the test suite and the docs.

Everything here is plain NumPy plus the package's own HDF5 writer, so the
synthetic data used by the pytest fixtures (``tests/conftest.py`` wraps these
builders) and the documentation quickstarts comes from one single source of
truth: `invivosuite.functions.simulation.laminar_sim`.

No pytest import on purpose — these functions must work outside a test run.
"""

from pathlib import Path
from typing import cast

import numpy as np

from ..acq import AcqManager
from ..acq.store import HDF5Store
from ..functions.simulation.laminar_sim import build_laminar_recording

FS = 40_000
N_CHANS = 8
N_SAMPLES = FS * 4
GAMMA_HZ = 60.0
THETA_HZ = 8.0
CLUSTER0_CHAN = 4
CLUSTER1_CHAN = 2

AI_FS = 1000.0
AI_N_SAMPLES = 4000
AI_COEFFS = (0.5, 0.25)
AI_TIMESTAMPS = (0.0, 0.25)
AI_NAMES = (b"AI0-BlueLaser", b"AI1-RedLaser")


def build_synthetic_dataset() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Contaminated wideband recording with injected spikes + bookkeeping.

    Returns
    -------
    (acqs, spike_times, spike_clusters, amplitudes, templates) :
        ``acqs`` int16 (n_chans, n_samples); ``spike_times`` zero-based
        sample indices; ``templates`` (n_templates, 82, n_chans) — one
        template per cluster, matching ``spike_clusters``.
    """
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


def _write_kilosort(
    ks_dir: Path,
    spike_times: np.ndarray,
    spike_clusters: np.ndarray,
    templates: np.ndarray,
    amplitudes: np.ndarray,
) -> None:
    """Fake Kilosort directory. NOTE: spike_times are stored 1-indexed
    (Matlab style); load with ``matlab_indexing=True`` (the default
    ``False`` is correct for Kilosort 4, whose times are already 0-based)."""
    ks_dir.mkdir(parents=True, exist_ok=True)
    np.save(ks_dir / "spike_times.npy", (spike_times + 1).astype(np.int64))
    np.save(ks_dir / "spike_clusters.npy", spike_clusters)
    np.save(ks_dir / "spike_templates.npy", spike_clusters)  # 1 template per cluster
    np.save(ks_dir / "templates.npy", templates)
    np.save(ks_dir / "amplitudes.npy", amplitudes)


def write_synthetic_files(
    hdf5_path: str | Path,
    ks_dir: str | Path,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[Path, Path]:
    """Create the synthetic HDF5 recording + fake Kilosort directory.

    The HDF5 is written through ``AcqManager.create_hdf5_file`` (single-shot
    path) with an identity channel map, matching the historical fixture.
    """
    acqs, spike_times, spike_clusters, amplitudes, templates = dataset
    hdf5_path = Path(hdf5_path)
    ks_dir = Path(ks_dir)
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
    _write_kilosort(ks_dir, spike_times, spike_clusters, templates, amplitudes)
    return hdf5_path, ks_dir


def write_synthetic_files_streaming(
    hdf5_path: str | Path,
    ks_dir: str | Path,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[Path, Path, np.ndarray]:
    """Create the synthetic recording through the streaming creation path,
    with two analog-input (AI) channels — sine waves as recorded from
    optogenetic stimulus drives — plus the fake Kilosort directory.

    Returns
    -------
    (hdf5_path, ks_dir, ais) :
        ``ais`` is the int16 (n_ai, n_samples) AI matrix written to the file.
    """
    acqs, spike_times, spike_clusters, amplitudes, templates = dataset
    hdf5_path = Path(hdf5_path)
    ks_dir = Path(ks_dir)
    manager = AcqManager(hdf5_path)
    # Streaming-creation API lives on the HDF5 backend specifically.
    store = cast(HDF5Store, manager.store)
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
    # Identity channel map (same as write_synthetic_files): multichan_acq
    # reads it even when map_channel=False.
    manager.set_channel_map(np.arange(N_CHANS), probe="all")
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
    _write_kilosort(ks_dir, spike_times, spike_clusters, templates, amplitudes)
    return hdf5_path, ks_dir, ais