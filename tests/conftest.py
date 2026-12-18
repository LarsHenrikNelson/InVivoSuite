"""Shared pytest fixtures: a small synthetic HDF5 recording with an injected
gamma/theta LFP, spike trains with known templates, and a fake Kilosort
directory. Everything downstream (spike removal, CSD, spike-phase analysis)
can be tested without real recordings. The builders live in
`invivosuite.utils.testing` (single source of truth, shared with the docs
quickstarts); this file only wraps them as pytest fixtures.
"""

import numpy as np
import pytest

from invivosuite.acq import SpkLFPManager
from invivosuite.utils.testing import (
    AI_COEFFS,
    AI_FS,
    AI_NAMES,
    AI_N_SAMPLES,
    AI_TIMESTAMPS,
    CLUSTER0_CHAN,
    CLUSTER1_CHAN,
    FS,
    GAMMA_HZ,
    N_CHANS,
    N_SAMPLES,
    THETA_HZ,
    build_synthetic_dataset,
    write_synthetic_files,
    write_synthetic_files_streaming,
)


@pytest.fixture(scope="session")
def synthetic_dataset():
    return build_synthetic_dataset()


@pytest.fixture
def synthetic_path(tmp_path, synthetic_dataset):
    """HDF5 file + fake Kilosort directory on disk."""
    return write_synthetic_files(
        tmp_path / "synthetic.hdf5", tmp_path / "ks", synthetic_dataset
    )


@pytest.fixture
def synthetic_ai_path(tmp_path, synthetic_dataset):
    """HDF5 file built through the streaming creation path, with two analog
    input (AI) channels — sine waves as recorded from optogenetic stimulus
    drives — plus a fake Kilosort directory for the units-append tests."""
    return write_synthetic_files_streaming(
        tmp_path / "synthetic_ai.hdf5", tmp_path / "ks", synthetic_dataset
    )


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
    # The fixture stores Matlab-style 1-indexed spike times (see
    # invivosuite.utils.testing), so opt in to the 1-based -> 0-based
    # correction at load.
    manager.load_kilosort(ks_dir, matlab_indexing=True)
    manager.set_callback(lambda msg: None)
    return manager