"""Format-neutral container and loaders for spike-sorted output.

`SpkData` is the contract between a spike sorter and the analysis classes:
`SpkManager` holds exactly these arrays as attributes. `KilosortLoader`
ingests a Kilosort output directory (preserving all historical side effects,
like auto-creating `accepted_units.npy`); an NWB `Units` loader will produce
the same container later (see `roadmap/nwb-support.md`).

Spike times are sample indices into the wideband recording (0-based).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from send2trash import send2trash

LoadType = Literal["r+", "r", "w+", "c", "memory"]


@dataclass
class SpkData:
    """Sorted-spike arrays, one value per loaded file."""

    spike_times: np.ndarray
    spike_clusters: np.ndarray
    spike_templates: np.ndarray
    templates: np.ndarray
    amplitudes: np.ndarray
    waveforms: np.ndarray
    accepted_units: np.ndarray
    celltypes: list


class KilosortLoader:
    """Loads Kilosort output files from a directory into `SpkData`."""

    def __init__(self, directory: str | Path, callback=print):
        self.directory = Path(directory)
        self.callback = callback

    def load(
        self, load_type: LoadType = "r+", matlab_indexing: bool = False
    ) -> SpkData:
        """Load every Kilosort file, creating missing bookkeeping files.

        Args:
            load_type: ``np.load`` mmap mode, or ``"memory"`` to copy.
            matlab_indexing: Subtract 1 from spike times (MATLAB Kilosort
                output is 1-based; Kilosort 4 is already 0-based).
        """
        templates = self.load_templates(load_type)
        spike_templates = self.load_spike_templates(load_type)
        spike_clusters = self.load_spike_clusters(load_type)
        spike_times = self.load_spike_times(matlab_indexing)
        amplitudes = self.load_amplitudes(load_type)
        waveforms = self.load_waveforms(load_type)
        n_clusters = np.unique(spike_clusters).size
        accepted_units = self.load_accepted_units(load_type, n_clusters)
        celltypes = self.load_celltypes(n_clusters)
        return SpkData(
            spike_times=spike_times,
            spike_clusters=spike_clusters,
            spike_templates=spike_templates,
            templates=templates,
            amplitudes=amplitudes,
            waveforms=waveforms,
            accepted_units=accepted_units,
            celltypes=celltypes,
        )

    def load_templates(self, load_type: LoadType = "r+"):
        temp_path = self.directory / "templates.npy"
        if temp_path.exists():
            if load_type == "memory":
                return np.array(np.load(temp_path, "r"))
            return np.load(temp_path, load_type)
        return np.zeros((0, 0, 0))

    def load_spike_templates(self, load_type: LoadType = "r+"):
        mode = "r" if load_type == "memory" else load_type
        spike_templates = np.load(self.directory / "spike_templates.npy", mode)
        if spike_templates.ndim == 2:
            # Kilosort 4 may save shape (n, 2). Flattening would interleave the
            # columns, so keep the first column (the template id of each spike).
            if spike_templates.shape[1] > 1:
                self.callback(
                    "spike_templates.npy has shape "
                    f"{spike_templates.shape}; using the first column."
                )
            spike_templates = spike_templates[:, 0]
        else:
            spike_templates = spike_templates.flatten()
        if load_type == "memory" or spike_templates.base is not None:
            # A column slice is a strided view, make it a contiguous array.
            spike_templates = np.array(spike_templates)
        return spike_templates

    def load_spike_clusters(self, load_type: LoadType = "r+"):
        if load_type == "memory":
            return np.array(
                np.load(self.directory / "spike_clusters.npy", "r").flatten()
            )
        return np.load(self.directory / "spike_clusters.npy", load_type).flatten()

    def load_spike_times(self, matlab_indexing: bool = False):
        # Always copied into memory. Kilosort 4 spike times are 0-based; only
        # MATLAB kilosort output is 1-based and needs 1 subtracted.
        spike_times = np.array(
            np.load(self.directory / "spike_times.npy", "r").flatten()
        )
        if matlab_indexing:
            spike_times -= 1
        n_neg = int(np.count_nonzero(spike_times < 0))
        if n_neg > 0:
            self.callback(
                f"Warning: {n_neg} spikes have negative sample indices. They are kept "
                "but skipped during waveform extraction."
            )
        return spike_times

    def load_amplitudes(self, load_type: LoadType = "r+"):
        if load_type == "memory":
            return np.array(
                np.load(self.directory / "amplitudes.npy", "r").flatten()
            )
        return np.load(self.directory / "amplitudes.npy", load_type).flatten()

    def load_waveforms(self, load_type: LoadType = "r+"):
        temp_path = self.directory / "_phy_spikes_subset.waveforms.npy"
        if temp_path.exists():
            if load_type == "memory":
                return np.array(np.load(temp_path, "r"))
            return np.load(temp_path, load_type)
        empty = np.zeros((0, 0, 0))
        np.save(temp_path, empty)
        return np.load(temp_path, "r+")

    def load_accepted_units(self, load_type: LoadType = "r+", n_clusters: int = 0):
        temp_path = self.directory / "accepted_units.npy"
        if temp_path.exists():
            if load_type == "memory":
                accepted_units = np.load(temp_path, "r")
            else:
                accepted_units = np.load(temp_path, load_type)
        else:
            accepted_units = np.zeros(n_clusters, dtype=bool)
            accepted_units[:] = True
            np.save(temp_path, accepted_units)
            accepted_units = np.load(temp_path, "r")

        if accepted_units.size != n_clusters:
            accepted_units = np.zeros(n_clusters, dtype=bool)
            accepted_units[:] = True
            np.save(temp_path, accepted_units)
            accepted_units = np.load(temp_path, "r")
        return accepted_units

    def load_celltypes(self, n_clusters: int = 0):
        temp_path = self.directory / "celltype.csv"
        if temp_path.exists():
            return np.loadtxt(temp_path, delimiter="\t", dtype=str)
        return [None] * n_clusters


def remove_ks_file(directory: str | Path, file_ending):
    """Send2Trash a Kilosort file so export methods can rewrite it."""
    temp_path = Path(directory) / file_ending
    if temp_path.exists():
        send2trash(str(temp_path))
