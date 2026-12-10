"""HDF5 backend for the homebrew InVivoSuite recording format.

This module (with the rest of ``invivosuite.acq.store``) is the only place in
the package that imports h5py or knows the on-disk schema. Schema of the
homebrew format:

- Root datasets: ``acqs`` (n_chans x n_samples int16), ``coeffs`` (per-channel
  scale), ``means`` (per-channel DC offset of ``acqs * coeffs``),
  ``sample_rate`` (per channel), ``timestamps`` (first-sample time per
  channel), ``units``, ``enabled``, ``wb_channels``.
- Root attrs: ``id``, ``start``/``end`` (the analysis window), plus arbitrary
  user metadata (``date``, ``sex``, ... written by setup scripts).
- Groups: ``probes/<name>`` = ``[chan0, chan1)`` ranges;
  ``channel_maps/<probe>``; ``cmr/<probe>`` and ``car/<probe>`` reference
  traces; ``spike``/``lfp`` filter settings as attrs; analysis groups
  (``lfp_bursts/<channel>``, ``freq_bands``, ``csd/<probe>``, spectral
  settings such as ``cwt``/``welch``, ``whitening_matrix/<probe>``, ``ai``).

Missing scalar settings are stored as the string sentinels ``"None"``
(legacy ``set_filter``) or ``"none"`` (legacy spectral settings); namespace
reads decode both back to ``None``.

Pure reads open the file in ``"r"`` mode so read-only recordings can be
analyzed; writes use ``"r+"``.
"""

from pathlib import Path

import h5py
import numpy as np

from .base import AnalysisState, RecordingStore


class HDF5Store(RecordingStore, AnalysisState):
    """``RecordingStore`` + ``AnalysisState`` for one homebrew HDF5 file.

    The recording and the analysis state live in the same file (historical
    behavior, preserved for existing recordings). Future backends may split
    the two contracts (e.g. an NWB recording file plus a sidecar state file).
    """

    def __init__(self, file_path: str | Path):
        self.path = file_path

    # ------------------------------------------------------------------
    # File creation
    # ------------------------------------------------------------------

    def create(
        self,
        acqs,
        wb_channels,
        sample_rates=None,
        coeffs=None,
        timestamps=None,
        units=None,
        enabled=None,
        identifier="test",
        ai=None,
        n_samples: int | None = None,
    ):
        """Create the homebrew HDF5 recording on disk.

        Two modes:

        - Full-array (default): ``acqs`` is the complete
          ``(n_chans, n_samples)`` int16 matrix and every metadata dataset is
          written at once. ``ai`` optionally holds the analog-input channels
          as the legacy tuple ``(acq, fs, coeffs, units, timestamps)``.
        - Streaming (``acqs=None``): only an empty ``(n_chans, n_samples)``
          ``acqs`` dataset (shaped from ``len(wb_channels)`` and
          ``n_samples``) is created, and channels are then filled one row at
          a time with `write_channel` / `write_ai_channel`, so peak memory is
          one channel instead of the whole recording. The per-channel
          metadata arrays are written afterwards via `set_recording_metadata`,
          and `compute_means` must be called once all rows are filled (it
          reads the finished data). ``ai`` must be ``None`` in this mode.
        """
        n_chans = len(wb_channels)
        if acqs is None:
            if n_samples is None:
                raise ValueError(
                    "Streaming creation requires n_samples when acqs is None."
                )
            if ai is not None:
                raise ValueError(
                    "Analog channels must be written with write_ai_channel "
                    "when creating a recording in streaming mode."
                )
            with h5py.File(self.path, "a") as f:
                f.create_dataset("acqs", shape=(n_chans, n_samples), dtype=np.int16)
            self.set_file_attr("id", identifier)
            self.set_window(0, n_samples)
            self.set_probe("all", [0, n_chans])
            return
        if sample_rates is None or coeffs is None or timestamps is None:
            raise ValueError(
                "Full-array creation requires sample_rates, coeffs, "
                "timestamps, units and enabled."
            )
        with h5py.File(self.path, "a") as f:
            f.create_dataset("acqs", data=acqs)
        self.set_recording_metadata(wb_channels, sample_rates, coeffs, timestamps, units, enabled)
        self.set_file_attr("id", identifier)
        self.set_window(0, acqs.shape[1])
        self.set_probe("all", [0, acqs.shape[0]])
        self.compute_means()
        if ai is not None:
            self.set_data("ai", "acq", ai[0])
            self.set_data("ai", "fs", ai[1])
            self.set_data("ai", "coeffs", ai[2])
            self.set_data("ai", "units", ai[3])
            self.set_data("ai", "timestamps", ai[4])

    def set_recording_metadata(
        self,
        wb_channels,
        sample_rates,
        coeffs,
        timestamps,
        units,
        enabled,
    ) -> None:
        """(Re)write the per-channel metadata root datasets.

        Streaming creation fills the acquisition data before these arrays
        are complete; this writes them once they are known (the homebrew
        root datasets ``coeffs``, ``sample_rate``, ``timestamps``, ``units``,
        ``enabled`` and ``wb_channels``).
        """
        with h5py.File(self.path, "r+") as f:
            for name, data in (
                ("coeffs", coeffs),
                ("sample_rate", sample_rates),
                ("timestamps", timestamps),
                ("units", units),
                ("enabled", enabled),
                ("wb_channels", wb_channels),
            ):
                if name in f:
                    del f[name]
                f.create_dataset(name, data=data)

    def write_channel(self, channel: int, data) -> None:
        """Fill one wideband channel row of a streaming-created recording.

        Args:
            channel: Row index (below the preallocated channel count).
            data: 1-D array of exactly ``n_samples`` values (int16 counts).
        """
        data = np.asarray(data)
        with h5py.File(self.path, "r+") as f:
            dataset = f["acqs"]
            if data.shape[-1] != dataset.shape[1]:
                raise ValueError(
                    f"Channel data has {data.shape[-1]} samples but the "
                    f"recording was created with {dataset.shape[1]}."
                )
            dataset[channel, :] = data

    def write_ai_channel(
        self, ai_index: int, data, n_channels: int | None = None
    ) -> None:
        """Fill one analog-input channel row (streaming creation).

        The ``ai/acq`` dataset is created by the first call, shaped
        ``(n_channels, len(data))`` — the first channel fixes the analog
        sample count, which may differ from the wideband length. Later rows
        must match that length; pad or truncate in the caller when a channel
        differs.
        """
        data = np.asarray(data)
        with h5py.File(self.path, "r+") as f:
            grp = f.require_group("ai")
            if "acq" not in grp:
                if n_channels is None:
                    raise ValueError(
                        "The first write_ai_channel call must supply n_channels."
                    )
                grp.create_dataset("acq", shape=(n_channels, data.size), dtype=np.int16)
            dataset = grp["acq"]
            if data.shape[-1] != dataset.shape[1]:
                raise ValueError(
                    f"Analog channel data has {data.shape[-1]} samples but "
                    f"ai/acq was created with {dataset.shape[1]}."
                )
            dataset[ai_index, :] = data

    def set_ai_metadata(self, fs, coeffs, units, timestamps, names=None) -> None:
        """Write the analog-input (``ai``) metadata datasets.

        Streaming creation writes the ``ai/acq`` rows via
        `write_ai_channel`; this completes the group with the per-channel
        sample rate, scaling, units, first-sample timestamps and source
        channel names.
        """
        self.set_data("ai", "fs", fs)
        self.set_data("ai", "coeffs", coeffs)
        self.set_data("ai", "units", units)
        self.set_data("ai", "timestamps", timestamps)
        if names is not None:
            self.set_data("ai", "names", names)

    # ------------------------------------------------------------------
    # RecordingStore: geometry and raw reads
    # ------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        with h5py.File(self.path, "r") as f:
            return f["acqs"].shape[0]

    @property
    def n_samples(self) -> int:
        with h5py.File(self.path, "r") as f:
            return f["acqs"].shape[1]

    def read_raw(
        self,
        channels: int | np.ndarray | None,
        start: int = 0,
        stop: int | None = None,
    ) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            dataset = f["acqs"]
            if stop is None:
                stop = dataset.shape[1]
            if channels is None:
                return dataset[:, start:stop]
            if isinstance(channels, (int, np.integer)):
                return dataset[channels, start:stop][np.newaxis, :]
            return dataset[np.asarray(channels), start:stop]

    def conversion(self, channels):
        with h5py.File(self.path, "r") as f:
            coeffs = f["coeffs"]
            if channels is None:
                return coeffs[()]
            if isinstance(channels, (int, np.integer)):
                return coeffs[channels]
            return coeffs[np.asarray(channels)]

    def offset(self, channels):
        with h5py.File(self.path, "r") as f:
            means = f["means"]
            if channels is None:
                return -means[()]
            if isinstance(channels, (int, np.integer)):
                return -means[channels]
            return -means[np.asarray(channels)]

    def compute_means(self):
        chans = self.probe_channels("all")
        nchans = int(chans[1] - chans[0])
        means = np.zeros(nchans)
        for i in range(nchans):
            array = self.read_raw(i)[0] * self.conversion(i)
            means[i] = np.mean(array)
        self.set_file_dataset("means", means)

    def sample_rate(self, channel: int = 0):
        with h5py.File(self.path, "r") as f:
            return f["sample_rate"][channel]

    def starting_time(self, channel: int = 0):
        with h5py.File(self.path, "r") as f:
            return f["timestamps"][channel]

    def source_channel_ids(self) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            return f["wb_channels"][()]

    def channel_units(self, channel: int | None = None):
        """Per-channel units (homebrew ``units`` dataset); backend extra."""
        with h5py.File(self.path, "r") as f:
            units = f["units"]
            return units[()] if channel is None else units[channel]

    # ------------------------------------------------------------------
    # RecordingStore: probes and reference traces
    # ------------------------------------------------------------------

    def list_probes(self):
        with h5py.File(self.path, "r") as f:
            if "probes" in f:
                return list(f["probes"].keys())
            return None

    def probe_channels(self, probe: str) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            if "probes" not in f:
                raise AttributeError("probes does not exist.")
            if probe not in f["probes"]:
                raise AttributeError(f"{probe} does not exist.")
            return f["probes"][probe][()]

    def set_probe(self, probe: str, channels) -> None:
        self.set_data("probes", probe, channels)

    def virtual_ref(self, ref_type: str, probe: str) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            if ref_type not in f:
                raise AttributeError(f"{ref_type} does not exist.")
            if probe not in f[ref_type]:
                raise AttributeError(f"{probe} does not exist.")
            return f[ref_type][probe][()]

    def set_virtual_ref(self, ref_type: str, probe: str, trace) -> None:
        self.set_data(ref_type, probe, trace)

    # ------------------------------------------------------------------
    # AnalysisState: window and settings namespaces
    # ------------------------------------------------------------------

    def get_window(self) -> tuple:
        with h5py.File(self.path, "r") as f:
            return (f.attrs["start"], f.attrs["end"])

    def set_window(self, start, end) -> None:
        with h5py.File(self.path, "r+") as f:
            f.attrs["start"] = start
            f.attrs["end"] = end

    def get_namespace(self, name: str) -> dict | None:
        with h5py.File(self.path, "r") as f:
            if name not in f:
                return None
            attrs = dict(f[name].attrs)
        for key, value in attrs.items():
            if value in ("None", "none"):
                attrs[key] = None
        return attrs

    def set_namespace(self, name: str, mapping: dict) -> None:
        with h5py.File(self.path, "r+") as f:
            grp = f.require_group(name)
            for key, value in mapping.items():
                grp.attrs[key] = "None" if value is None else value

    # ------------------------------------------------------------------
    # AnalysisState: single values and named datasets
    # ------------------------------------------------------------------

    def get_value(self, name: str, key: str):
        with h5py.File(self.path, "r") as f:
            if name not in f:
                raise KeyError(f"{name} does not exist.")
            if key not in f[name].attrs:
                raise KeyError(f"{key} is not an attribute of {name}.")
            return f[name].attrs[key]

    def set_value(self, name: str, key: str, value) -> None:
        with h5py.File(self.path, "r+") as f:
            grp = f.require_group(name)
            grp.attrs[key] = value

    def get_attrs(self, name: str) -> dict:
        with h5py.File(self.path, "r") as f:
            if name not in f:
                raise KeyError(f"{name} settings do not exist in file. Use set_pxx")
            return dict(f[name].attrs)

    def get_data(self, group: str, name: str) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            if group not in f:
                raise AttributeError(f"{group} does not exist.")
            if name not in f[group]:
                raise AttributeError(f"{name} does not exist.")
            return self._get_data(f[group], name, None, None)

    def set_data(self, group: str, name: str, data) -> None:
        with h5py.File(self.path, "r+") as f:
            grp = f.require_group(group)
            if name in grp:
                del grp[name]
            grp.create_dataset(name, data=data)

    # ------------------------------------------------------------------
    # Generic HDF5 escape hatches (used by legacy scripts through the
    # deprecation shims on AcqManager; prefer the contract methods above).
    # ------------------------------------------------------------------

    def group_names(self):
        with h5py.File(self.path, "r") as f:
            return list(f.keys())

    def child_names(self, group: str):
        """Names of the datasets inside ``group`` ([] when absent)."""
        with h5py.File(self.path, "r") as f:
            if group not in f:
                return []
            return list(f[group].keys())

    def set_file_attr(self, attr, data):
        with h5py.File(self.path, "r+") as f:
            f.attrs[attr] = data

    def get_file_attr(self, attr: str):
        with h5py.File(self.path, "r") as f:
            if attr in f.attrs:
                return f.attrs[attr]
            raise KeyError(f"{attr} does not exist.")

    def set_file_dataset(self, name, data):
        with h5py.File(self.path, "r+") as f:
            if name in f:
                del f[name]
            f.create_dataset(name, data=data)

    def get_file_dataset(
        self,
        dataset: str,
        rows: int | tuple[int, int] | None = None,
        columns: int | tuple[int, int] | None = None,
    ):
        with h5py.File(self.path, "r") as f:
            if dataset in f:
                return self._get_data(f, dataset, rows, columns)
            raise KeyError(f"{dataset} does not exist.")

    def set_grp_attr(self, grp_name, attr, data):
        with h5py.File(self.path, "r+") as f:
            grp = f.require_group(grp_name)
            grp.attrs[attr] = data

    def get_grp_attr(self, grp_name, name):
        with h5py.File(self.path, "r") as f:
            if grp_name not in f:
                raise KeyError(f"{grp_name} does not exist.")
            if name not in f[grp_name].attrs:
                raise KeyError(f"{name} is not an attribute of {grp_name}.")
            return f[grp_name].attrs[name]

    def get_grp_attrs(self, grp_name: str):
        with h5py.File(self.path, "r") as f:
            if grp_name not in f:
                raise KeyError(
                    f"{grp_name} settings do not exist in file. Use set_pxx"
                )
            return dict(f[grp_name].attrs)

    def set_grp_dataset(self, grp_name, name, data):
        self.set_data(grp_name, name, data)

    def get_grp_dataset(
        self,
        grp,
        dataset,
        rows: int | tuple[int, int] | None = None,
        columns: int | tuple[int, int] | None = None,
    ):
        with h5py.File(self.path, "r") as f:
            if grp in f:
                if dataset in f[grp]:
                    return self._get_data(f[grp], dataset, rows, columns)
                raise AttributeError(f"{dataset} does not exist.")
            raise AttributeError(f"{grp} does not exist.")

    def _get_data(
        self,
        grp,
        dataset: str,
        rows: int | tuple[int, int] | None = None,
        columns: int | tuple[int, int] | None = None,
    ):
        if rows is None and columns is None:
            file_dataset = grp[dataset][()]
        elif columns is None and isinstance(rows, (int, tuple)):
            if isinstance(rows, int):
                file_dataset = grp[dataset][rows]
            else:
                file_dataset = grp[dataset][rows[0] : rows[1]]
        elif rows is None and isinstance(columns, (tuple, int)):
            if isinstance(columns, int):
                file_dataset = grp[dataset][:, columns]
            else:
                file_dataset = grp[dataset][:, columns[0] : columns[1]]
        elif isinstance(columns, int) and isinstance(rows, int):
            file_dataset = grp[dataset][rows, columns]
        elif isinstance(columns, int) and isinstance(rows, tuple):
            file_dataset = grp[dataset][rows[0] : rows[1], columns]
        elif isinstance(columns, tuple) and isinstance(rows, int):
            file_dataset = grp[dataset][rows, columns[0] : columns[1]]
        elif isinstance(columns, tuple) and isinstance(rows, tuple):
            file_dataset = grp[dataset][
                rows[0] : rows[1], columns[0] : columns[1]
            ]
        else:
            raise ValueError("Rows and columns not an accepted data type.")
        return file_dataset

