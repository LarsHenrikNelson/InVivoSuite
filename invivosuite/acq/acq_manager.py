"""Session layer for InVivoSuite recordings.

`AcqManager` orchestrates data extraction on top of a pluggable storage
backend: analysis-window resolution, per-channel scaling/centering, common
referencing, filtering and downsampling. It contains no format-specific code
— all persistence goes through the `RecordingStore`/`AnalysisState` contracts
in `invivosuite.acq.store` (homebrew HDF5 today, NWB later), so the analysis
classes derived from it (`SpkManager`, `LFPManager`, `SpkLFPManager`) are
format-agnostic by construction.

Window convention: `start`/`end` method arguments are RELATIVE to the
analysis window stored with the recording (`self.start`/`self.end`);
`_resolve_window` is the single place that maps them to absolute sample
indices for the store. The store itself only ever sees absolute indices.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ..functions.filter_functions import (
    Filters,
    Windows,
    downsample,
    filter_array,
    iirnotch_zero,
)
from ..functions.signal_functions import envelopes_idx, whitening_matrix
from .store import HDF5Store, YamlState
from .store.base import AnalysisState, RecordingStore
from .store.nwb_store import export_nwb as _export_nwb_file

RefType = Literal["cmr", "car", "none"]


class AcqManager:
    """Base manager: extraction orchestration over a storage backend."""

    filters = Filters
    windows = Windows

    def __init__(
        self,
        file_path: str | Path,
        state: AnalysisState | Literal["hdf5", "yaml"] | None = None,
    ):
        """Bind the manager to a homebrew HDF5 recording.

        Args:
            file_path: Path to the recording file.
            state: Analysis-state backend. ``"hdf5"`` (default) keeps
                settings inside the recording file (historical behavior);
                ``"yaml"`` uses a human-readable sidecar
                ``<recording>.invivo.yaml``, adopting legacy in-file settings
                on first open; or pass any `AnalysisState` instance.
        """
        self.file_path = file_path
        self.store: RecordingStore = HDF5Store(file_path)
        if state is None or state == "hdf5":
            # The HDF5 backend keeps recording and analysis state in one
            # file; other backends split the two contracts.
            self.state: AnalysisState = self.store
        elif state == "yaml":
            yaml_state = YamlState(Path(file_path).with_suffix(".invivo.yaml"))
            if not yaml_state.exists() and Path(file_path).exists():
                # One-time adoption: copy the legacy in-file settings into
                # the YAML so switching backends never loses the record.
                yaml_state.adopt_from(self.store)
            self.state = yaml_state
        elif isinstance(state, AnalysisState):
            self.state = state
        else:
            raise ValueError(
                "state must be None, 'hdf5', 'yaml', or an AnalysisState instance."
            )
        self.callback = print

    @classmethod
    def from_store(
        cls, store: RecordingStore, state: AnalysisState | None = None
    ) -> "AcqManager":
        """Build a manager on an existing store backend (no file binding).

        Args:
            store: A `RecordingStore` implementation (e.g. `InMemoryStore`).
            state: Optional separate `AnalysisState`; defaults to ``store``
                when it implements both contracts.
        """
        manager = cls.__new__(cls)
        manager.store = store
        manager.state = store if state is None else state
        manager.file_path = getattr(store, "path", None)
        manager.callback = print
        return manager

    # ------------------------------------------------------------------
    # Analysis window and recording geometry
    # ------------------------------------------------------------------

    def _resolve_window(self, start: int, end: int) -> tuple[int, int]:
        """Map window-relative ``start``/``end`` to absolute sample indices.

        Single source of truth for the historical convention: a positive
        ``start``/``end`` argument is offset by ``self.start``; zero (or
        negative) falls back to the window edge.
        """
        abs_start = self.start + start if start > 0 else self.start
        abs_end = self.start + end if end > 0 else self.end
        return abs_start, abs_end

    @property
    def n_chans(self):
        return self.store.n_channels

    @property
    def start(self):
        return self.state.get_window()[0]

    @property
    def end(self):
        return self.state.get_window()[1]

    @property
    def shape(self):
        return (self.store.n_channels, self.store.n_samples)

    @property
    def probes(self):
        return self.store.list_probes()

    def index_to_time(self, index, fs, output_type: Literal["sample", "ms", "sec"]):
        if output_type in ("sample", "samples"):
            return index
        if output_type == "ms":
            return index / (fs / 1000)
        elif output_type == "sec":
            return index / fs
        else:
            raise AttributeError("Outputype not recognized.")

    # ------------------------------------------------------------------
    # Semantic accessors (format-neutral names for recording metadata)
    # ------------------------------------------------------------------

    def probe_channels(self, probe: str) -> np.ndarray:
        """``[chan0, chan1)`` channel-index range of ``probe``."""
        return self.store.probe_channels(probe)

    def channel_map(self, probe: str) -> np.ndarray:
        """Channel remap array of ``probe`` (analysis state)."""
        return self.state.get_data("channel_maps", probe)

    def sample_rate(self, channel: int = 0) -> float:
        """Wideband sample rate (Hz) of ``channel``."""
        return self.store.sample_rate(channel)

    def virtual_ref(self, ref_type: RefType, probe: str) -> np.ndarray:
        """Precomputed ``cmr``/``car`` reference trace of ``probe``."""
        return self.store.virtual_ref(ref_type, probe)

    # ------------------------------------------------------------------
    # Filter settings
    # ------------------------------------------------------------------

    def set_filter(
        self,
        acq_type: Literal["spike", "lfp"],
        filter_type: Filters = "butterworth_zero",
        order: int | None = None,
        highpass: float | None = None,
        high_width: float | None = None,
        lowpass: float | None = None,
        low_width: float | None = None,
        window: Windows = "hann",
        polyorder: int | None = 0,
        sample_rate: float = 40000,
        up_sample=3,
        notch_filter: bool = False,
        notch_freq: float = 60.0,
        notch_q: float = 30.0,
    ):
        input_dict = {
            "filter_type": filter_type,
            "order": order,
            "highpass": highpass,
            "high_width": high_width,
            "lowpass": lowpass,
            "low_width": low_width,
            "window": window,
            "polyorder": polyorder,
            "sample_rate": sample_rate,
            "up_sample": up_sample,
            "notch_filter": notch_filter,
            "notch_freq": notch_freq,
            "notch_q": notch_q,
        }
        self.state.set_namespace(acq_type, input_dict)

    def get_filter(self, acq_type: Literal["spike", "lfp"]):
        try:
            input_dict = self.state.get_attrs(acq_type)
        except KeyError:
            raise KeyError(
                f"{acq_type} does not exist. Use set_filter to create {acq_type}."
            )
        for key, value in input_dict.items():
            if value == "None":
                input_dict[key] = None
        return input_dict

    # ------------------------------------------------------------------
    # Derived calibration and references
    # ------------------------------------------------------------------

    def compute_means(self):
        self.store.compute_means()

    def compute_virtual_ref(
        self,
        ref_type: Literal["cmr", "car"] = "cmr",
        probe: str = "all",
        bin_size: int = 0,
    ):
        end = self.store.n_samples
        if ref_type == "cmr":
            ref = np.median
        elif ref_type == "car":
            ref = np.mean
        else:
            raise AttributeError("ref_type must be cmr or car.")
        if probe == "all":
            chans = (0, self.n_chans)
        else:
            chans = tuple(self.probe_channels(probe))
        rows = np.arange(chans[0], chans[1])
        conv = self.store.conversion(rows).reshape((chans[1] - chans[0], 1))
        off = self.store.offset(rows).reshape((chans[1] - chans[0], 1))
        if bin_size != 0:
            cmr = np.zeros(end)
            means = np.zeros((chans[1] - chans[0], 1))
            for i in range(end // bin_size):
                begin = int(i * bin_size)
                stop = begin + bin_size
                array = self.store.read_raw(rows, begin, stop) * conv + off
                array -= means
                cmr[begin:stop] = ref(array, axis=0)
            # NOTE: preserved from the original implementation; for some
            # (end, bin_size) combinations this re-references a partial
            # overlap of the last full bin instead of the true remainder.
            get_the_rest = (0 - end) % bin_size
            if get_the_rest > 0:
                array = self.store.read_raw(rows, end - get_the_rest, end) * conv + off
                means = array.mean(axis=1, keepdims=True)
                array -= means
                cmr[(end - get_the_rest) :] = ref(array[-get_the_rest:], axis=0)
            self.store.set_virtual_ref(ref_type, probe, cmr)
        else:
            array = self.store.read_raw(rows, 0, end) * conv + off
            cmr = ref(array, axis=0)
            self.store.set_virtual_ref(ref_type, probe, cmr)

    def compute_whitening_matrix(
        self,
        neighbors: int,
        probe: str = "all",
        acq_type: Literal["spike", "lfp"] = "spike",
        ref_type: Literal["none", "cmr", "car"] = "cmr",
        ref_probe: str = "all",
        map_channel: bool = True,
    ):
        probe_chans = self.probe_channels(probe)
        probe_chans -= probe_chans[0]
        total_chans = probe_chans[1] - probe_chans[0]
        W = np.zeros((total_chans, total_chans))
        if neighbors != total_chans:
            for channel in np.arange(probe_chans[1]):
                acquisitions = self.multichan_acq(
                    "spike",
                    channels=channel,
                    ref_probe=ref_probe,
                    ref_type=ref_type,
                    map_channel=map_channel,
                    probe=probe,
                    start=0,
                    end=0,
                )
                start_chan = int(max(0, channel - neighbors))
                end_chan = int(min(total_chans, channel + neighbors + 1))
                W_temp = whitening_matrix(
                    acquisitions=acquisitions,
                )
                ilocal = min(0, neighbors)
                W[channel, start_chan:end_chan] = W_temp[ilocal, :]
        else:
            acquisitions = np.zeros((probe_chans[1], self.end - self.start))
            for i in range(probe_chans[1]):
                acquisitions[i, :] = self.acq(
                    i,
                    acq_type=acq_type,
                    ref_type=ref_type,
                    ref_probe=ref_probe,
                    map_channel=map_channel,
                    probe=probe,
                    start=0,
                    end=0,
                )
            W = whitening_matrix(acquisitions)
        self.state.set_data("whitening_matrix", probe, W)

    # ------------------------------------------------------------------
    # Extraction pipeline (window → scaling → referencing → filter)
    # ------------------------------------------------------------------

    def acq(
        self,
        channel: int,
        acq_type: Literal["spike", "lfp", "wideband"],
        ref_type: Literal["none", "cmr", "car"] = "cmr",
        ref_probe: str = "all",
        map_channel: bool = False,
        probe: str = "all",
        start: int = 0,
        end: int = 0,
    ):
        abs_start, abs_end = self._resolve_window(start, end)
        channel = self.get_mapped_channel(channel, probe=probe, map_channel=map_channel)
        self.callback(f"Acquisition {channel} time: {abs_start}-{abs_end}")
        array = (
            self.store.read_raw(int(channel), abs_start, abs_end)[0]
            * self.store.conversion(int(channel))
            + self.store.offset(int(channel))
        )
        if ref_type != "none":
            array = array - self.store.virtual_ref(ref_type, ref_probe)[
                abs_start:abs_end
            ]
        if acq_type == "wideband":
            return array
        filter_dict = self.get_filter(acq_type)
        sample_rate = self.sample_rate(int(channel))
        acq = filter_array(
            array,
            sample_rate=sample_rate,
            filter_type=filter_dict["filter_type"],
            order=filter_dict["order"],
            highpass=filter_dict["highpass"],
            high_width=filter_dict["high_width"],
            lowpass=filter_dict["lowpass"],
            low_width=filter_dict["low_width"],
            window=filter_dict["window"],
        )
        if filter_dict["notch_filter"]:
            acq = iirnotch_zero(
                acq,
                freq=filter_dict["notch_freq"],
                q=filter_dict["notch_q"],
                fs=sample_rate,
            )
        if filter_dict["sample_rate"] != sample_rate:
            acq = downsample(
                acq, sample_rate, filter_dict["sample_rate"], filter_dict["up_sample"]
            )
        return acq

    def multichan_acq(
        self,
        acq_type: Literal["spike", "lfp", "wideband"],
        channels: ArrayLike | int | None = None,
        average: None | Callable = None,
        ref_type: RefType = "cmr",
        ref_probe: str = "all",
        map_channel: bool = False,
        probe: str = "all",
        whiten: bool = False,
        start: int = 0,
        end: int = 0,
    ):
        abs_start, abs_end = self._resolve_window(start, end)
        self.callback(f"Getting acquisitions from {abs_start}-{abs_end}")
        data = self.probe_channels(probe)
        if channels is None:
            channels = np.arange(data[0], data[1])
        elif isinstance(channels, int):
            channels = np.array([channels])
        channels = np.asarray(channels)
        channel_map = self.channel_map(probe)
        multi_acqs = (
            self.store.read_raw(channels, abs_start, abs_end)
            * self.store.conversion(channels).reshape(-1, 1)
            + self.store.offset(channels).reshape(-1, 1)
        )
        if ref_type != "none":
            multi_acqs = multi_acqs - self.store.virtual_ref(ref_type, ref_probe)[
                abs_start:abs_end
            ]
        if map_channel:
            channels = channel_map[channels - data[0]]
            multi_acqs = multi_acqs[channels]
        if average is not None:
            multi_acqs = average(multi_acqs.astype(float), axis=0)
        if acq_type == "wideband":
            return multi_acqs
        filter_dict = self.get_filter(acq_type)
        sample_rate = self.sample_rate(0)
        multi_acqs = filter_array(
            multi_acqs,
            sample_rate=sample_rate,
            filter_type=filter_dict["filter_type"],
            order=filter_dict["order"],
            highpass=filter_dict["highpass"],
            high_width=filter_dict["high_width"],
            lowpass=filter_dict["lowpass"],
            low_width=filter_dict["low_width"],
            window=filter_dict["window"],
        )
        if whiten:
            pass
        #     W = self.state.get_data("whitening_matrix", probe)
        #     multi_acq = W[start_chan:end_chan, start_chan:end_chan] @ multi_acq
        if filter_dict["sample_rate"] != sample_rate:
            multi_acqs = downsample(
                multi_acqs,
                sample_rate,
                filter_dict["sample_rate"],
                filter_dict["up_sample"],
            )
        return multi_acqs

    def avg_acq(
        self,
        acq_type: Literal["spike", "lfp", "wideband"],
        channels: np.ndarray | list | None = None,
        average: Callable = np.mean,
        ref_type: RefType = "cmr",
        ref_probe: str = "all",
        map_channel: bool = False,
        probe: str = "all",
        chunk_size=0,
        start: int = 0,
        end: int = 0,
    ):
        abs_start, abs_end = self._resolve_window(start, end)
        data = self.probe_channels(probe)
        if channels is None:
            channels = np.arange(data[0], data[1])
        channels = np.asarray(channels)
        channel_map = self.channel_map(probe)

        n_samples = abs_end - abs_start
        acq = np.zeros(n_samples)
        # chunk_size=0 (the default) means a single chunk over the window.
        step = chunk_size if chunk_size > 0 else n_samples
        for chunk_start in range(0, n_samples, step):
            chunk_end = min(chunk_start + step, n_samples)
            file_start = abs_start + chunk_start
            file_end = abs_start + chunk_end
            self.callback(f"Getting acquisitions from {file_start}-{file_end}")
            multi_acqs = (
                self.store.read_raw(channels, file_start, file_end)
                * self.store.conversion(channels).reshape(-1, 1)
                + self.store.offset(channels).reshape(-1, 1)
            )
            if ref_type != "none":
                # Reference slice matches the chunk (previously sliced the
                # whole window, which only worked for single-chunk calls).
                multi_acqs = multi_acqs - self.store.virtual_ref(
                    ref_type, ref_probe
                )[file_start:file_end]
            if map_channel:
                temp_channels = channel_map[channels - data[0]]
                multi_acqs = multi_acqs[temp_channels]
            multi_acqs = average(multi_acqs.astype(float), axis=0)
            acq[chunk_start:chunk_end] = multi_acqs
        if acq_type == "wideband":
            return acq
        filter_dict = self.get_filter(acq_type)
        sample_rate = self.sample_rate(int(channels[0]))
        acq = filter_array(
            acq,
            sample_rate=sample_rate,
            filter_type=filter_dict["filter_type"],
            order=filter_dict["order"],
            highpass=filter_dict["highpass"],
            high_width=filter_dict["high_width"],
            lowpass=filter_dict["lowpass"],
            low_width=filter_dict["low_width"],
            window=filter_dict["window"],
        )
        if filter_dict["sample_rate"] != sample_rate:
            acq = downsample(
                acq, sample_rate, filter_dict["sample_rate"], filter_dict["up_sample"]
            )
        return acq

    def envelope(self, acq: np.ndarray, interp: bool = True):
        env_min, env_max = envelopes_idx(acq, interp=interp)
        return env_min, env_max

    # ------------------------------------------------------------------
    # Channel maps, probes, and exports
    # ------------------------------------------------------------------

    def set_channel_map_from_file(
        self, map_path: str | Path, probe: str = "None"
    ):
        """Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

        Args:
            map_path (str | Path): File name to read.
            probe (str, optional): Name of the probe. Defaults to "None".

        Raises:
            NotImplementedError: .xlsx files are not supported.
            NotImplementedError: File type not recognized.
            ValueError: Channel contains more than one column or one row.
        """
        path = Path(map_path)
        if path.suffix == ".xlsx":
            raise NotImplementedError("xlsx files are not supported")
        elif path.suffix == ".csv":
            chan_map = np.loadtxt(path, delimiter=",", dtype=np.int16)
        elif path.suffix == ".txt":
            chan_map = np.loadtxt(path, dtype=np.int16)
        else:
            raise NotImplementedError("File type not recognized.")
        if chan_map.ndim > 1 and chan_map.shape[1] > 1 and chan_map.shape[0] > 1:
            raise ValueError("File can only inlude one column or row.")
        if chan_map.ndim > 1:
            chan_map = chan_map.flatten()
        self.state.set_data("channel_maps", probe, data=chan_map)

    def set_channel_map_from_array(self, chan_map, probe: str = "None"):
        if chan_map.ndim > 1 and chan_map.shape[1] > 1 and chan_map.shape[0] > 1:
            raise ValueError("File can only inlude one column or row.")
        if chan_map.ndim > 1:
            chan_map = chan_map.flatten()
        self.state.set_data("channel_maps", probe, data=chan_map)

    def set_channel_map(
        self, chan_map: str | Path | np.ndarray, probe: str = "None"
    ):
        """Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

        Args:
            chan_map (str | Path | np.ndarray): Filename, Path or np.ndarray containing channel map.
            probe (str, optional): Name of the probe. Defaults to "None".

        Raises:
            ValueError: _description_
        """
        if isinstance(chan_map, (str, Path)):
            self.set_channel_map_from_file(chan_map, probe)
        elif isinstance(chan_map, np.ndarray):
            self.set_channel_map_from_array(chan_map, probe)
        else:
            raise TypeError(f"{chan_map} chan_map must be str, Path or np.ndarray")

    def get_mapped_channel(
        self, channel: int, probe: str = "none", map_channel: bool = False
    ):
        probe = probe.lower()
        if probe != "none" and map_channel:
            channel_map = self.channel_map(probe)
            channel = channel_map[channel]
            data = self.probe_channels(probe)
            channel = int(channel + data[0])
        elif probe != "none":
            data = self.probe_channels(probe)
            channel = int(channel + data[0])
        return channel

    def save_kilosort_bin(
        self,
        probe: str | None = None,
        chunk_size: int | None = None,
        save_path: str | Path = "",
    ):
        if probe is None:
            rows = None  # all channels
            columns = (self.start, self.end)
        else:
            columns = (self.start, self.end)
            rows = np.arange(*self.probe_channels(probe))
        if save_path == "":
            save_path = Path(self.file_path).with_suffix(".bin")
        else:
            save_path = (Path(save_path) / Path(self.file_path).stem).with_suffix(
                ".bin"
            )
        if chunk_size is not None:
            size = columns[1] - columns[0]
            n_acqs = self.store.n_channels if rows is None else rows.size
            output = np.memmap(
                save_path,
                dtype=np.int16,
                mode="w+",  # Create/overwrite and allow read/write
                shape=(size, n_acqs),
            )
            for chunk_start in range(0, size, chunk_size):
                chunk_end = min(chunk_start + chunk_size, size)
                file_col_start = columns[0] + chunk_start
                file_col_end = columns[0] + chunk_end
                acqs = self.store.read_raw(rows, file_col_start, file_col_end)
                output[chunk_start:chunk_end, :] = acqs.T
                output.flush()
            del output
        else:
            acqs = self.store.read_raw(rows, columns[0], columns[1])
            acqs = acqs.T
            acqs.tofile(save_path)

    def export_nwb(self, nwb_path: str | Path | None = None, **kwargs) -> Path:
        """Write this recording to an NWB file (see `export_nwb`).

        Thin convenience wrapper: the wideband channels, probes and
        analog-input (``ai``) channels of this recording are converted;
        analysis settings are not included. Data is streamed block-by-block,
        so peak memory is one block of samples. Keyword arguments (e.g.
        ``overwrite``, ``block_samples``, ``subject_id``) pass through to
        the store-level implementation.
        """
        return _export_nwb_file(self, nwb_path, **kwargs)

    def set_start(self, start: int = 0):
        """Set the start of the analysis window in samples.

        Args:
            start (int, optional): Sample to start the analysis window.
                Defaults to 0.
        """
        window_end = self.state.get_window()[1]
        self.state.set_window(start, window_end)

    def set_end(self, end: int):
        """Set the end of the analysis window in samples.

        Args:
            end (int): Sample to end the analysis window.

        Raises:
            ValueError: If ``end`` exceeds the recording length.
        """
        len_of_rec = self.store.n_samples
        if end > len_of_rec:
            raise ValueError(
                f"{end} is longer than the length of the recording ({len_of_rec})"
            )
        window_start = self.state.get_window()[0]
        self.state.set_window(window_start, end)

    def set_probe(self, probe: str, array: np.ndarray | list):
        self.store.set_probe(probe, array)

    def set_callback(self, callback: Callable):
        self.callback = callback

    def close(self):
        """No-op retained for API compatibility.

        All store access opens the file through context managers which flush
        and close on exit, so there is nothing to release explicitly. Call
        sites such as ``create_hdf5_file`` historically expected an explicit
        close.
        """

    # ------------------------------------------------------------------
    # Deprecated HDF5 escape hatches (kept for legacy scripts; prefer the
    # semantic accessors above or the store/state contracts).
    # ------------------------------------------------------------------

    def create_hdf5_file(
        self,
        acqs,
        wb_channels,
        sample_rates,
        coeffs,
        timestamps,
        units,
        enabled,
        identifier="test",
        ai=None,
    ):
        """Deprecated thin wrapper over `HDF5Store.create` (kept for
        existing scripts and fixtures)."""
        self.store.create(
            acqs,
            wb_channels,
            sample_rates,
            coeffs,
            timestamps,
            units,
            enabled,
            identifier=identifier,
            ai=ai,
        )
        if self.state is not self.store:
            # Sidecar state backends cannot see the recording file's window
            # attribute; mirror it so manager.start/end resolve from state.
            self.state.set_window(*self.store.get_window())

    def get_groups(self):
        """Deprecated: list root groups via the HDF5 backend."""
        return self.store.group_names()

    def set_file_attr(self, attr, data):
        """Deprecated HDF5 escape hatch; use the store/state contracts."""
        self.store.set_file_attr(attr, data)

    def get_file_attr(self, attr: str):
        """Deprecated HDF5 escape hatch; use the store/state contracts."""
        return self.store.get_file_attr(attr)

    def set_file_dataset(self, name, data):
        """Deprecated HDF5 escape hatch; use the store/state contracts."""
        self.store.set_file_dataset(name, data)

    def get_file_dataset(
        self,
        dataset: str,
        rows: int | tuple[int, int] | None = None,
        columns: int | tuple[int, int] | None = None,
    ):
        """Deprecated HDF5 escape hatch; prefer `sample_rate` and friends."""
        return self.store.get_file_dataset(dataset, rows, columns)

    def set_grp_attr(self, grp_name, attr, data):
        """Deprecated HDF5 escape hatch; use `AnalysisState.set_value`."""
        self.store.set_grp_attr(grp_name, attr, data)

    def get_grp_attr(self, grp_name, name):
        """Deprecated HDF5 escape hatch; use `AnalysisState.get_value`."""
        return self.store.get_grp_attr(grp_name, name)

    def get_grp_attrs(self, grp_name: str):
        """Deprecated HDF5 escape hatch; use `AnalysisState.get_attrs`."""
        return self.store.get_grp_attrs(grp_name)

    def set_grp_dataset(self, grp_name, name, data):
        """Deprecated HDF5 escape hatch; use `AnalysisState.set_data`."""
        self.store.set_grp_dataset(grp_name, name, data)

    def get_grp_dataset(
        self,
        grp,
        dataset,
        rows: int | tuple[int, int] | None = None,
        columns: int | tuple[int, int] | None = None,
    ):
        """Deprecated HDF5 escape hatch; use `AnalysisState.get_data`."""
        return self.store.get_grp_dataset(grp, dataset, rows, columns)
