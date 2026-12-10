"""NWB write backend: create NWB files from InVivoSuite recordings.

This module (with the rest of ``invivosuite.acq.store``) is the only place in
the package that imports pynwb; the import is lazy and lives inside the
functions so the package works without the optional dependency (install with
``pip install invivosuite[nwb]``). Two entry points match the analysis
workflow:

- `export_nwb` creates an NWB file from a homebrew HDF5 recording (or any
  ``RecordingStore``/manager): the wideband channels become an
  `ElectricalSeries` in ``acquisition`` and every analog-input (``ai``)
  channel — e.g. the signals that drive lasers for optogenetic stimulation —
  becomes a `TimeSeries` in ``acquisition``. Analysis settings are NOT
  written into the file (they stay in the homebrew HDF5 / YAML sidecar), so
  exported files are publication-ready without a scratch-cleanup pass.
- `add_kilosort_units` appends Kilosort output to an existing NWB file as a
  ``Units`` table (pynwb's supported in-place addition: open in ``r+``,
  add containers, write back), e.g. after sorting the exported file with
  SpikeInterface.

Schema mapping (homebrew -> NWB):

- ``acqs`` (int16, chan-major) -> ``ElectricalSeries.data`` (time-major,
  transposed through a `DataChunkIterator`, so only one block of samples is
  ever in memory). int16 counts are kept: ``channel_conversion`` carries the
  per-channel scaling folded to volts (``coeffs`` times the recorded unit's
  factor, e.g. uV -> 1e-6) and ``conversion``/``offset`` are 1.0/0.0, so
  ``data * channel_conversion + offset`` is volts.
- ``means`` (per-channel DC) -> ``electrodes`` custom column
  ``invivo_mean_v``; NWB only has a scalar ``offset``, so the per-channel DC
  is preserved as metadata instead of being baked into the int16 data.
- ``sample_rate``/``timestamps`` -> ``starting_time`` + ``rate`` (all
  wideband channels must share one rate; asserted).
- ``wb_channels``/``enabled`` -> ``electrodes`` custom columns;
  ``probes/<name>`` -> one ``ElectrodeGroup`` per probe on a single
  ``Device``.
- ``ai/acq|fs|coeffs|units|timestamps|names`` -> one ``TimeSeries`` per
  analog-input channel in ``acquisition`` (per-channel rate and scaling;
  int16 counts with ``conversion`` = the recorded coefficient).
- root attrs ``id``/``sex``/``genotype`` -> ``Subject`` fields; ``date``
  (``YYYY_MM_DD``) -> ``session_start_time`` (file mtime as fallback).
"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .base import AnalysisState, RecordingStore

__all__ = [
    "add_kilosort_units",
    "export_nwb",
]

WIDEBAND_NAME = "wideband"

# Scaling factors from recorded per-channel units to volts (NWB expects
# ElectricalSeries data to resolve to volts).
_UNIT_TO_VOLTS = {
    "v": 1.0,
    "volt": 1.0,
    "volts": 1.0,
    "uv": 1e-6,
    "µv": 1e-6,
    "μv": 1e-6,
    "mv": 1e-3,
}


def _import_pynwb():
    """Lazily import pynwb/hdmf (optional extra, see module docstring)."""
    try:
        from hdmf.backends.hdf5.h5_utils import H5DataIO
        from hdmf.data_utils import GenericDataChunkIterator
        from pynwb import NWBHDF5IO, NWBFile, TimeSeries
        from pynwb.ecephys import ElectricalSeries
        from pynwb.file import Subject
    except ImportError as exc:
        raise ImportError(
            "NWB support requires the optional pynwb dependency. "
            "Install it with: pip install invivosuite[nwb]"
        ) from exc
    return (
        NWBHDF5IO,
        NWBFile,
        TimeSeries,
        ElectricalSeries,
        Subject,
        H5DataIO,
        GenericDataChunkIterator,
    )

def _text(value) -> str:
    """Decode bytes-ish values (homebrew string datasets) to str."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _resolve_store(recording):
    """Accept a path, a manager, or a ``RecordingStore``(-plus-state) pair."""
    if isinstance(recording, (str, Path)):
        from .hdf5_store import HDF5Store

        store = HDF5Store(recording)
        return store, store
    if hasattr(recording, "store"):
        return recording.store, recording.state
    state = recording if isinstance(recording, AnalysisState) else None
    return recording, state


def _file_attr(state, name, default=None):
    """Best-effort read of a homebrew root attribute (stateless stores skip)."""
    getter = getattr(state, "get_file_attr", None)
    if getter is None:
        return default
    try:
        return getter(name)
    except KeyError:
        return default


def _units_to_volts_scale(units) -> float | None:
    """Scaling factor from the recorded per-channel unit to volts."""
    return _UNIT_TO_VOLTS.get(_text(units).strip().lower())


def _default_identifier(store, state) -> str:
    attr = _file_attr(state, "id")
    if attr is not None:
        return _text(attr)
    path = getattr(store, "path", None)
    if path is not None:
        return Path(path).stem
    return "invivosuite-recording"


def _default_start_time(store, state) -> datetime:
    """``date`` attr (YYYY_MM_DD) -> file mtime -> now, always tz-aware UTC."""
    date_attr = _file_attr(state, "date")
    if date_attr is not None:
        for fmt in ("%Y_%m_%d", "%Y-%m-%d"):
            try:
                return datetime.strptime(_text(date_attr), fmt).replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                continue
    path = getattr(store, "path", None)
    if path is not None and Path(path).exists():
        return datetime.fromtimestamp(Path(path).stat().st_mtime, tz=timezone.utc)
    return datetime.now(tz=timezone.utc)


def _read_ai(state) -> dict | None:
    """Collect the analog-input group (contract-level ``ai`` namespace)."""
    if state is None:
        return None
    try:
        acq = np.asarray(state.get_data("ai", "acq"))
        fs = np.asarray(state.get_data("ai", "fs"), dtype=float)
        coeffs = np.asarray(state.get_data("ai", "coeffs"), dtype=float)
        units = state.get_data("ai", "units")
        timestamps = np.asarray(state.get_data("ai", "timestamps"), dtype=float)
    except (AttributeError, KeyError):
        return None
    try:
        names = state.get_data("ai", "names")
    except (AttributeError, KeyError):
        names = None
    return {
        "acq": acq,
        "fs": fs,
        "coeffs": coeffs,
        "units": np.atleast_1d(np.asarray(units, dtype=object)),
        "timestamps": timestamps,
        "names": (
            None
            if names is None
            else np.atleast_1d(np.asarray(names, dtype=object))
        ),
    }


def _analog_name(raw, index: int, used: set) -> str:
    """NWB-safe, unique series name for an analog-input channel."""
    name = _text(raw).strip() if raw is not None else ""
    name = name.replace("/", "_").replace(":", "_") or f"AI{index}"
    candidate, suffix = name, 2
    while candidate in used:
        candidate = f"{name}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _wideband_iterator(
    base, store, n_samples: int, block_samples: int, callback
):
    """Build the streaming wideband iterator (base class passed in because
    hdmf is imported lazily).

    hdmf requests one buffer selection at a time; `_get_data` reads exactly
    that block from the recording store, so only one block of samples is
    ever in memory during the export.
    """

    class _WidebandChunkIterator(base):
        def __init__(self):
            self._rec_store = store
            self._n_channels = store.n_channels
            self._callback = callback
            self._block = 0
            self._n_blocks = max(1, -(-n_samples // block_samples))
            super().__init__(
                chunk_shape=(block_samples, self._n_channels),
                buffer_shape=(block_samples, self._n_channels),
            )

        def _get_data(self, selection) -> np.ndarray:
            time_slice, channel_slice = selection[0], selection[1]
            start, stop = time_slice.start, time_slice.stop
            block = self._rec_store.read_raw(None, start, stop).T
            if self._callback is not None:
                self._callback(
                    f"Exporting wideband samples {start}-{stop} "
                    f"({self._block + 1}/{self._n_blocks})"
                )
            self._block += 1
            return np.ascontiguousarray(block[:, channel_slice])

        def _get_maxshape(self) -> tuple:
            return (self._rec_store.n_samples, self._n_channels)

        def _get_dtype(self) -> np.dtype:
            return np.dtype(np.int16)

    return _WidebandChunkIterator()
def export_nwb(
    recording,
    nwb_path: str | Path | None = None,
    *,
    overwrite: bool = False,
    session_description: str = "InVivoSuite converted recording",
    identifier: str | None = None,
    subject_id: str | None = None,
    session_start_time=None,
    block_samples: int | None = None,
    compression: str | None = "gzip",
    compression_opts: int | None = 4,
    callback=None,
) -> Path:
    """Write a recording to an NWB file.

    The wideband channels become an `ElectricalSeries` and every
    analog-input channel (the homebrew ``ai`` group, e.g. optogenetic laser
    drives) becomes a `TimeSeries`, both in the ``acquisition`` group.
    Analysis settings are deliberately not written; they remain in the
    homebrew HDF5/YAML sidecar. Data is streamed block-by-block, so peak
    memory is one block of samples, not the recording.

    Args:
        recording: Path to a homebrew HDF5 recording, an `AcqManager` (any
            subclass), or a ``RecordingStore`` (with optional
            ``AnalysisState``).
        nwb_path: Output ``.nwb`` path; defaults to next to the recording
            with an ``.nwb`` suffix.
        overwrite: Replace an existing output file (default: refuse).
        session_description: NWB ``session_description``.
        identifier: NWB ``identifier``; defaults to the ``id`` file
            attribute or the recording file stem.
        subject_id: ``Subject.subject_id``; defaults to the ``id``
            attribute.
        session_start_time: ``session_start_time``; defaults to the
            ``date`` attribute (``YYYY_MM_DD``), then the file mtime, then
            now (UTC).
        block_samples: Wideband samples per streamed write block; defaults
            to roughly a 2 MB chunk for the channel count.
        compression: HDF5 compression filter for the wideband dataset
            (``"gzip"`` default; None disables compression).
        compression_opts: GZip compression level (1-9).
        callback: Progress callable receiving status strings.

    Returns:
        The output path.

    Raises:
        ImportError: When pynwb is not installed (see the module docstring).
        FileExistsError: When ``nwb_path`` exists and ``overwrite`` is
            False.
        ValueError: When wideband channels do not share a single sample
            rate, or no output path can be derived.
    """
    (
        NWBHDF5IO,
        NWBFile,
        TimeSeries,
        ElectricalSeries,
        Subject,
        H5DataIO,
        GenericDataChunkIterator,
    ) = _import_pynwb()

    store, state = _resolve_store(recording)
    n_channels = store.n_channels
    n_samples = store.n_samples

    if nwb_path is None:
        if getattr(store, "path", None) is None:
            raise ValueError(
                "nwb_path is required when the recording has no file path."
            )
        nwb_path = Path(store.path).with_suffix(".nwb")
    nwb_path = Path(nwb_path)
    if nwb_path.exists() and not overwrite:
        raise FileExistsError(
            f"{nwb_path} exists; pass overwrite=True to replace it."
        )

    # NWB series carry one rate/starting time: all wideband channels must
    # share them (true for PL2 conversions).
    fs = float(store.sample_rate(0))
    for channel in range(1, n_channels):
        other = float(store.sample_rate(channel))
        if other != fs:
            raise ValueError(
                f"Channel {channel} samples at {other} Hz but channel 0 at "
                f"{fs} Hz; an NWB ElectricalSeries requires a uniform rate."
            )
    starting_time = float(store.starting_time(0))

    coeffs = np.asarray(store.conversion(None), dtype=float)
    scale = _units_to_volts_scale(store.channel_units(0))
    if scale is None:
        if callback is not None:
            callback(
                "Unknown channel unit "
                f"{_text(store.channel_units(0))!r}; scaling counts 1:1 "
                "instead of folding the unit into volts."
            )
        scale = 1.0
    channel_conversion = coeffs * scale

    # Per-channel DC offset (homebrew ``means``) cannot live in NWB's scalar
    # offset; preserve it as electrodes metadata.
    means = None
    try:
        means = -np.asarray(store.offset(None), dtype=float)
    except (AttributeError, KeyError):
        pass
    enabled = None
    enabled_getter = getattr(store, "get_file_dataset", None)
    if enabled_getter is not None:
        try:
            enabled = np.asarray(enabled_getter("enabled"))
        except (KeyError, AttributeError):
            enabled = None

    subject_kwargs = {}
    id_value = subject_id if subject_id is not None else _file_attr(state, "id")
    if id_value is not None:
        subject_kwargs["subject_id"] = _text(id_value)
    for attr, field in (("sex", "sex"), ("genotype", "genotype")):
        value = _file_attr(state, attr)
        if value is not None:
            subject_kwargs[field] = _text(value)

    nwbfile = NWBFile(
        session_description=session_description,
        identifier=(
            identifier
            if identifier is not None
            else _default_identifier(store, state)
        ),
        session_start_time=(
            session_start_time
            if session_start_time is not None
            else _default_start_time(store, state)
        ),
        subject=Subject(**subject_kwargs) if subject_kwargs else None,
    )

    # One Device for the recording system, one ElectrodeGroup per probe.
    # Named probes claim their channel ranges first; the "all" catch-all and
    # any leftover channels fill in behind them.
    device = nwbfile.create_device(
        name="recording_system",
        description="Recording system (converted by InVivoSuite)",
    )
    probes = store.list_probes() or []
    ordered = [probe for probe in probes if probe != "all"]
    if "all" in probes:
        ordered.append("all")
    claimed = np.zeros(n_channels, dtype=bool)
    assignments: dict[int, tuple] = {}
    for probe in ordered:
        bounds = np.asarray(store.probe_channels(probe), dtype=int)
        lo, hi = int(bounds[0]), int(bounds[1])
        channels = np.arange(lo, hi)
        channels = channels[(channels >= 0) & (channels < n_channels) & ~claimed]
        if channels.size == 0:
            continue
        claimed[channels] = True
        group = nwbfile.create_electrode_group(
            name=probe,
            description=f"Probe {probe}: homebrew channel range [{lo}, {hi})",
            location="unknown",
            device=device,
        )
        for channel in channels:
            assignments[int(channel)] = (group, probe)
    unclaimed = np.flatnonzero(~claimed)
    if unclaimed.size:
        group = nwbfile.create_electrode_group(
            name="unassigned",
            description="Channels outside every probe range",
            location="unknown",
            device=device,
        )
        for channel in unclaimed:
            assignments[int(channel)] = (group, "unassigned")

    nwbfile.add_electrode_column(
        "wb_channel", "Source channel id in the recording system"
    )
    if enabled is not None:
        nwbfile.add_electrode_column(
            "enabled", "Channel enabled flag from the source recording"
        )
    if means is not None:
        nwbfile.add_electrode_column(
            "invivo_mean_v",
            "Per-channel DC offset (volts) subtracted by InVivoSuite scaling",
        )
    source_ids = np.asarray(store.source_channel_ids())
    for channel in range(n_channels):
        group, probe = assignments[channel]
        row = {
            "group": group,
            "location": probe,
            "wb_channel": (
                int(source_ids[channel])
                if channel < source_ids.size
                else channel
            ),
        }
        if enabled is not None and channel < enabled.size:
            row["enabled"] = int(enabled[channel])
        if means is not None:
            row["invivo_mean_v"] = float(means[channel] * scale)
        nwbfile.add_electrode(**row)

    electrode_region = nwbfile.create_electrode_table_region(
        region=list(range(n_channels)), description="All recorded channels"
    )

    if block_samples is None:
        block_samples = max(2048, (1 << 21) // max(1, 2 * n_channels))
    block_samples = max(1, min(block_samples, n_samples))
    io_kwargs = {"chunks": (block_samples, n_channels)}
    if compression is not None:
        io_kwargs["compression"] = compression
        if compression_opts is not None:
            io_kwargs["compression_opts"] = compression_opts
    wideband_data = H5DataIO(
        _wideband_iterator(
            GenericDataChunkIterator,
            store,
            n_samples,
            block_samples,
            callback,
        ),
        **io_kwargs,
    )
    wideband = ElectricalSeries(
        name=WIDEBAND_NAME,
        data=wideband_data,
        electrodes=electrode_region,
        conversion=1.0,
        offset=0.0,
        channel_conversion=channel_conversion,
        starting_time=starting_time,
        rate=fs,
        comments=(
            "Converted from an InVivoSuite homebrew HDF5 recording. Data "
            "are int16 counts; physical value = data * channel_conversion "
            "+ offset. The per-channel DC subtracted by InVivoSuite is "
            "stored in the electrodes column invivo_mean_v."
        ),
        description="Wideband extracellular recording",
    )
    nwbfile.add_acquisition(wideband)

    ai = _read_ai(state)
    if ai is not None:
        acq = ai["acq"]
        used_names: set = set()
        for index in range(acq.shape[0]):
            raw_name = (
                ai["names"][index] if ai["names"] is not None else None
            )
            analog = TimeSeries(
                name=_analog_name(raw_name, index, used_names),
                data=np.ascontiguousarray(acq[index]),
                unit=(
                    _text(ai["units"][index]).strip() or "unknown"
                    if index < ai["units"].size
                    else "unknown"
                ),
                conversion=(
                    float(ai["coeffs"][index])
                    if index < ai["coeffs"].size
                    else 1.0
                ),
                starting_time=(
                    float(ai["timestamps"][index])
                    if index < ai["timestamps"].size
                    else 0.0
                ),
                rate=float(ai["fs"][index]) if index < ai["fs"].size else fs,
                description=(
                    "Analog input channel from the source recording (e.g. "
                    "a signal driving optogenetic stimulation); int16 "
                    "counts scaled by conversion."
                ),
                comments="Analog input (AI) channel from the PL2 recording.",
            )
            nwbfile.add_acquisition(analog)

    try:
        with NWBHDF5IO(str(nwb_path), "w") as io:
            io.write(nwbfile)
    except Exception:
        if nwb_path.exists():
            nwb_path.unlink()
        raise
    if callback is not None:
        callback(f"Wrote {nwb_path}")
    return nwb_path

def add_kilosort_units(
    nwb_path: str | Path,
    ks_dir: str | Path,
    *,
    matlab_indexing: bool = False,
    accepted_only: bool = False,
    add_templates: bool = True,
    add_amplitudes: bool = True,
    callback=print,
) -> None:
    """Append Kilosort output to an existing NWB file as a ``Units`` table.

    Spike times are converted from wideband sample indices to seconds using
    the exported ElectricalSeries rate and starting time. Intended for the
    sort-after-export workflow (e.g. sorting the NWB file with
    SpikeInterface, or a ``save_kilosort_bin`` binary): create the NWB file
    first, sort, then call this once.

    Args:
        nwb_path: Path of the NWB file to update in place.
        ks_dir: Kilosort output directory.
        matlab_indexing: Subtract 1 from spike times (MATLAB Kilosort output
            is 1-based; Kilosort 4 is already 0-based).
        accepted_only: Add only units flagged in ``accepted_units.npy``.
        add_templates: Store each unit's dominant Kilosort template as the
            ``waveform_mean`` column.
        add_amplitudes: Store the per-unit mean Kilosort amplitude.
        callback: Progress callable (KilosortLoader warnings route here).

    Raises:
        ImportError: When pynwb is not installed (see the module docstring).
        ValueError: When the file already contains a Units table or has no
            ElectricalSeries to take the sample rate from.
    """
    (NWBHDF5IO, _, _, ElectricalSeries, _, _, _) = _import_pynwb()
    from ..sorting import KilosortLoader

    loader = KilosortLoader(ks_dir, callback=callback)
    spike_times = np.asarray(
        loader.load_spike_times(matlab_indexing), dtype=float
    )
    spike_clusters = np.asarray(loader.load_spike_clusters())
    spike_templates = np.asarray(loader.load_spike_templates("r"))
    clusters = np.unique(spike_clusters)
    templates = (
        np.asarray(loader.load_templates("r"))
        if add_templates
        else np.zeros((0, 0, 0))
    )
    amplitudes = (
        np.asarray(loader.load_amplitudes("r"), dtype=float)
        if add_amplitudes
        else np.zeros(0)
    )
    accepted = np.asarray(
        loader.load_accepted_units("r", clusters.size), dtype=bool
    )
    celltypes = np.atleast_1d(
        np.asarray(loader.load_celltypes(clusters.size), dtype=object)
    )

    with NWBHDF5IO(str(nwb_path), "r+") as io:
        nwbfile = io.read()
        if nwbfile.units is not None:
            raise ValueError(
                f"{nwb_path} already contains a Units table; appending a "
                "second sorting run in place is not supported. Use the "
                "pynwb export path to build a new file instead."
            )
        series = nwbfile.acquisition.get(WIDEBAND_NAME)
        if series is None or not isinstance(series, ElectricalSeries):
            for candidate in nwbfile.acquisition.values():
                if isinstance(candidate, ElectricalSeries):
                    series = candidate
                    break
        if series is None:
            raise ValueError(
                f"{nwb_path} has no ElectricalSeries to take the wideband "
                "sample rate from."
            )
        seconds = spike_times / float(series.rate) + float(
            series.starting_time
        )

        nwbfile.add_unit_column(
            "template_id", "Dominant Kilosort template id of the unit"
        )
        if amplitudes.size:
            nwbfile.add_unit_column(
                "amplitude",
                "Mean Kilosort spike amplitude (arbitrary units)",
            )
        nwbfile.add_unit_column(
            "celltype", "Cell type label from the Kilosort celltype.csv"
        )
        nwbfile.add_unit_column(
            "accepted", "Unit acceptance flag (accepted_units.npy)"
        )
        added = 0
        for position, cluster in enumerate(clusters):
            if accepted_only and not accepted[position]:
                continue
            spike_ids = np.flatnonzero(spike_clusters == cluster)
            fields = {
                "spike_times": seconds[spike_ids],
                "template_id": int(cluster),
                "celltype": _celltype_text(celltypes, position),
                "accepted": bool(accepted[position]),
            }
            if amplitudes.size:
                fields["amplitude"] = float(np.mean(amplitudes[spike_ids]))
            if add_templates and templates.size:
                template_ids, counts = np.unique(
                    spike_templates[spike_ids], return_counts=True
                )
                template_id = int(template_ids[np.argmax(counts)])
                if template_id < templates.shape[0]:
                    fields["waveform_mean"] = np.asarray(
                        templates[template_id], dtype=np.float32
                    )
            nwbfile.add_unit(**fields)
            added += 1
        io.write(nwbfile)
    if callback is not None:
        callback(f"Added {added} units to {nwb_path}")


def _celltype_text(celltypes, position: int) -> str:
    if position >= celltypes.size:
        return ""
    value = celltypes[position]
    return "" if value is None else _text(value)

