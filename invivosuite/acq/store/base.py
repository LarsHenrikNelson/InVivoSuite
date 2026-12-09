"""Storage-layer contracts for InVivoSuite recordings.

These abstract base classes are the seam between the analysis classes and the
file format. Everything above the store (windowing, scaling, referencing,
filtering, all analyses in the manager classes) must be expressible against
these two contracts alone; everything that talks to a concrete file format
lives in the implementations (`hdf5_store.py` today, `nwb_store.py` later).

Contract rules — these double as the implementation guide for new backends:

- Orientation: array reads return ``(n_channels, n_samples)`` (time on axis
  1) regardless of the on-disk layout. NWB ``ElectricalSeries`` is
  time-major; its backend must transpose on read.
- Raw reads are raw: `read_raw` returns uncalibrated counts as stored.
  Physical units are the caller's job:
  ``physical = raw * conversion(channels) + offset(channels)``. For the
  homebrew HDF5 format this is ``acqs * coeffs - means`` (so ``offset ==
  -means``); for NWB it is the series ``conversion`` / ``channel_conversion``
  / ``offset`` fields.
- Indices are absolute: `read_raw` indexes into the full recording. The
  analysis window (`start`/`end`) and its relative-index convention live in
  `AcqManager` (`_resolve_window`), never in a backend.
- `RecordingStore` is the recording itself plus its precomputed reference
  traces (``cmr``/``car``): recording-derived caches keyed by probe. Analysis
  settings and results (filters, spectral settings, bursts, CSD geometry, the
  analysis window, channel maps) go through `AnalysisState`, which a backend
  may persist in the recording file, in a sidecar file, or in NWB scratch
  space.
- Scalars written through `AnalysisState` round-trip as written. Callers
  currently encode missing values as the string sentinels ``"None"`` /
  ``"none"`` (a legacy HDF5-attribute limitation): the HDF5 backend encodes
  ``None`` on namespace writes and decodes both sentinels on namespace reads;
  the YAML backend stores ``None`` natively; other backends should do the
  same until the callers migrate.
"""

from abc import ABC, abstractmethod

import numpy as np


class RecordingStore(ABC):
    """Read/organization contract for a raw recording."""

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Number of recorded (wideband) channels."""

    @property
    @abstractmethod
    def n_samples(self) -> int:
        """Number of samples per channel in the full recording."""

    @abstractmethod
    def read_raw(
        self,
        channels: int | np.ndarray | None,
        start: int = 0,
        stop: int | None = None,
    ) -> np.ndarray:
        """Raw, uncalibrated counts with shape ``(n_selected, stop - start)``.

        Args:
            channels: Single channel index (returns one row), an array/tuple
                of channel indices (fancy-indexed in the given order), or
                None for all channels.
            start: First sample (absolute, inclusive).
            stop: Last sample (absolute, exclusive); None = end of recording.
        """

    @abstractmethod
    def conversion(self, channels) -> np.ndarray:
        """Multiplicative calibration per channel (homebrew: ``coeffs``).

        A single integer channel returns a scalar; array/None selections
        return arrays.
        """

    @abstractmethod
    def offset(self, channels) -> np.ndarray:
        """Additive calibration per channel (homebrew: ``-means``)."""

    @abstractmethod
    def compute_means(self) -> None:
        """(Re)materialize the per-channel offset metadata.

        Backends whose scaling is intrinsic to the file (e.g. NWB
        conversion/offset fields) may implement this as a no-op.
        """

    @abstractmethod
    def sample_rate(self, channel: int = 0) -> float:
        """Wideband sample rate (Hz) of ``channel``."""

    @abstractmethod
    def starting_time(self, channel: int = 0) -> float:
        """Time (seconds) of the first sample of ``channel``."""

    @abstractmethod
    def source_channel_ids(self) -> np.ndarray:
        """Acquisition-system channel ids behind each recording row.

        Homebrew: the ``wb_channels`` dataset. NWB: electrode ids.
        """

    @abstractmethod
    def list_probes(self) -> list[str] | None:
        """Probe names, or None when the recording defines none."""

    @abstractmethod
    def probe_channels(self, probe: str) -> np.ndarray:
        """``[chan0, chan1)`` channel-index range of ``probe``."""

    @abstractmethod
    def set_probe(self, probe: str, channels) -> None:
        """Define/replace a probe's channel range."""

    @abstractmethod
    def virtual_ref(self, ref_type: str, probe: str) -> np.ndarray:
        """Precomputed common reference trace (``cmr``/``car``) per probe."""

    @abstractmethod
    def set_virtual_ref(self, ref_type: str, probe: str, trace: np.ndarray) -> None:
        """Store a computed reference trace."""


class AnalysisState(ABC):
    """Persistence contract for analysis settings and results."""

    @abstractmethod
    def get_window(self) -> tuple:
        """Analysis window ``(start, end)`` in absolute samples."""

    @abstractmethod
    def set_window(self, start: int, end: int) -> None:
        """Set the analysis window in absolute samples."""

    @abstractmethod
    def get_namespace(self, name: str) -> dict | None:
        """All settings of a namespace (e.g. the ``"lfp"`` filter settings).

        Returns None when the namespace does not exist. ``None`` values
        round-trip (the HDF5 backend uses the ``"None"`` sentinel).
        """

    @abstractmethod
    def set_namespace(self, name: str, mapping: dict) -> None:
        """Write every key/value of ``mapping`` into the namespace."""

    @abstractmethod
    def get_value(self, name: str, key: str):
        """Single setting value; KeyError when namespace or key is missing."""

    @abstractmethod
    def set_value(self, name: str, key: str, value) -> None:
        """Write a single setting value (stored exactly as given)."""

    @abstractmethod
    def get_attrs(self, name: str) -> dict:
        """Raw namespace mapping, without sentinel decoding."""

    @abstractmethod
    def get_data(self, group: str, name: str) -> np.ndarray:
        """Dataset ``<group>/<name>`` (bursts, CSD geometry, freq bands...)."""

    @abstractmethod
    def set_data(self, group: str, name: str, data) -> None:
        """Create/replace dataset ``<group>/<name>``."""
