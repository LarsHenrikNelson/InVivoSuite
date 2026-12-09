"""Pure-NumPy in-memory store implementing both backend contracts.

Used by `tests/test_store_contract.py` to prove the analysis layer is
format-agnostic: the same manager battery must produce identical results on
`InMemoryStore` and `HDF5Store`. Also handy as a fast, disk-free backend for
tests of new analyses.
"""

import numpy as np

from .base import AnalysisState, RecordingStore


class InMemoryStore(RecordingStore, AnalysisState):
    """Recording + analysis state held entirely in NumPy arrays and dicts."""

    def __init__(
        self,
        acqs,
        coeffs=None,
        means=None,
        sample_rate=40000.0,
        wb_channels=None,
        units=None,
        timestamps=None,
        identifier="memory",
    ):
        self.identifier = identifier
        self._acqs = np.asarray(acqs)
        n_chans, n_samples = self._acqs.shape
        self._coeffs = (
            np.ones(n_chans, dtype=float)
            if coeffs is None
            else np.asarray(coeffs, dtype=float)
        )
        if means is None:
            # Same definition as HDF5Store.create: per-channel mean of the
            # scaled recording.
            means = (self._acqs.astype(float) * self._coeffs[:, np.newaxis]).mean(
                axis=1
            )
        self._means = np.asarray(means, dtype=float)
        if np.isscalar(sample_rate):
            self._sample_rate = np.full(n_chans, float(sample_rate))
        else:
            self._sample_rate = np.asarray(sample_rate, dtype=float)
        self._wb = (
            np.arange(n_chans) if wb_channels is None else np.asarray(wb_channels)
        )
        self._units = (
            np.array([b"uV"] * n_chans) if units is None else np.asarray(units)
        )
        self._timestamps = (
            np.zeros(n_chans) if timestamps is None else np.asarray(timestamps, float)
        )
        self._probes = {"all": np.array([0, n_chans])}
        self._channel_maps: dict = {}
        self._refs: dict = {}
        self._namespaces: dict = {}
        self._datasets: dict = {}
        self._window = [0, n_samples]

    # ------------------------------------------------------------------
    # RecordingStore
    # ------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        return self._acqs.shape[0]

    @property
    def n_samples(self) -> int:
        return self._acqs.shape[1]

    def read_raw(self, channels, start=0, stop=None) -> np.ndarray:
        if stop is None:
            stop = self._acqs.shape[1]
        if channels is None:
            return self._acqs[:, start:stop]
        if isinstance(channels, (int, np.integer)):
            return self._acqs[channels, start:stop][np.newaxis, :]
        return self._acqs[np.asarray(channels), start:stop]

    def conversion(self, channels):
        if channels is None:
            return self._coeffs.copy()
        if isinstance(channels, (int, np.integer)):
            return self._coeffs[channels]
        return self._coeffs[np.asarray(channels)].copy()

    def offset(self, channels):
        if channels is None:
            return -self._means.copy()
        if isinstance(channels, (int, np.integer)):
            return -self._means[channels]
        return -self._means[np.asarray(channels)].copy()

    def compute_means(self) -> None:
        self._means = (
            self._acqs.astype(float) * self._coeffs[:, np.newaxis]
        ).mean(axis=1)

    def sample_rate(self, channel: int = 0):
        return self._sample_rate[channel]

    def starting_time(self, channel: int = 0):
        return self._timestamps[channel]

    def source_channel_ids(self) -> np.ndarray:
        return self._wb.copy()

    def channel_units(self, channel: int | None = None):
        return self._units.copy() if channel is None else self._units[channel]

    def list_probes(self):
        return list(self._probes.keys())

    def probe_channels(self, probe: str) -> np.ndarray:
        if probe not in self._probes:
            raise AttributeError(f"{probe} does not exist.")
        return self._probes[probe].copy()

    def set_probe(self, probe: str, channels) -> None:
        self._probes[probe] = np.asarray(channels)

    def virtual_ref(self, ref_type: str, probe: str) -> np.ndarray:
        if (ref_type, probe) not in self._refs:
            raise AttributeError(f"{probe} does not exist.")
        return self._refs[(ref_type, probe)].copy()

    def set_virtual_ref(self, ref_type: str, probe: str, trace) -> None:
        self._refs[(ref_type, probe)] = np.asarray(trace)

    # ------------------------------------------------------------------
    # AnalysisState
    # ------------------------------------------------------------------

    def get_window(self) -> tuple:
        return (self._window[0], self._window[1])

    def set_window(self, start, end) -> None:
        self._window = [start, end]

    def get_namespace(self, name: str) -> dict | None:
        if name not in self._namespaces:
            return None
        return dict(self._namespaces[name])

    def set_namespace(self, name: str, mapping: dict) -> None:
        self._namespaces.setdefault(name, {}).update(dict(mapping))

    def get_value(self, name: str, key: str):
        if name not in self._namespaces:
            raise KeyError(f"{name} does not exist.")
        if key not in self._namespaces[name]:
            raise KeyError(f"{key} is not an attribute of {name}.")
        return self._namespaces[name][key]

    def set_value(self, name: str, key: str, value) -> None:
        self._namespaces.setdefault(name, {})[key] = value

    def get_attrs(self, name: str) -> dict:
        if name not in self._namespaces:
            raise KeyError(f"{name} settings do not exist in file. Use set_pxx")
        return dict(self._namespaces[name])

    def get_data(self, group: str, name: str) -> np.ndarray:
        if (group, name) not in self._datasets:
            if group not in {g for g, _ in self._datasets}:
                raise AttributeError(f"{group} does not exist.")
            raise AttributeError(f"{name} does not exist.")
        return self._datasets[(group, name)].copy()

    def set_data(self, group: str, name: str, data) -> None:
        self._datasets[(group, name)] = np.asarray(data)
