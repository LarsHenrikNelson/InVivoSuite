"""YAML sidecar backend for `AnalysisState`.

Stores analysis settings and results in a human-readable, diffable YAML file
next to the recording (``<recording>.invivo.yaml`` by default). This keeps
the recording file pristine (important for read-only/shared NWB files) and
makes the "who ran which settings" provenance record version-controllable and
backend neutral: the same YAML works for homebrew HDF5 and NWB recordings
alike.

File layout::

    format: invivosuite-state
    version: 1
    window:
      start: 0
      end: 160000
    settings:
      lfp:
        filter_type: butterworth_zero
        order: 4
        highpass: 0.5
        high_width: null
    data:
      csd:
        all: [0.0, 50.0, 100.0]
      lfp_bursts:
        '4': [[...], [...]]

Design notes:

- Scalars round-trip natively (ints, floats, bools, strings, None) — no
  sentinel strings, unlike the HDF5 attribute backend.
- Arrays are stored inline as nested lists and read back with
  ``np.asarray`` (ints/floats normalize to int64/float64). This is
  appropriate for analysis state (bursts, geometry, maps, matrices);
  recording-sized arrays (raw traces, virtual references) belong to the
  `RecordingStore`, never here. A warning fires above ~500k elements.
- Every write is a load-modify-atomic-replace cycle, so concurrent managers
  on one file are last-write-wins (coarser than HDF5, but predictable).
- `adopt_from` seeds a fresh YAML from an existing backend (the in-file
  state groups of a legacy homebrew HDF5 recording) so switching to YAML
  never loses the settings record; the legacy copies stay in place.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import yaml

from .base import AnalysisState

FORMAT_KEY = "format"
FORMAT_NAME = "invivosuite-state"
VERSION_KEY = "version"
LARGE_ARRAY_ELEMENTS = 500_000


def _to_yaml_value(value):
    """Normalize numpy containers/scalars into plain YAML-safe Python."""
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        if array.size > LARGE_ARRAY_ELEMENTS:
            warnings.warn(
                f"Storing an array with {array.size} elements in the YAML "
                "state backend; recording-sized arrays belong in the "
                "recording backend, not the sidecar."
            )
        return array.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, tuple):
        return [_to_yaml_value(item) for item in value]
    if isinstance(value, list):
        return [_to_yaml_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_yaml_value(item) for key, item in value.items()}
    return value


class YamlState(AnalysisState):
    """`AnalysisState` persisted as one human-readable YAML file."""

    # Namespaces/groups copied by `adopt_from` from a legacy backend. These
    # mirror the documented homebrew schema; recording-side groups (probes,
    # cmr/car, ai) stay in the recording backend on purpose.
    SETTINGS_NAMESPACES = (
        "spike",
        "lfp",
        "cwt",
        "spectrogram",
        "periodogram",
        "multitaper",
        "welch",
        "metadata",
    )
    DATA_GROUPS = (
        "lfp_bursts",
        "csd",
        "channel_maps",
        "freq_bands",
        "whitening_matrix",
    )

    def __init__(self, path: str | Path):
        self.path = Path(path)

    # ------------------------------------------------------------------
    # File helpers
    # ------------------------------------------------------------------

    def exists(self) -> bool:
        return self.path.exists()

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        with open(self.path, "r", encoding="utf-8") as file:
            doc = yaml.safe_load(file)
        return doc if doc else {}

    def _save(self, doc: dict) -> None:
        doc.setdefault(FORMAT_KEY, FORMAT_NAME)
        doc.setdefault(VERSION_KEY, 1)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as file:
            yaml.safe_dump(doc, file, sort_keys=False, default_flow_style=None)
        os.replace(tmp_path, self.path)

    # ------------------------------------------------------------------
    # AnalysisState: window
    # ------------------------------------------------------------------

    def get_window(self) -> tuple:
        doc = self._load()
        window = doc.get("window")
        if not window or "start" not in window or "end" not in window:
            raise KeyError(f"window does not exist in {self.path}.")
        return (window["start"], window["end"])

    def set_window(self, start, end) -> None:
        doc = self._load()
        doc["window"] = {
            "start": _to_yaml_value(start),
            "end": _to_yaml_value(end),
        }
        self._save(doc)

    # ------------------------------------------------------------------
    # AnalysisState: settings namespaces
    # ------------------------------------------------------------------

    def get_namespace(self, name: str) -> dict | None:
        doc = self._load()
        settings = doc.get("settings") or {}
        if name not in settings:
            return None
        return dict(settings[name])

    def set_namespace(self, name: str, mapping: dict) -> None:
        doc = self._load()
        settings = doc.setdefault("settings", {})
        namespace = settings.setdefault(name, {})
        for key, value in mapping.items():
            namespace[key] = _to_yaml_value(value)
        self._save(doc)

    def get_value(self, name: str, key: str):
        doc = self._load()
        settings = doc.get("settings") or {}
        if name not in settings:
            raise KeyError(f"{name} does not exist.")
        if key not in settings[name]:
            raise KeyError(f"{key} is not an attribute of {name}.")
        return settings[name][key]

    def set_value(self, name: str, key: str, value) -> None:
        doc = self._load()
        settings = doc.setdefault("settings", {})
        settings.setdefault(name, {})[key] = _to_yaml_value(value)
        self._save(doc)

    def get_attrs(self, name: str) -> dict:
        doc = self._load()
        settings = doc.get("settings") or {}
        if name not in settings:
            raise KeyError(f"{name} settings do not exist in file. Use set_pxx")
        return dict(settings[name])

    # ------------------------------------------------------------------
    # AnalysisState: named datasets
    # ------------------------------------------------------------------

    def get_data(self, group: str, name: str) -> np.ndarray:
        doc = self._load()
        data = doc.get("data") or {}
        if group not in data:
            raise AttributeError(f"{group} does not exist.")
        if name not in data[group]:
            raise AttributeError(f"{name} does not exist.")
        return np.asarray(data[group][name])

    def set_data(self, group: str, name: str, data) -> None:
        doc = self._load()
        groups = doc.setdefault("data", {})
        groups.setdefault(group, {})[name] = _to_yaml_value(data)
        self._save(doc)

    # ------------------------------------------------------------------
    # Adoption of legacy in-file state
    # ------------------------------------------------------------------

    def adopt_from(self, store) -> None:
        """Seed this (fresh) YAML from an existing backend.

        Copies the analysis window, every known settings namespace and every
        known data group (see the class constants). Missing entries are
        skipped; recording-side groups (probes, ``cmr``/``car``, ``ai``)
        stay in the recording backend on purpose. The legacy copies are left
        untouched, so nothing is ever lost by adopting.
        """
        doc = self._load()
        try:
            start, end = store.get_window()
            doc["window"] = {
                "start": _to_yaml_value(start),
                "end": _to_yaml_value(end),
            }
        except KeyError:
            pass
        settings = doc.setdefault("settings", {})
        for name in self.SETTINGS_NAMESPACES:
            namespace = store.get_namespace(name)
            if namespace:
                settings[name] = {
                    key: _to_yaml_value(value) for key, value in namespace.items()
                }
        data = doc.setdefault("data", {})
        child_names = getattr(store, "child_names", None)
        for group in self.DATA_GROUPS:
            if child_names is None:
                break
            for child in child_names(group):
                try:
                    array = store.get_data(group, child)
                except (AttributeError, KeyError):
                    continue
                data.setdefault(group, {})[child] = _to_yaml_value(array)
        self._save(doc)
