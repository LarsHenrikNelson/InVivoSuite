# State backends

Analysis *settings* (filter settings, analysis window, CSD geometry,
per-analysis results) are separate from the recording data and live behind
the `AnalysisState` contract. Two backends ship:

| Backend | Storage | Notes |
|---|---|---|
| `"hdf5"` (default) | inside the recording file | Historical behavior; recording and settings share one file. |
| `"yaml"` | `<recording>.invivo.yaml` sidecar | Human-readable, diff-able, git-friendly. |

```python
from invivosuite import SpkLFPManager

manager = SpkLFPManager("recording.hdf5", state="yaml")
manager.set_filter("lfp", order=4, highpass=0.5, sample_rate=1000)
```

On first open with `state="yaml"`, any legacy in-file settings are adopted
into the YAML sidecar, so switching backends never loses the record — and
switching back to the default keeps the old in-file copy untouched.

Any object implementing `AnalysisState` can be passed directly:

```python
from invivosuite.acq.store import YamlState

custom = YamlState("recording.hdf5.invivo.yaml")
manager = SpkLFPManager("recording.hdf5", state=custom)
```

This is the seam that makes the analysis layer format-agnostic: the store
contracts in `invivosuite.acq.store.base` are the implementation guide for
new backends (NWB read path is on the roadmap). Read-only recordings open
in `"r"` mode, so backups and shared files analyze fine.
