# `invivosuite.acq.load_ad`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/load_ad.py)

## Functions

### `load_pl2_acqs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/load_ad.py#L28)

```python
load_pl2_acqs(pl2_path: str | Path, save_path: str | Path = '', start: int = 0, end: int | None = None)
```

Convert a Plexon PL2 file into a homebrew HDF5 recording.

Enabled ``WB*`` analog channels become the wideband recording; enabled
``AI*`` analog channels (e.g. the signals that drive lasers for
optogenetic stimulation) are stored in the ``ai`` group with their
per-channel sample rate, scaling, units, first-sample timestamp and
source name. Channels are read from the PL2 and written to the HDF5 one
at a time, so peak memory is a single channel rather than the whole
recording.

**Parameters:**

- **pl2_path** (`str | Path`) — Path to the PL2 file (Windows + Plexon DLL required).
- **save_path** (`str | Path`, default: `''`) — HDF5 output path; defaults to the PL2 path with an ``.hdf5`` suffix. A directory writes ``<pl2 stem>.hdf5`` into it.
- **start** (`int`, default: `0`) — First sample of the conversion window.
- **end** (`int | None`, default: `None`) — Last sample (exclusive); None = end of the recording.

**Returns:**

- An `AcqManager` bound to the new HDF5 file, or None when the PL2
- file could not be read.

**Raises:**

- `ValueError` — When the PL2 file contains no enabled ``WB*`` channels.

### `load_hdf5_acqs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/load_ad.py#L183)

```python
load_hdf5_acqs(directory: str)
```

Load every HDF5 file under ``directory`` into a list of ``AcqManager``
instances (lazy — the files stay on disk and data is only read on access).

Returns base ``AcqManager`` instances (the data-access layer). Wrap them
in ``SpkLFPManager`` (via ``invivosuite.acq.SpkLFPManager``) before
running spike/LFP analyses.
