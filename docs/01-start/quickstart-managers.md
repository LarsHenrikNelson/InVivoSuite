---
kernelspec:
  name: python3
  display_name: Python 3
---

(quickstart-managers)=

# Quickstart: the manager layer

The manager classes wrap a recording file (the homebrew HDF5 format) and
orchestrate extraction: analysis-window resolution, per-channel scaling,
common referencing, filtering and downsampling. `SpkLFPManager` is the
full stack — it combines the spike, LFP and spike–LFP managers.

This quickstart builds a synthetic recording on disk (the same builders
the test suite uses), so it runs anywhere:

```{code-cell} python
:tags: [hide-cell]

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["figure.dpi"] = 110
```

```{code-cell} python
import tempfile
from pathlib import Path

from invivosuite import SpkLFPManager
from invivosuite.utils.testing import (
    build_synthetic_dataset,
    write_synthetic_files_streaming,
)

dataset = build_synthetic_dataset()
tmp = Path(tempfile.mkdtemp())
hdf5_path, ks_dir, _ = write_synthetic_files_streaming(
    tmp / "recording.hdf5", tmp / "kilosort", dataset
)

manager = SpkLFPManager(hdf5_path)
manager.set_callback(lambda message: None)  # silence progress prints
manager.set_filter(
    "lfp", filter_type="butterworth_zero", order=4,
    highpass=0.5, lowpass=300, sample_rate=1000,
)
manager.set_filter(
    "spike", filter_type="butterworth_zero", order=4,
    highpass=300, sample_rate=40_000,
)
manager.compute_virtual_ref("cmr", probe="all")
manager.load_kilosort(ks_dir, matlab_indexing=True)
print(manager.n_chans, "channels @", manager.sample_rate(), "Hz")
```

Extract the LFP band for every channel, referenced and downsampled to
1 kHz in one call:

```{code-cell} python
lfp = manager.multichan_acq("lfp", ref_type="cmr")
print(lfp.shape, "(channels, samples @ 1 kHz)")
```

Window arithmetic: `start`/`end` arguments are **relative to the analysis
window stored with the recording** — `start=40_000` means "one second
into the file's window", not absolute sample 40 000:

```{code-cell} python
second = manager.multichan_acq("lfp", ref_type="cmr", start=0, end=40_000)
print(second.shape, "-> one second of wideband becomes", second.shape[1], "LFP samples")
```

```{code-cell} python
t = np.arange(second.shape[1]) / 1_000
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(t, second[0], label="channel 0 (surface)")
ax.plot(t, second[4], label="channel 4 (deep)")
ax.set(xlabel="time (s)", ylabel="µV", title="CMR-referenced LFP, first second")
ax.legend()
plt.show()
```

The spike side is already loaded (`load_kilosort` above); the spike–LFP
analyses, spike removal and CSD pipeline on this same manager are covered
in the principles chapters and the worked examples.
