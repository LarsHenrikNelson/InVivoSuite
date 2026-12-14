---
execute:
  skip: true
---

# Worked example: the recording

```{note}
The example recording ships as a checksummed GitHub release asset and is
fetched on demand by `invivosuite.examples` (see the
[API reference](../05-reference/api/invivosuite-examples.md)). These pages
are ready to execute the moment the first data release is published — until
then they are skipped at build time (roadmap: `docs-site.md`, Phase 3).
```

This chapter walks a real recording through the base extraction pipeline:
analysis window, filter settings, common referencing, and chunked
extraction. For the spike half, see the [spike-data tour](spike-data-tour.md).

## Open the recording

```{code-cell} python
from invivosuite.examples import fetch_recording
from invivosuite import AcqManager

hdf5_path = fetch_recording()
manager = AcqManager(hdf5_path)
print("probes:", manager.probes)
print("sample rate:", manager.sample_rate(), "Hz")
print("shape (chans, samples):", manager.shape)
print("analysis window:", manager.start, "→", manager.end)
```

The **analysis window** (`id/start/end` attributes of the file) defines the
segment of the recording your analyses target. Every `start`/`end` argument
you pass to manager methods is *relative to this window* — `start=0` means
"the beginning of the analysis window", not sample zero of the file.

## Filter settings live with the data

```{code-cell} python
manager.set_filter(
    "lfp",
    filter_type="butterworth_zero",
    order=4,
    highpass=0.5,
    lowpass=300,
    sample_rate=1000,   # target LFP rate: wideband is downsampled to this
)
manager.set_filter(
    "spike",
    filter_type="butterworth_zero",
    order=4,
    highpass=300,
    sample_rate=manager.sample_rate(),
)
print(manager.get_filter("lfp"))
```

Settings persist inside the recording file (or in a YAML sidecar with
`state="yaml"` — see [state backends](../04-howto/state-backends.md)) and
are adopted by every manager that opens the file afterwards.

## Common referencing

```{code-cell} python
manager.compute_virtual_ref("cmr", probe="all")  # common-median
manager.compute_virtual_ref("car", probe="all")  # common-average
ref = manager.virtual_ref("cmr", probe="all")
print(ref.shape)
```

The reference traces are precomputed once over the whole window and stored
in the file; extraction then just subtracts the relevant slice.

## Extract

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

lfp = manager.multichan_acq("lfp", ref_type="cmr", probe="all")
print(lfp.shape)

t = np.arange(lfp.shape[1]) / 1000
fig, ax = plt.subplots(figsize=(8, 3))
for channel in (0, lfp.shape[0] // 2, lfp.shape[0] - 1):
    ax.plot(t, lfp[channel], label=f"channel {channel}", lw=0.8)
ax.set(xlabel="time (s)", ylabel="µV", title="CMR-referenced LFP")
ax.legend()
plt.show()
```

`multichan_acq` handles scaling → referencing → filtering → downsampling
in one call; `acq(channel, ...)` is the single-channel equivalent, and
`avg_acq` chunks long windows. All three accept `start`/`end` window-
relative sub-selections, so a 10-minute recording never has to be read
whole.
