---
kernelspec:
  name: python3
  display_name: Python 3
---

(quickstart-functions)=

# Quickstart: the function layer

Everything below the manager classes is plain NumPy in, plain NumPy out:
arrays shaped `(n_chans, n_samples)` with time along axis 1, and spike
times as sample indices into the wideband. No recording file is needed.

```{code-cell} python
:tags: [hide-cell]

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["figure.dpi"] = 110
```

Build a synthetic laminar recording with known ground truth (this is the
same generator the test suite uses — no real data required):

```{code-cell} python
from invivosuite.functions.simulation.laminar_sim import build_laminar_recording

rec = build_laminar_recording(n_chans=8, fs=40_000, duration_s=1.0, seed=0)
acqs = rec["acqs"]
print(acqs.shape, acqs.dtype)
print("ground truth available:", sorted(k for k in rec if k != "acqs"))
```

Filter the wideband into an LFP band and downsample — filtering handles
`(n_chans, n_samples)` or 1-D arrays transparently:

```{code-cell} python
from invivosuite.functions.filter_functions import butterworth_zero, downsample

lfp = butterworth_zero(
    acqs.astype(float), order=4, sample_rate=40_000, highpass=1, lowpass=300
)
lfp_1khz = downsample(lfp, sample_rate=40_000, resample_freq=1_000, up_sample=3)
print(lfp.shape, "->", lfp_1khz.shape)
```

```{code-cell} python
t = np.arange(lfp_1khz.shape[1]) / 1_000
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(t, lfp_1khz[0], label="channel 0")
ax.plot(t, lfp_1khz[4], label="channel 4", alpha=0.7)
ax.set(xlabel="time (s)", ylabel="µV", title="LFP band, two depths")
ax.legend()
plt.show()
```

Every analysis in the package follows this shape — a function taking
arrays (plus explicit settings) and returning arrays. When you outgrow
that and need recording-level bookkeeping (referencing, persisted filter
settings, chunked reads), move up to the manager layer — see
{ref}`quickstart (managers) <quickstart-managers>`.
