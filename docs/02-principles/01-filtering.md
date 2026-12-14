---
kernelspec:
  name: python3
  display_name: Python 3
---

# Filtering: causality, phase and the notch

Filtering looks mechanical, but the choices change your results. The two
questions that matter for electrophysiology: does the filter **delay** the
signal (causality/group delay), and does it **distort the shape** of
transients (phase distortion)? The function layer exposes every variant
explicitly — one-pass IIR (`butterworth`, `iirnotch`), zero-phase
(`butterworth_zero`, `iirnotch_zero`), FIR designs (`fir_zero_*`, `remez_*`)
— so nothing is hidden behind a default.

```{code-cell} python
:tags: [hide-cell]

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from invivosuite.functions.filter_functions import (
    filter_array,
    iirnotch,
    iirnotch_zero,
)

plt.rcParams["figure.dpi"] = 110
rng = np.random.default_rng(7)
fs = 1000.0
t = np.arange(int(10 * fs)) / fs
x = (
    40 * np.sin(2 * np.pi * 8 * t)        # theta, the signal of interest
    + 30 * np.sin(2 * np.pi * 0.2 * t)    # slow drift
    + 40 * np.sin(2 * np.pi * 60 * t)     # line noise
    + rng.normal(0, 5, t.size)            # white noise
)
```

## The notch: one-pass vs zero-phase

```{code-cell} python
one_pass = iirnotch(x, freq=60.0, q=30.0, fs=fs)
zero_phase = iirnotch_zero(x, freq=60.0, q=30.0, fs=fs)

f, p_raw = signal.welch(x, fs, nperseg=2048)
_, p_one = signal.welch(one_pass, fs, nperseg=2048)
_, p_zero = signal.welch(zero_phase, fs, nperseg=2048)

fig, ax = plt.subplots(figsize=(7, 3))
ax.semilogy(f, p_raw, color="0.6", label="raw")
ax.semilogy(f, p_one, label="iirnotch (one-pass)")
ax.semilogy(f, p_zero, "--", label="iirnotch_zero (filtfilt)")
ax.set(xlim=(0, 120), xlabel="Frequency (Hz)", ylabel="PSD (µV²/Hz)")
ax.legend()
plt.show()
```

Both kill the 60 Hz line. The difference is what happens to *everything
else*: `iirnotch` is a causal IIR filter — its output is delayed by the
filter's group delay (several milliseconds at these settings), and every
transient arrives late and asymmetric. `iirnotch_zero` runs the filter
forwards and backwards (`filtfilt`), so the output is time-aligned with the
input — at the cost of being acausal: samples near an event "know" about
the event, and the segment edges show startup transients.

Make the delay concrete with a sharp transient:

```{code-cell} python
pulse = np.zeros_like(x)
pulse[int(5 * fs) : int(5 * fs) + 3] = 800.0  # 3 ms transient at t = 5 s

fig, ax = plt.subplots(figsize=(7, 3))
for data, label in ((one_pass, "one-pass"), (zero_phase, "zero-phase")):
    mixed = iirnotch(x + pulse, freq=60.0, q=30.0, fs=fs)  # for scale
    filtered = iirnotch(pulse, freq=60.0, q=30.0, fs=fs) if label == "one-pass" else iirnotch_zero(pulse, freq=60.0, q=30.0, fs=fs)
    zoom = slice(int(4.99 * fs), int(5.04 * fs))
    ax.plot(t[zoom], filtered[zoom], label=label)
ax.axvline(5.0, color="k", lw=0.8, ls=":")
ax.set(xlabel="time (s)", ylabel="µV", title="Filtered response to a 3 ms transient")
ax.legend()
plt.show()

peak_one = t[np.argmax(iirnotch(pulse, freq=60.0, q=30.0, fs=fs))]
peak_zero = t[np.argmax(iirnotch_zero(pulse, freq=60.0, q=30.0, fs=fs))]
print(f"one-pass peak at {peak_one * 1000:.1f} ms; zero-phase peak at {peak_zero * 1000:.1f} ms")
```

The one-pass peak lands *after* the true event time; the zero-phase peak
lands on it. **Practical consequence:** for spike-locked analyses
(cross-correlation with spikes, phase at spike time), never use a one-pass
IIR — the phase you measure belongs to the filter, not the brain. For
causal, online settings (closed-loop experiments), a one-pass filter is
the only choice, and its delay must be accounted for.

## Band-pass via `filter_array`

`filter_array` is the dispatcher the managers use: it takes a `filter_type`
string (see `Filters` in `invivosuite.functions.filter_functions`) and the
band edges, and applies the matching kernel:

```{code-cell} python
lfp = filter_array(
    x, sample_rate=fs, filter_type="butterworth_zero",
    order=4, highpass=1, lowpass=300,
)

f2, p_lfp = signal.welch(lfp, fs, nperseg=2048)
fig, ax = plt.subplots(figsize=(7, 3))
ax.semilogy(f, p_raw, color="0.6", label="raw")
ax.semilogy(f2, p_lfp, label="butterworth_zero 1–300 Hz")
ax.set(xlim=(0, 500), xlabel="Frequency (Hz)", ylabel="PSD (µV²/Hz)")
ax.legend()
plt.show()
```

Note what the band-pass kept: the line noise at 60 Hz is *inside* the
1–300 Hz LFP band. That is why `set_filter` has an independent
`notch_filter=True` flag — in the manager pipeline the notch is applied
with `iirnotch_zero` *after* the band-pass, on the zero-phase path, so the
LFP stays time-aligned.
