---
kernelspec:
  name: python3
  display_name: Python 3
---

# Spike removal: why referencing comes after

Spikes are not confined to the spike band. Their (band-limited) ringing
extends far below 300 Hz, so raw wideband spikes bleed straight into the
LFP band — and any gamma-band phase analysis would measure the spikes, not
the brain. Worse, the standard fix (common-median referencing) *spreads*
the contamination: the reference trace itself contains spike transients,
and subtracting it remixes them into every "clean" channel.

This chapter demonstrates both effects on synthetic ground truth and shows
the removal kernel fixing them. **Order matters: remove spikes from the
raw wideband with `ref_type="none"` *before* any CMR/CAR referencing** —
the manager pipeline (`remove_spikes_wideband` → `get_clean_lfp` → `csd`)
enforces this, and so should you.

```{code-cell} python
:tags: [hide-cell]

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from invivosuite.functions.filter_functions import butterworth_zero
from invivosuite.functions.simulation.laminar_sim import build_laminar_recording
from invivosuite.functions.spike_lfp_functions.spike_removal import (
    remove_spikes,
    spike_windows,
)

plt.rcParams["figure.dpi"] = 110
```

## Ground truth with spikes injected

```{code-cell} python
data = build_laminar_recording(
    n_chans=8, fs=40_000, duration_s=2.0,
    gamma_hz=60.0, gamma_amp=25.0, gamma_phase_per_chan=1.0,
    theta_hz=8.0, theta_amp=50.0, noise_sd=8.0,
    spike_rates=(20.0, 8.0), spike_amps=300.0,
    cluster_channels=[4, 2], seed=42,
)
fs = 40_000
acqs = data["acqs"].astype(np.float64)   # contaminated wideband
clean = data["clean"]                    # ground truth: no spikes
spike_times = data["spike_times"]
templates = data["templates"]            # one template per cluster
```

Zoom in on one spike: the wideband trace carries the full LFP *plus* the
spike.

```{code-cell} python
t0 = int(spike_times[0])
zoom = slice(max(0, t0 - 1200), min(t0 + 1200, acqs.shape[1]))
t_zoom_ms = (np.arange(zoom.start, zoom.stop) - t0) / (fs / 1000)

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(t_zoom_ms, acqs[4, zoom], label="channel 4 (raw + spike)")
ax.plot(t_zoom_ms, clean[4, zoom], label="channel 4 (ground truth)", alpha=0.7)
ax.set(xlabel="time relative to spike (ms)", ylabel="µV")
ax.legend()
plt.show()
```

## Remove the spikes (template subtraction + spatial repair)

```{code-cell} python
cleaned, diag = remove_spikes(
    acqs,
    spike_times=spike_times,
    template_idx=data["spike_clusters"],  # 1 template per cluster
    templates=templates,
    method="hybrid",
    interpolation_kind="spatial",
    detect_on=lambda x: butterworth_zero(
        x, order=4, sample_rate=fs, highpass=300
    ),
    return_diagnostics=True,
)
print("diagnostics:", sorted(diag))
```

```{code-cell} python
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(t_zoom_ms, acqs[4, zoom], label="raw", alpha=0.6)
ax.plot(t_zoom_ms, cleaned[4, zoom], label="after removal")
ax.plot(t_zoom_ms, clean[4, zoom], "--", label="ground truth")
ax.set(xlabel="time relative to spike (ms)", ylabel="µV", title="Same spike, before/after removal")
ax.legend()
plt.show()
```

## The referencing trap

The common-median reference is the median *across channels* — computed on
whatever data you give it:

```{code-cell} python
cmr_raw = np.median(acqs, axis=0)
cmr_removed = np.median(cleaned, axis=0)

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(t_zoom_ms, cmr_raw[zoom], label="CMR of raw (contaminated)")
ax.plot(t_zoom_ms, cmr_removed[zoom], label="CMR of spike-removed")
ax.set(xlabel="time relative to spike (ms)", ylabel="µV",
       title="The reference trace contains spike transients")
ax.legend()
plt.show()
```

The CMR of the raw data dips at the spike: subtracting that reference
*from every channel* injects a copy of the spike into channels the spike
never touched. This is the mechanism the "removal before referencing"
rule prevents.

## Outcome: gamma phase fidelity

Band-limit to gamma (45–85 Hz), take the analytic phase, and measure the
circular phase error against ground truth — locally (inside the spike
windows) and globally. This mirrors the benchmark in
`tests/test_spike_removal.py`, so the printed numbers can be compared
against the recorded baselines:

```{code-cell} python
def band(x):
    return butterworth_zero(np.asarray(x, dtype=float), 4, fs, highpass=45, lowpass=85)

def phase(x):
    return np.angle(signal.hilbert(band(x), axis=1))

# Per-channel spike windows (template-covered channels), dilated like the
# test-suite benchmark so the adjacent ringing is included.
wins = spike_windows(spike_times, data["spike_clusters"], templates=templates)
mask = np.zeros_like(acqs, dtype=bool)
for c in range(acqs.shape[0]):
    for s, e in wins[c]:
        mask[c, max(0, s - 82): min(acqs.shape[1], e + 82)] = True

print("mean |gamma phase error|")
for name, x in (("raw", acqs), ("removed", cleaned)):
    err = np.abs(np.angle(np.exp(1j * (phase(x) - phase(clean)))))
    print(
        f"  {name:8s}  local {np.degrees(err[mask].mean()):5.2f}°"
        f"   global {np.degrees(err.mean()):5.2f}°"
    )
```

Compare the two printed numbers: that gap is the entire reason the
spike-removal pipeline exists before any gamma-band or CSD analysis.
