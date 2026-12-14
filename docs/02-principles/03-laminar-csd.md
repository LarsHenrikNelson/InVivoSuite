---
kernelspec:
  name: python3
  display_name: Python 3
---

# CSD: from potentials to current sources

Extracellular potentials blur the underlying current sources across space;
the current source density (CSD) is the spatially high-passed quantity that
localizes them. On a laminar probe the relationship is Poisson's equation
in one dimension: `CSD = -σ ∂²V/∂z²`. This chapter builds a synthetic
laminar recording with known structure, estimates its CSD two ways — the
classic second spatial difference and the kernel CSD method — and shows
why spikes must be removed first.

```{code-cell} python
:tags: [hide-cell]

import matplotlib.pyplot as plt
import numpy as np

from invivosuite.csd import KCSD1D
from invivosuite.functions.simulation.laminar_sim import build_laminar_recording

plt.rcParams["figure.dpi"] = 110
```

## Synthetic laminar ground truth

```{code-cell} python
data = build_laminar_recording(
    n_chans=8, fs=40_000, duration_s=1.0,
    gamma_hz=60.0, gamma_amp=25.0, gamma_phase_per_chan=1.0,
    theta_hz=8.0, theta_amp=50.0,
    spike_rates=(20.0, 8.0), cluster_channels=[4, 2], seed=3,
)
potentials = data["clean"].astype(float)   # spike-free LFP, (8, n_time)
dz = 50.0                                  # contact spacing (µm)
depths = np.arange(8) * dz
fs = 40_000
```

The gamma oscillation carries **1 radian of phase lag per channel of
depth** — a spatially structured oscillation, which is exactly the
geometry CSD analysis is for.

## The classic estimator: second spatial difference

```{code-cell} python
sigma = 1.0
csd_diff = -sigma * (potentials[:-2] - 2 * potentials[1:-1] + potentials[2:]) / dz**2

fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
show = slice(0, 4000)  # first 100 ms
axes[0].imshow(potentials[:, show], aspect="auto", origin="upper", cmap="RdBu_r")
axes[0].set(title="Potential V (µV)", ylabel="channel", xlabel="time (ms)")
axes[1].imshow(csd_diff[:, show], aspect="auto", origin="upper", cmap="RdBu_r")
axes[1].set(title="CSD, 2nd difference", ylabel="channel (interior)", xlabel="time (ms)")
plt.show()
```

Differentiation is a spatial high-pass: sources sharpen and the estimate
sits on the *interior* contacts only (no neighbors at the edges). Its
weaknesses: it amplifies noise by `1/dz²`, assumes the potential varies
linearly between contacts, and cannot extrapolate beyond the array.

## Kernel CSD (kCSD)

kCSD models the sources with basis functions, builds the forward model
that maps sources → measured potentials, and inverts it with Tikhonov
regularization. The operator is precomputed once; estimating is a single
matrix multiplication — cheap even for long recordings.

```{code-cell} python
kcsd = KCSD1D(
    ele_pos=depths,          # (n_ele,) depths in µm
    pots=potentials,         # (n_ele, n_time)
    n_src_init=300,
    R_init=200.0,            # basis radius in the SAME unit as ele_pos (µm)
    gdx=10.0,                # estimation grid step (µm)
    lambd=0.05,              # Tikhonov regularization
)
csd_k = kcsd.values()        # (n_estm, n_time) on the estimation grid
print(csd_k.shape, "-> grid depths", kcsd.estm_x.min(), "to", kcsd.estm_x.max(), "µm")
```

```{code-cell} python
# One time slice: difference estimate at the contacts vs kCSD on its grid
t_slice = 2000
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(depths[1:-1], csd_diff[:, t_slice], "o-", label="2nd difference (contacts)")
ax.plot(kcsd.estm_x, csd_k[:, t_slice], label="kCSD (grid)")
ax.set(xlabel="depth (µm)", ylabel="CSD (a.u.)", title=f"CSD profile at t = {t_slice / fs * 1000:.0f} ms")
ax.legend()
plt.show()
```

The two estimators recover the same source pattern; kCSD additionally
*interpolates* between contacts, regularizes the noise amplification, and
extrapolates past the array edges. In practice the regularization is
chosen with `kcsd.cross_validate()` rather than fixed by hand.

## Why spikes must go first

The same second difference applied to the *contaminated* wideband:

```{code-cell} python
contaminated = data["acqs"].astype(float)
csd_dirty = -sigma * (contaminated[:-2] - 2 * contaminated[1:-1] + contaminated[2:]) / dz**2

fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
vmax = np.abs(csd_diff[:, show]).max()
axes[0].imshow(csd_dirty[:, show], aspect="auto", origin="upper", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
axes[0].set(title="CSD of contaminated data", ylabel="channel", xlabel="time (ms)")
axes[1].imshow(csd_diff[:, show], aspect="auto", origin="upper", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
axes[1].set(title="CSD of spike-free data", ylabel="channel", xlabel="time (ms)")
plt.show()
```

The spatial high-pass that is CSD's strength also *sharpens* single-contact
spike artifacts into enormous current dipoles. This is why the manager
pipeline runs `remove_spikes_wideband()` → `get_clean_lfp()` → `csd()` in
that order — and `SpkLFPManager.csd()` pulls its LFP through
`get_clean_lfp()` by default, so the ordering is enforced for you.
