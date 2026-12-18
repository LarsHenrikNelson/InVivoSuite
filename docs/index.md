---
short_title: InVivoSuite
kernelspec:
  name: python3
  display_name: Python 3
---

# InVivoSuite

InVivoSuite analyzes in-vivo electrophysiology: spike data (Kilosort
output) and LFPs recorded with multisite silicon probes, stored as HDF5.
It is plain NumPy end to end — there are no `neo`/`quantities` unit arrays,
no required object interfaces, and the heavy numeric kernels are numba-
compiled for speed.

The package is deliberately **layered**:

| Layer | Import | Needs a recording file? | Use it for |
|---|---|---|---|
| **Function libraries** | `invivosuite.functions.*`, `invivosuite.csd`, `invivosuite.spectral` | No | The analyses themselves: filtering, spike removal, STTC + surrogates, CWT phase, kCSD, circular statistics. Plain arrays in, plain arrays out. |
| **Manager classes** | `invivosuite.acq` (`AcqManager`, `SpkManager`, `LFPManager`, `SpkLFPManager`) | Yes (HDF5) | Orchestration over a recording: window resolution, scaling, referencing, filter settings, chunked extraction, persistence, NWB export. |

```{code-cell} python
:tags: [hide-cell]

# The whole package imports cleanly in the docs environment.
import invivosuite

print(f"invivosuite {invivosuite.__name__} loaded")
```

You never *have* to touch the manager classes — every analysis exists as a
function on plain arrays. The managers exist because real recordings need
bookkeeping (channel maps, per-channel calibration, common referencing,
filter settings persisted next to the data) and because long extractions
need chunking. See {ref}`design notes <design-notes>` for why the package
is shaped this way.

## How to read this book

- **Start** — installation and two quickstarts (one per layer).
- **Principles** — why each analysis works, with executed examples on
  synthetic ground truth. These chapters show what each method gets *right
  and wrong*, so results are never interpreted blindly.
- **Worked examples** — the same workflows on a real example recording.
- **How-to** — task recipes (filters, state backends, Kilosort, NWB, PL2).
- **Reference** — the complete API, generated from the docstrings.
- **Explanations** — design notes and the package-wide conventions
  (analysis-window arithmetic, spike-time indexing, phase conventions).

## Where to start

If you have a converted HDF5 recording and a Kilosort directory, read
{ref}`quickstart (managers) <quickstart-managers>`; if you just want to try
an algorithm on arrays, read {ref}`quickstart (functions) <quickstart-functions>`.
