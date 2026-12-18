---
kernelspec:
  name: python3
  display_name: Python 3
---

# Installation

InVivoSuite is developed with [uv](https://docs.astral.sh/uv/) and targets
Python ≥ 3.10 (the repository pins 3.12).

## With uv (recommended)

```bash
git clone https://github.com/LarsHenrikNelson/InVivoSuite.git
cd InVivoSuite
uv sync
```

`uv sync` creates `.venv` and installs the dev toolchain (pytest, ruff, ty)
from the `dev` dependency group.

## With pip

```bash
pip install -e .
```

## Optional extras

- `pip install "invivosuite[nwb]"` — NWB export via pynwb
- `pip install "invivosuite[examples]"` — fetching the example recording
  (pooch; see the worked examples)
- `pip install "invivosuite[plotting]"` — plotting helpers

## Platform notes

Converting PL2 files to HDF5 requires **Windows** (the Plexon DLL ships in
`invivosuite/acq/bin`); every other feature is platform-independent.

## Verify

```{code-cell} python
import invivosuite
from invivosuite.functions.simulation.laminar_sim import build_laminar_recording

rec = build_laminar_recording(n_chans=4, fs=10_000, duration_s=0.5, seed=0)
print("wideband:", rec["acqs"].shape, rec["acqs"].dtype)
```
