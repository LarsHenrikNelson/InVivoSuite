# API reference

The reference is **generated from the source docstrings** by
`tools/gen_reference.py` (static parsing via griffe — the package is never
imported to document it). Output is committed under [`api/`](api/index.md),
so a pull request shows exactly which API documentation a change adds or
removes, and the committed pages double as a coverage report: public
objects without docstrings are listed when the generator runs.

Regenerate after changing docstrings or the public API:

```bash
uv run python tools/gen_reference.py          # rewrite pages
uv run python tools/gen_reference.py --check  # CI guard: fail on drift
```

The two legacy modules with pre-existing syntax errors
(`asymp_pdc/pdc.py`, `functions/curve_fit.py`) cannot be parsed and are
excluded, matching the lint/type-check configuration.

## Reading the layers

- **Managers** (HDF5-bound orchestration): `invivosuite.acq.*` — start at
  [`AcqManager`](api/invivosuite-acq-acq_manager.md) and
  [`SpkLFPManager`](api/invivosuite-acq-spike_lfp_manager.md).
- **Function libraries** (plain NumPy kernels): `invivosuite.functions.*`,
  `invivosuite.csd`, `invivosuite.spectral`.
- Everything is grouped per module in the
  [module index](api/index.md).
