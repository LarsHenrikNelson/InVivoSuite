# PL2 → HDF5 conversion (Windows)

Plexon only ships libraries for Windows, so PL2 conversion is the one
Windows-only feature. The DLL lives in `invivosuite/acq/bin` and is loaded
lazily — the package imports fine on any platform.

The conversion streams: the HDF5 file is created preallocated and filled
channel by channel (`write_channel` / `write_ai_channel`), so peak memory
is one channel regardless of recording length. `load_pl2_acqs` does all of
this in one call and returns a manager bound to the new file:

```python
from invivosuite.acq import AcqManager
from invivosuite.acq.load_ad import load_pl2_acqs

manager = load_pl2_acqs(
    "session.pl2",        # Windows + Plexon DLL required
    save_path="session.hdf5",  # default: the PL2 path with .hdf5 suffix
    start=0,              # conversion window (samples); end=None = to the end
)
if manager is None:
    raise RuntimeError("The PL2 file could not be read.")
```

Enabled `WB*` analog channels become the wideband recording; enabled
`AI*` channels (e.g. the signals driving lasers for optogenetic
stimulation) land in the file's `ai` group with their per-channel sample
rate, scaling, units, first-sample timestamp and source name.

```{note}
Check the exact `load_pl2_acqs` signature in the
[reference](../05-reference/api/invivosuite-acq-load_ad.md) — the tuple
layout above is the schema described in the module docstring. Analog-input
channels land in the `ai` group (per-channel `fs`, `coeffs`, `units`,
`timestamps`, and source `names` for files converted after that addition).
```

After conversion: set the analysis window (file attributes `start`/`end`),
build probes with `set_probe`/channel maps, and see the
[recording tour](../03-worked-examples/recording-tour.md) for the
extraction workflow. The resulting file is what everything else in the
package reads — and it is platform-independent from here on.
