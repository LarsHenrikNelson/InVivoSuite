# Filter settings

Filter settings are stored per acquisition type (`"spike"`, `"lfp"`) and
read back by every extraction call, so they travel with the recording.

```python
manager.set_filter(
    "lfp",
    filter_type="butterworth_zero",  # zero-phase: see the principles chapter
    order=4,
    highpass=0.5,
    lowpass=300,
    sample_rate=1000,     # TARGET rate: wideband is downsampled to this
    notch_filter=False,
)
manager.set_filter(
    "spike",
    filter_type="butterworth_zero",
    order=4,
    highpass=300,
    sample_rate=40_000,   # equal to the wideband rate -> no downsampling
)
settings = manager.get_filter("lfp")   # plain dict
```

## Choosing `filter_type`

`invivosuite.functions.filter_functions.Filters` lists the dispatchers:

| Type | Path | Notes |
|---|---|---|
| `butterworth_zero`, `bessel_zero` | `sosfiltfilt` | Zero-phase; the default choice for offline analysis. |
| `butterworth`, `bessel` | `sosfilt` | Causal one-pass; group delay applies. |
| `fir_zero_1`, `fir_zero_2`, `remez_1`, `remez_2` | FIR | Linear-phase designs with explicit window control (`window=`, `high_width=`, `low_width=`). |
| `savgol`, `ewma`, `ewma_a`, `median` | smoothing | Non-band filters for envelope/smoothing tasks. |

## The two sample rates

`sample_rate` in `set_filter` is the **target** rate, not the source rate:
extraction filters at the wideband rate and then downsamples to
`sample_rate` (`up_sample` controls `resample_poly`'s upsampling factor).
Set it to the wideband rate for the spike band to keep 1:1 samples.

## Notch

`notch_filter=True` adds a zero-phase IIR notch (`iirnotch_zero`) applied
after the band-pass, with `notch_freq`/`notch_q` (defaults 60 Hz, Q=30).

## Round-trip guarantee

Missing values are stored as the string `"None"` in HDF5 attributes; the
sentinel encode/decode lives inside the store, so **always** go through
`set_filter`/`get_filter` — never read the raw HDF5 attrs yourself. The
YAML state backend stores `None` natively (see
[state backends](state-backends.md)).
