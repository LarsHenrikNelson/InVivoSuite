# `invivosuite.functions.spike_functions.spike_metrics`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py)

## Classes

### `Presence`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L24)

## Functions

### `presence`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L31)

```python
presence(data: np.ndarray, start: int = -1, end: int = -1, tol=1e-09) -> Presence
```

Modified version of AllenInstitutes spike presence. Creates a
KDE of the spike indices then runs a regression to see if the
data is skewed and a

**Parameters:**

- **data** (`np.ndarray`) — data in samples
- **nbins** (`int`) — _description_
- **start** (`int`, default: `-1`) — _description_. Defaults to -1.
- **end** (`int`, default: `-1`) — _description_. Defaults to -1.
- **tol** (`_type_`, default: `1e-09`) — _description_. Defaults to 1e-9.

**Returns:**

- `Presence` — tuple[float, float, float, bool]: _description_

### `firing_rate`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L70)

```python
firing_rate(spike_train, min_time=None, max_time=None)
```

Calculate firing rate for a spike train.

If no temporal bounds are specified, the first and last spike time are used.

Inputs:
-------
spike_train : numpy.ndarray
    Array of spike times in seconds
min_time : float
    Time of first possible spike (optional)
max_time : float
    Time of last possible spike (optional)

Outputs:
--------
fr : float
    Firing rate in Hz

### `amplitude_cutoff`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L101)

```python
amplitude_cutoff(amplitudes: np.ndarray, num_histogram_bins: int = 500, histogram_smoothing_value: Union[float, int] = 3)
```

Calculate approximate fraction of spikes missing from a distribution of amplitudes

Assumes the amplitude histogram is symmetric (not valid in the presence of drift)

Inspired by metric described in Hill et al. (2011) J Neurosci 31: 8699-8705

Input:
------
amplitudes : numpy.ndarray
    Array of amplitudes (don't need to be in physical units)

Output:
-------
fraction_missing : float
    Fraction of missing spikes (0-0.5)
    If more than 50% of spikes are missing, an accurate estimate isn't possible

### `isi_violations`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L141)

```python
isi_violations(spike_train, min_time, max_time, isi_threshold=1.5, min_isi=0)
```

Calculate ISI violations for a spike train.

Based on metric described in Hill et al. (2011) J Neurosci 31: 8699-8705

modified by Dan Denman from cortex-lab/sortingQuality GitHub by Nick Steinmetz

Inputs:
-------
spike_train : array of spike times
min_time : minimum time for potential spikes
max_time : maximum time for potential spikes
isi_threshold : threshold for isi violation
min_isi : threshold for duplicate spikes

Outputs:
--------
fpRate : rate of contaminating spikes as a fraction of overall rate
    A perfect unit has a fpRate = 0
    A unit with some contamination has a fpRate < 0.5
    A unit with lots of contamination has a fpRate > 1.0
num_violations : total number of violations

### `rb_violations`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L180)

```python
rb_violations(spike_train, min_time, max_time, isi_threshold, min_isi)
```

### `autocorrelogram`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_metrics.py#L201)

```python
autocorrelogram(spike_times: np.ndarray, lag: float = 100.0, bin_width: float = 1)
```
