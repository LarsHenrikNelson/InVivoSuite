# `invivosuite.functions.spike_functions.spike_freq_adapt`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_freq_adapt.py)

## Functions

### `sfa_local_var`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_freq_adapt.py#L13)

```python
sfa_local_var(isi: np.ndarray) -> float
```

This function calculates the local variance in spike frequency
accomadation that was drawn from the paper:
Shinomoto, Shima and Tanji. (2003). Differences in Spiking Patterns
Among Cortical Neurons. Neural Computation, 15, 2823-2842.

**Returns:**

- `None.` — 

### `sfa_rlocal_var`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_freq_adapt.py#L37)

```python
sfa_rlocal_var(isi: np.ndarray, R: float) -> float
```

This function calculates the revised local variance in spike frequency
accomadation that was drawn from the paper:
Shinomoto, S. et al. Relating Neuronal Firing Patterns to Functional Differentiation
of Cerebral Cortex. PLoS Comput Biol 5, e1000433 (2009).

**Returns:**

- `None.` — 

### `sfa_divisor`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_freq_adapt.py#L66)

```python
sfa_divisor(isi: np.ndarray) -> float
```

The idea for the function was initially inspired by a program called
Easy Electropysiology (https://github.com/easy-electrophysiology).

### `sfa_abi`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_freq_adapt.py#L80)

```python
sfa_abi(isi: np.ndarray) -> float
```

This function calculates the spike frequency adaptation. A positive
number means that the spikes are speeding up and a negative number
means that spikes are slowing down. This function was inspired by the
Allen Brain Institutes IPFX analysis program
https://github.com/AllenInstitute/ipfx/tree/
db47e379f7f9bfac455cf2301def0319291ad361
