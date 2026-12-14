# `invivosuite.functions.spike_functions.spike_extraction`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py)

## Classes

### `TemplateProperties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L105)

## Functions

### `center_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L23)

```python
center_templates(templates, center=41)
```

### `rescale_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L49)

```python
rescale_templates(templates, multiplier=1000000.0)
```

### `get_template_channels`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L59)

```python
get_template_channels(templates, nchans: int, total_chans: int, center: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]
```

### `get_template_parts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L124)

```python
get_template_parts(template: np.ndarray) -> tuple[int, int, int]
```

### `polarization_slope`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L146)

```python
polarization_slope(template: np.ndarray, start: int, end: int)
```

### `simple_interpolation`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L152)

```python
simple_interpolation(template: np.ndarray, value: float, index: int)
```

### `template_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L169)

```python
template_properties(template: np.ndarray, center: int, upsample_factor: int = 2, polarization_time=20)
```

### `find_minmax_exponent_3`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L259)

```python
find_minmax_exponent_3(spike_waveforms, min_val, max_val)
```

### `duplicate_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L275)

```python
duplicate_spikes(chan, cluster_id, acq_manager)
```

### `center_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L290)

```python
center_spikes(indexes, acq, size=45)
```

### `extract_single_channel_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L309)

```python
extract_single_channel_spikes(indexes: np.ndarray, acq: np.ndarray, size: int = 45, center: bool = False)
```

### `extract_multi_channel_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_extraction.py#L328)

```python
extract_multi_channel_spikes(indexes, acqs, size=45)
```
