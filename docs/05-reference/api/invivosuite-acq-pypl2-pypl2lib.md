# `invivosuite.acq.pypl2.pypl2lib`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py)

## Classes

### `tm`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L35)

### `PL2FileInfo`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L49)

### `PL2AnalogChannelInfo`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L77)

### `PL2SpikeChannelInfo`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L95)

### `PL2DigitalChannelInfo`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L121)

### `PyPL2FileReader`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L132)

```python
PyPL2FileReader(pl2_dll_path='bin')
```

PyPL2FileReader class implements functions in the C++ PL2 File Reader
API provided by Plexon, Inc.

**Returns:**

- None

#### `PyPL2FileReader.pl2_open_file`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L165)

```python
pl2_open_file(pl2_file)
```

Opens and returns a handle to a PL2 file.

**Returns:**

- file_handle > 0 if success
- file_handle = 0 if failure

#### `PyPL2FileReader.pl2_close_file`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L186)

```python
pl2_close_file(file_handle)
```

Closes handle to PL2 file.

**Returns:**

- None

#### `PyPL2FileReader.pl2_close_all_files`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L199)

```python
pl2_close_all_files()
```

Closes all files that have been opened by the .dll

**Returns:**

- None

#### `PyPL2FileReader.pl2_get_last_error`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L212)

```python
pl2_get_last_error(buffer, buffer_size)
```

Retrieve description of the last error

**Returns:**

- 1 - Success
- 0 - Failure
- buffer is filled with error message

#### `PyPL2FileReader.pl2_get_file_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L231)

```python
pl2_get_file_info(file_handle, pl2_file_info)
```

Retrieve information about pl2 file.

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2FileInfo passed to function is filled with file info

#### `PyPL2FileReader.pl2_get_analog_channel_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L252)

```python
pl2_get_analog_channel_info(file_handle, zero_based_channel_index, pl2_analog_channel_info)
```

Retrieve information about an analog channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2AnalogChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_analog_channel_info_by_name`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L276)

```python
pl2_get_analog_channel_info_by_name(file_handle, channel_name, pl2_analog_channel_info)
```

Retrieve information about an analog channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2AnalogChannelInfo is filled with channel info

#### `PyPL2FileReader.pl2_get_analog_channel_info_by_source`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L302)

```python
pl2_get_analog_channel_info_by_source(file_handle, source_id, one_based_channel_index_in_source, pl2_analog_channel_info)
```

Retrieve information about an analog channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2AnalogChannelInfo is filled with channel info

#### `PyPL2FileReader.pl2_get_analog_channel_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L334)

```python
pl2_get_analog_channel_data(file_handle, zero_based_channel_index, num_fragments_returned, num_data_points_returned, fragment_timestamps, fragment_counts, values)
```

Retrieve analog channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_analog_channel_data_subset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L375)

```python
pl2_get_analog_channel_data_subset()
```

#### `PyPL2FileReader.pl2_get_analog_channel_data_by_name`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L378)

```python
pl2_get_analog_channel_data_by_name(file_handle, channel_name, num_fragments_returned, num_data_points_returned, fragment_timestamps, fragment_counts, values)
```

Retrieve analog channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_analog_channel_data_by_source`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L419)

```python
pl2_get_analog_channel_data_by_source(file_handle, source_id, one_based_channel_index_in_source, num_fragments_returned, num_data_points_returned, fragment_timestamps, fragment_counts, values)
```

Retrieve analog channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_spike_channel_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L463)

```python
pl2_get_spike_channel_info(file_handle, zero_based_channel_index, pl2_spike_channel_info)
```

Retrieve information about a spike channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2SpikeChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_spike_channel_info_by_name`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L489)

```python
pl2_get_spike_channel_info_by_name(file_handle, channel_name, pl2_spike_channel_info)
```

Retrieve information about a spike channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2SpikeChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_spike_channel_info_by_source`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L515)

```python
pl2_get_spike_channel_info_by_source(file_handle, source_id, one_based_channel_index_in_source, pl2_spike_channel_info)
```

Retrieve information about a spike channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2SpikeChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_spike_channel_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L547)

```python
pl2_get_spike_channel_data(file_handle, zero_based_channel_index, num_spikes_returned, spike_timestamps, units, values)
```

Retrieve spike channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_spike_channel_data_by_name`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L585)

```python
pl2_get_spike_channel_data_by_name(file_handle, channel_name, num_spikes_returned, spike_timestamps, units, values)
```

Retrieve spike channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_spike_channel_data_by_source`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L623)

```python
pl2_get_spike_channel_data_by_source(file_handle, source_id, one_based_channel_index_in_source, num_spikes_returned, spike_timestamps, units, values)
```

Retrieve spike channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_digital_channel_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L664)

```python
pl2_get_digital_channel_info(file_handle, zero_based_channel_index, pl2_digital_channel_info)
```

Retrieve information about a digital event channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2DigitalChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_digital_channel_info_by_name`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L690)

```python
pl2_get_digital_channel_info_by_name(file_handle, channel_name, pl2_digital_channel_info)
```

Retrieve information about a digital event channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2DigitalChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_digital_channel_info_by_source`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L716)

```python
pl2_get_digital_channel_info_by_source(file_handle, source_id, one_based_channel_index_in_source, pl2_digital_channel_info)
```

Retrieve information about a digital event channel

**Returns:**

- 1 - Success
- 0 - Failure
- The instance of PL2DigitalChannelInfo passed to function is filled with channel info

#### `PyPL2FileReader.pl2_get_digital_channel_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L748)

```python
pl2_get_digital_channel_data(file_handle, zero_based_channel_index, num_events_returned, event_timestamps, event_values)
```

Retrieve digital even channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_digital_channel_data_by_name`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L783)

```python
pl2_get_digital_channel_data_by_name(file_handle, channel_name, num_events_returned, event_timestamps, event_values)
```

Retrieve digital even channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_digital_channel_data_by_source`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L818)

```python
pl2_get_digital_channel_data_by_source(file_handle, source_id, one_based_channel_index_in_source, num_events_returned, event_timestamps, event_values)
```

Retrieve digital even channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_start_stop_channel_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L856)

```python
pl2_get_start_stop_channel_info(file_handle, number_of_start_stop_events)
```

Retrieve information about start/stop channel

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_start_stop_channel_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L877)

```python
pl2_get_start_stop_channel_data(file_handle, num_events_returned, event_timestamps, event_values)
```

Retrieve digital channel data

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled with values

#### `PyPL2FileReader.pl2_get_comments_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L905)

```python
pl2_get_comments_info(file_handle, num_comments, total_number_of_comments_bytes)
```

Retreive recording comments information

**Returns:**

- 1 - Success
- 0 - Failure
- The class instances passed to the function are filled in with values

#### `PyPL2FileReader.pl2_get_comments`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L930)

```python
pl2_get_comments(file_handle, timestamps, comment_lengths, comments)
```

Retreive recording comments

#### `PyPL2FileReader.pl2_read_first_data_block`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L949)

```python
pl2_read_first_data_block(file_handle)
```

#### `PyPL2FileReader.pl2_read_next_data_block`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L952)

```python
pl2_read_next_data_block(file_handle)
```

#### `PyPL2FileReader.pl2_get_data_block_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L955)

```python
pl2_get_data_block_info(file_handle)
```

#### `PyPL2FileReader.pl2_get_data_block_timestamps`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L958)

```python
pl2_get_data_block_timestamps(file_handle)
```

#### `PyPL2FileReader.pl2_get_spike_data_block_units`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L961)

```python
pl2_get_spike_data_block_units(file_handle)
```

#### `PyPL2FileReader.pl2_get_spike_data_block_waveforms`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L964)

```python
pl2_get_spike_data_block_waveforms(file_handle)
```

#### `PyPL2FileReader.pl2_get_analog_data_block_timestamp`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L967)

```python
pl2_get_analog_data_block_timestamp(file_handle)
```

#### `PyPL2FileReader.pl2_get_analog_data_block_values`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L970)

```python
pl2_get_analog_data_block_values(file_handle)
```

#### `PyPL2FileReader.pl2_get_digital_data_block_timestamps`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L973)

```python
pl2_get_digital_data_block_timestamps(file_handle)
```

#### `PyPL2FileReader.pl2_get_start_stop_data_block_timestamps`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L976)

```python
pl2_get_start_stop_data_block_timestamps(file_handle)
```

#### `PyPL2FileReader.pl2_get_start_stop_data_block_values`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2lib.py#L979)

```python
pl2_get_start_stop_data_block_values(file_handle)
```
