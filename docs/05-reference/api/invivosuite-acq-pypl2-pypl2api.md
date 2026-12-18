# `invivosuite.acq.pypl2.pypl2api`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py)

## Functions

### `print_error`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py#L32)

```python
print_error(pypl2_file_reader_instance)
```

### `pl2_ad`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py#L38)

```python
pl2_ad(filename, channel)
```

Reads continuous data from specific file and channel.

Returns (named tuple fields):
    adfrequency - digitization frequency for the channel
    n - total number of data points
    timestamps - tuple of fragment timestamps (one timestamp per fragment, in seconds)
    fragmentcounts - tuple of fragment counts
    ad - tuple of raw a/d values in volts

    The returned data is in a named tuple object, so it can be accessed as a normal tuple:
        >>>res = pl2_ad('data/file.pl2', 0)
        >>>res[0]
        40000
    or as a named tuple:
        >>>res.adfrequency
        40000

    If any error is detected, an error message is printed and the function returns 0

### `pl2_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py#L164)

```python
pl2_spikes(filename, channel, unit=[])
```

Reads spike data from a specific file and channel.

Returns (named tuple fields):
    n - number of spike waveforms
    timestamps - tuple of spike waveform timestamps in seconds
    units - tuple of spike waveform unit assignments (0 = unsorted, 1 = Unit A, 2 = Unit B, etc)
    waveforms - tuple of tuples with raw waveform a/d values in volts

    The returned data is in a named tuple object, so it can be accessed as a normal tuple:
        >>>res = pl2_spikes('data/file.pl2', 0)
        >>>res[0]
        6589
    or as a named tuple:
        >>>res.n
        6589

    To access individual waveform values, address res.waveforms with the index of the waveform.
    Result shortened for example:
        >>>res.waveforms[49]
        (0.000345643, 0.000546342, ... , -0.03320040)

    If any error is detected, an error message is printed and the function returns 0

### `pl2_events`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py#L291)

```python
pl2_events(filename, channel)
```

Reads event channel data from a specific file and event channel

Args:
    filename - full path of the file
    channel - 1-based event channel index, or event channel name;

Returns (named tuple fields):
    n - number of events
    timestamps - array of timestamps (in seconds)
    values - array of event values (when event is a strobed word)

The returned data is in a named tuple object, so it can be accessed as a normal tuple:
    >>>res = pl2_events('data/file.pl2', 1)
    >>>res[0]
    784
or as a named tuple:
    >>>res.n
    784

### `pl2_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py#L380)

```python
pl2_info(filename)
```

Reads a PL2 file and returns information about the file.

Returns (named tuple fields):
    spikes - tuple the length of enabled spike channels with tuples
             consisting of the spike channel number, name, and tuple of
             unit counts. The returned named tuple fields are:
                channel - channel number
                name - channel name
                units - tuple with number of waveforms assigned to units
                        0 (unsorted) through 255
    events - tuple the length of event channels that contain data with tuples
             consisting of the event channel number, name, and number of events.
             The returned named tuple fields are:
                channel - channel number
                name - channel name
                n - number of events in the channel
    ad - tuple the length of enabled ad channels with tuples consisting of the ad
         channel number, name, and number of samples. The returned named tuple fields
         are:
            channel - channels name
            name - channel name
            n - number of samples in the channel

The returned data is in a named tuple object, and it's filled with more named tuple objects.
There are several ways to access returned data.
    >>>spikecounts, eventcounts, adcounts = pl2_info('data/file.pl2')
    >>>len(spikecounts)
    >>>4

pl2_info returns a named tuple object, but in the above example the three elements have been
unpacked already into tuples called spikecounts, eventcounts, and adcounts. The length of
these tuples indicate how many channels were enabled, or had values in them in the case of
event channels (since events are always enabled).
    >>>spikecounts[2].name
    >>>'SPK03'

Continuing the example, the third element returned in spikecounts (2 is the third element
because tuple indexing starts from 0) has a field called name, which contains the channel's
name, SPK03. Because you can treat named tuples like normal tuples, you could also get that
information by the index (because you read the documentation and know that the name field is
the second element of the tuple).
    >>>spikecounts[2][1]
    >>>'SPK03'

If you don't unpack the returned tuple, it's still easy to get the information. The unpacked
named tuple has the fields spikes, events, and ad.
    >>>res = pl2_info('data/file.pl2')
    >>>res.spikes[2].name
    >>>'SPK03'

### `pl2_comments`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/pypl2/pypl2api.py#L535)

```python
pl2_comments(filename)
```

Reads a PL2 file and returns comments made during the recording

**Returns:**

- timestamps - tuple of comment timestamps
- comments - tuple of comments
