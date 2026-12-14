# `invivosuite.functions.spike_functions.lziv`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/lziv.py)

## Functions

### `lziv_complexity`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/lziv.py#L58)

```python
lziv_complexity(sequence, normalize=False)
```

Lempel-Ziv (LZ) complexity of (binary) sequence.

.. versionadded:: 0.1.1

**Parameters:**

- **sequence** (`str or array`) — A sequence of character, e.g. ``'1001111011000010'``, ``[0, 1, 0, 1, 1]``, or ``'Hello World!'``.
- **normalize** (`bool`, default: `False`) — If ``True``, returns the normalized LZ (see Notes).

**Returns:**

- **lz** `int or float` — LZ complexity, which corresponds to the number of different substrings encountered as the stream is viewed from the beginning to the end. If ``normalize=False``, the output is an integer (counts), otherwise the output is a float.

**Examples:**

```python

```
```python

```
```python

```
```python

```
```python

```
```python

```
```python

```
```python

```
