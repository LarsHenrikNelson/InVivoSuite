# `invivosuite.functions.spike_functions.word_analysis`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/word_analysis.py)

## Classes

### `WordAnalyzer`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/word_analysis.py#L5)

```python
WordAnalyzer(raster)
```

Efficient word analysis for large neural populations using byte encoding.

#### `WordAnalyzer.bytes_to_bits`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/word_analysis.py#L52)

```python
bytes_to_bits(word_bytes)
```

Convert bytes back to bit pattern.

#### `WordAnalyzer.analyze`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/word_analysis.py#L58)

```python
analyze(force=False)
```

Full analysis of word frequencies.

**Returns:**

- `dict with analysis results` — 

#### `WordAnalyzer.permutation_test`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/word_analysis.py#L114)

```python
permutation_test(n_permutations=1000, seed=None, top_n=None, z_threshold=None)
```

Faster permutation test that only tracks summary statistics,
not full null distributions.

**Parameters:**

- **n_permutations** (`int`, default: `1000`) — Number of shuffle iterations
- **seed** (`int`, default: `None`) — Random seed
- **top_n** (`int`, default: `None`) — Only test the top N most frequent observed words
- **z_threshold** (`float`, default: `None`) — Only test words with |z_score| > threshold from independence model
- **verbose** (`bool`) — Print progress

**Returns:**

- `dict with permutation test results` — 

#### `WordAnalyzer.get_significant_words`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/word_analysis.py#L237)

```python
get_significant_words(method='independence', **kwargs)
```

Get significantly over/under-represented words.

**Parameters:**

- **method** (`str`, default: `'independence'`) — 'independence' - compare to independence model (fast) 'permutation' - use permutation test (slower, more robust)
- ****kwargs** (, default: `{}`) — For 'independence': z_threshold (default 3.0) For 'permutation': n_permutations, p_threshold (default 0.05)

**Returns:**

- `dict with 'synchrony' and 'anti_synchrony' word lists` —
