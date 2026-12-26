# `invivosuite.functions.spike_functions.surprising_sttc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py)

Partners whose STTC stands out from what distance predicts.

For one unit, the STTC with most other units falls in a tight band that
changes non-linearly with distance, and some partners form a cloud above it.
``surprising_sttc`` fits the band and returns the partners outside it. Since a
unit is only compared with its own partners, its overall level of synchrony
cancels out.

Doing this for every unit (``score_pairs``, ``create_surprise_graph``) gives a
directed graph. An edge ``u -> v`` means that ``v`` stands out among the
partners of ``u``. **The direction describes hubness, not the direction of
synchrony**: the STTC is symmetric and says nothing about which unit leads
(see ``sttc_crosscorr`` for that).

- In-degree: the number of units for which this unit stands out.
- Out-degree: the number of partners that stand out for this unit.

A unit coupled to about half of its partners or more has no clear band left,
so it loses outgoing edges while keeping its incoming ones. Read a high
in-degree with a low out-degree as a possible hub.

This is a descriptive effect size, not a significance test; use
``sttc_significance`` to ask whether a pair is synchronous beyond chance. All
functions work on one recording at a time and return plain NumPy arrays; the
dictionaries of equal-length arrays can be passed to ``pandas.DataFrame``.

## Classes

### `SurprisingPartners`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L52)

```python
SurprisingPartners(positive: np.ndarray, negative: np.ndarray, score: np.ndarray, expected: np.ndarray, width: float) -> None
```

Result of ``surprising_sttc``; arrays are aligned with the input.

**Attributes:**

- **positive** (`np.ndarray`) — Indices of partners above the band.
- **negative** (`np.ndarray`) — Indices of partners below the band.
- **score** (`np.ndarray`) — Distance from the center of the band in robust standard deviations; ``nan`` where it could not be computed.
- **expected** (`np.ndarray`) — Center of the band at each partner's distance.
- **width** (`float`) — Robust standard deviation of the band.

## Functions

### `surprising_sttc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L84)

```python
surprising_sttc(distance: np.ndarray, sttc: np.ndarray, mad_threshold: float = 3.5, frac: float = 0.3, min_partners: int = 20) -> SurprisingPartners
```

Find the partners of one unit with an unusual STTC for their distance.

A robust LOWESS curve is fitted to STTC against distance. Partners above
the band are set aside and the curve and band are fitted again until the
selection is stable, so that the cloud neither lifts nor widens the band.

On simulated bands, about 3 % of ordinary partners were flagged with 20
partners, 0.7 % with 50 and 0.3 % with 100. Compare groups only at similar
numbers of units. Once about half of the partners belong to the cloud,
many of them are missed.

**Parameters:**

- **distance** (`np.ndarray`) — Distance to each partner.
- **sttc** (`np.ndarray`) — STTC with each partner. Non-finite values (unmeasurable pairs) are ignored.
- **mad_threshold** (`float`, default: `3.5`) — Robust standard deviations from the center of the band beyond which a partner is surprising. Defaults to 3.5.
- **frac** (`float`, default: `0.3`) — Fraction of partners in each local fit, raised if needed to cover 15 partners and to reach beyond partners at the same distance. Defaults to 0.3.
- **min_partners** (`int`, default: `20`) — With fewer measurable partners nothing is flagged and all scores are ``nan``. Defaults to 20.

**Returns:**

- **SurprisingPartners** `SurprisingPartners` — Flagged partners, scores and the fitted band.

**Raises:**

- `ValueError` — If the inputs differ in shape or a setting is out of range.

### `score_pairs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L198)

```python
score_pairs(cluster1_ids: np.ndarray, cluster2_ids: np.ndarray, distance: np.ndarray, sttc_values: np.ndarray, mad_threshold: float = 3.5, frac: float = 0.3, min_partners: int = 20) -> tuple[np.ndarray, np.ndarray]
```

Score every pair from the point of view of each of its two units.

Takes the pairs as returned by ``SpkManager.compute_sttc`` (each pair
once) and runs ``surprising_sttc`` on all partners of every unit.

**Parameters:**

- **cluster1_ids** (`np.ndarray`) — First unit of each pair.
- **cluster2_ids** (`np.ndarray`) — Second unit of each pair.
- **distance** (`np.ndarray`) — Distance between the units of each pair.
- **sttc_values** (`np.ndarray`) — STTC of each pair.
- **mad_threshold** (`float`, default: `3.5`) — See ``surprising_sttc``.
- **frac** (`float`, default: `0.3`) — See ``surprising_sttc``.
- **min_partners** (`int`, default: `20`) — See ``surprising_sttc``.

**Returns:**

- `np.ndarray` — tuple[np.ndarray, np.ndarray]: Per pair, the score of unit 2 among
- `np.ndarray` — the partners of unit 1, and of unit 1 among the partners of unit 2.

### `create_surprise_graph`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L242)

```python
create_surprise_graph(cluster1_ids: np.ndarray, cluster2_ids: np.ndarray, distance: np.ndarray, sttc_values: np.ndarray, mad_threshold: float = 3.5, frac: float = 0.3, min_partners: int = 20, sign: Literal['positive', 'negative'] = 'positive') -> nx.DiGraph
```

Directed graph with an edge ``u -> v`` if ``v`` stands out for ``u``.

The direction describes hubness, not which unit leads (see the module
docstring). All units are nodes, also those without edges. Edges carry
``weight`` (STTC), ``score`` and ``distance``.

**Parameters:**

- **cluster1_ids** (`np.ndarray`) — First unit of each pair.
- **cluster2_ids** (`np.ndarray`) — Second unit of each pair.
- **distance** (`np.ndarray`) — Distance between the units of each pair.
- **sttc_values** (`np.ndarray`) — STTC of each pair.
- **mad_threshold** (`float`, default: `3.5`) — See ``surprising_sttc``.
- **frac** (`float`, default: `0.3`) — See ``surprising_sttc``.
- **min_partners** (`int`, default: `20`) — See ``surprising_sttc``.
- **sign** (`str`, default: `'positive'`) — Connect partners above ("positive") or below ("negative") the band. Defaults to "positive".

**Returns:**

- `nx.DiGraph` — nx.DiGraph: The graph.

### `compute_network_metrics`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L303)

```python
compute_network_metrics(G: nx.DiGraph) -> dict[str, float]
```

Summary of one graph, for comparing recordings.

Density and degree depend on the number of units and on their firing
rates, so match or model both when comparing groups.

**Parameters:**

- **G** (`nx.DiGraph`) — Graph from ``create_surprise_graph``.

**Returns:**

- `dict[str, float]` — dict[str, float]: Metrics; ``nan`` where undefined (no nodes or no
- `dict[str, float]` — edges). ``log_mean_weight`` is the mean of the log weights and is
- `dict[str, float]` — ``nan`` if any weight is not positive.

### `compute_node_metrics`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L340)

```python
compute_node_metrics(G: nx.DiGraph) -> dict[str, np.ndarray]
```

Hubness of every unit.

**Parameters:**

- **G** (`nx.DiGraph`) — Graph from ``create_surprise_graph``.

**Returns:**

- `dict[str, np.ndarray]` — dict[str, np.ndarray]: One entry per unit in each array.
- `dict[str, np.ndarray]` — ``asymmetry`` is ``(in - out) / (in + out)``: 1 if the unit only
- `dict[str, np.ndarray]` — stands out for others, -1 if others only stand out for it.
- `dict[str, np.ndarray]` — ``reciprocal_frac`` is the fraction of the connected partners that
- `dict[str, np.ndarray]` — are connected both ways. Both are ``nan`` for units without edges.
- `dict[str, np.ndarray]` — PageRank and clustering use absolute weights.

### `compute_edge_metrics`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L383)

```python
compute_edge_metrics(G: nx.DiGraph) -> dict[str, np.ndarray]
```

Properties of every edge.

**Parameters:**

- **G** (`nx.DiGraph`) — Graph from ``create_surprise_graph``.

**Returns:**

- `dict[str, np.ndarray]` — dict[str, np.ndarray]: One entry per edge in each array.
- `dict[str, np.ndarray]` — ``reverse_score`` is the score of the opposite edge (``nan`` if there
- `dict[str, np.ndarray]` — is none); the opposite weight is always the same STTC.

### `flag_unusual_neurons`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L413)

```python
flag_unusual_neurons(node_metrics: dict[str, np.ndarray], z_thresh: float = 2.0) -> dict[str, np.ndarray]
```

Flag units with unusual hubness compared with the other units.

**Parameters:**

- **node_metrics** (`dict[str, np.ndarray]`) — From ``compute_node_metrics``.
- **z_thresh** (`float`, default: `2.0`) — Z-score beyond which a unit is flagged. Defaults to 2.0.

**Returns:**

- `dict[str, np.ndarray]` — dict[str, np.ndarray]: The input plus a ``<metric>_z`` array for five
- `dict[str, np.ndarray]` — metrics and the boolean arrays ``high_in_degree``,
- `dict[str, np.ndarray]` — ``high_out_degree``, ``hub`` (either of them) and ``asymmetric``.

### `detect_communities`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/surprising_sttc.py#L449)

```python
detect_communities(G: nx.DiGraph, method: Literal['louvain', 'label_prop'] = 'louvain', seed: int | None = 42) -> tuple[dict, int]
```

Group units that stand out for each other.

Only mutual edges are used. Units without one form their own community.

**Parameters:**

- **G** (`nx.DiGraph`) — Graph from ``create_surprise_graph``.
- **method** (`str`, default: `'louvain'`) — "louvain" (weighted by STTC) or "label_prop". Defaults to "louvain".
- **seed** (`int | None`, default: `42`) — Seed for "louvain". Defaults to 42.

**Returns:**

- `dict` — tuple[dict, int]: Community index of each unit and the number of
- `int` — communities.

**Raises:**

- `ValueError` — For an unknown method or a mutual edge whose weight is not positive.
