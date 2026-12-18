# `invivosuite.functions.spike_functions.network_functions`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/network_functions.py)

## Functions

### `create_sttc_graph`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/network_functions.py#L11)

```python
create_sttc_graph(cluster1_ids: np.ndarray, cluster2_ids: np.ndarray, sttc_values: np.ndarray, connections: Optional[np.ndarray] = None, edge_args: Optional[dict[np.ndarray]] = None, node_args: Optional[dict[np.ndarray]] = None)
```

Undirected unit graph weighted by pairwise STTC.

Every unit that appears in a pair (or in ``node_args["cluster_id"]``) is
a node, also when it has no edges. Pairs with a non-finite STTC
(unmeasurable: an empty or saturated train) get no edge - ``nan`` is not
a weight - even when ``connections`` selects them.

**Parameters:**

- **cluster1_ids** (`np.ndarray`) — First unit of each pair.
- **cluster2_ids** (`np.ndarray`) — Second unit of each pair.
- **sttc_values** (`np.ndarray`) — STTC of each pair.
- **connections** (`np.ndarray | None`, default: `None`) — Boolean mask of the pairs to connect. Defaults to all pairs.
- **edge_args** (`dict[str, np.ndarray] | None`, default: `None`) — Per-pair edge attributes. Defaults to None.
- **node_args** (`dict[str, np.ndarray] | None`, default: `None`) — Per-unit node attributes; must contain ``"cluster_id"``. Defaults to None.

**Returns:**

- nx.Graph: The graph; ``graph.graph["n_units"]`` is the number of
- nodes.
