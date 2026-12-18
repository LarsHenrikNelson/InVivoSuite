from typing import Union, Optional

import networkx as nx
import numpy as np

Iterable = Union[np.ndarray, list]

__all__ = ["create_sttc_graph"]


def create_sttc_graph(
    cluster1_ids: np.ndarray,
    cluster2_ids: np.ndarray,
    sttc_values: np.ndarray,
    connections: Optional[np.ndarray] = None,
    edge_args: Optional[dict[np.ndarray]] = None,
    node_args: Optional[dict[np.ndarray]] = None,
):
    """Undirected unit graph weighted by pairwise STTC.

    Every unit that appears in a pair (or in ``node_args["cluster_id"]``) is
    a node, also when it has no edges. Pairs with a non-finite STTC
    (unmeasurable: an empty or saturated train) get no edge - ``nan`` is not
    a weight - even when ``connections`` selects them.

    Args:
        cluster1_ids (np.ndarray): First unit of each pair.
        cluster2_ids (np.ndarray): Second unit of each pair.
        sttc_values (np.ndarray): STTC of each pair.
        connections (np.ndarray | None, optional): Boolean mask of the pairs
            to connect. Defaults to all pairs.
        edge_args (dict[str, np.ndarray] | None, optional): Per-pair edge
            attributes. Defaults to None.
        node_args (dict[str, np.ndarray] | None, optional): Per-unit node
            attributes; must contain ``"cluster_id"``. Defaults to None.

    Returns:
        nx.Graph: The graph; ``graph.graph["n_units"]`` is the number of
        nodes.
    """
    cluster1_ids = np.asarray(cluster1_ids)
    cluster2_ids = np.asarray(cluster2_ids)
    sttc_values = np.asarray(sttc_values, dtype=np.float64)
    if not (cluster1_ids.size == cluster2_ids.size == sttc_values.size):
        raise ValueError(
            "cluster1_ids, cluster2_ids and sttc_values must have equal length."
        )
    if connections is None:
        connections = np.full(cluster1_ids.size, True)
    sttc_graph = nx.Graph()
    sttc_graph.add_nodes_from(np.union1d(cluster1_ids, cluster2_ids).tolist())
    if node_args is not None:
        sttc_graph.add_nodes_from(np.asarray(node_args["cluster_id"]).tolist())
    for i in range(cluster1_ids.size):
        if connections[i] and np.isfinite(sttc_values[i]):
            sttc_graph.add_edge(
                cluster1_ids[i],
                cluster2_ids[i],
                weight=sttc_values[i],
            )
            if edge_args is not None:
                for key in edge_args.keys():
                    sttc_graph.edges[cluster1_ids[i], cluster2_ids[i]][key] = edge_args[
                        key
                    ][i]
    if node_args is not None:
        cluster_ids = node_args["cluster_id"]
        for i in range(len(cluster_ids)):
            for key, value in node_args.items():
                sttc_graph.nodes[cluster_ids[i]][key] = value[i]
    sttc_graph.graph["n_units"] = sttc_graph.number_of_nodes()
    return sttc_graph
