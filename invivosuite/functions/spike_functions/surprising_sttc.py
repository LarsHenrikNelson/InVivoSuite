"""Partners whose STTC stands out from what distance predicts.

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
"""

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np

__all__ = [
    "SurprisingPartners",
    "compute_edge_metrics",
    "compute_network_metrics",
    "compute_node_metrics",
    "create_surprise_graph",
    "detect_communities",
    "flag_unusual_neurons",
    "score_pairs",
    "surprising_sttc",
]

#: Fewest points in each local fit. With fewer, the curve follows single
#: points and the band becomes too narrow.
_MIN_NEIGHBORS = 15
_MAX_REFITS = 20


@dataclass(frozen=True)
class SurprisingPartners:
    """Result of ``surprising_sttc``; arrays are aligned with the input.

    Attributes:
        positive (np.ndarray): Indices of partners above the band.
        negative (np.ndarray): Indices of partners below the band.
        score (np.ndarray): Distance from the center of the band in robust
            standard deviations; ``nan`` where it could not be computed.
        expected (np.ndarray): Center of the band at each partner's distance.
        width (float): Robust standard deviation of the band.
    """

    positive: np.ndarray
    negative: np.ndarray
    score: np.ndarray
    expected: np.ndarray
    width: float


def _band(residuals: np.ndarray) -> tuple[float, float]:
    """Center and robust SD of the band, using only its lower half.

    The cloud lies above the band, so the upper half would inflate the SD.
    Deviations are taken from the overall median: the MAD of the lower half
    around its own median would be only 0.59 SD.
    """
    center = float(np.median(residuals))
    lower = center - residuals[residuals <= center]
    return center, 1.4826 * float(np.median(lower))


def surprising_sttc(
    distance: np.ndarray,
    sttc: np.ndarray,
    mad_threshold: float = 3.5,
    frac: float = 0.3,
    min_partners: int = 20,
) -> SurprisingPartners:
    """Find the partners of one unit with an unusual STTC for their distance.

    A robust LOWESS curve is fitted to STTC against distance. Partners above
    the band are set aside and the curve and band are fitted again until the
    selection is stable, so that the cloud neither lifts nor widens the band.

    On simulated bands, about 3 % of ordinary partners were flagged with 20
    partners, 0.7 % with 50 and 0.3 % with 100. Compare groups only at similar
    numbers of units. Once about half of the partners belong to the cloud,
    many of them are missed.

    Args:
        distance (np.ndarray): Distance to each partner.
        sttc (np.ndarray): STTC with each partner. Non-finite values
            (unmeasurable pairs) are ignored.
        mad_threshold (float, optional): Robust standard deviations from the
            center of the band beyond which a partner is surprising.
            Defaults to 3.5.
        frac (float, optional): Fraction of partners in each local fit,
            raised if needed to cover 15 partners and to reach beyond
            partners at the same distance. Defaults to 0.3.
        min_partners (int, optional): With fewer measurable partners nothing
            is flagged and all scores are ``nan``. Defaults to 20.

    Returns:
        SurprisingPartners: Flagged partners, scores and the fitted band.

    Raises:
        ValueError: If the inputs differ in shape or a setting is out of range.
    """
    # Imported here because statsmodels pulls in pandas, which the rest of
    # the package does not need.
    from statsmodels.nonparametric.smoothers_lowess import lowess

    distance = np.asarray(distance, dtype=np.float64)
    sttc = np.asarray(sttc, dtype=np.float64)
    if distance.ndim != 1 or distance.shape != sttc.shape:
        raise ValueError("distance and sttc must be 1d arrays of equal length.")
    if not mad_threshold > 0:
        raise ValueError("mad_threshold must be positive.")
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1].")

    score = np.full(sttc.size, np.nan)
    expected = np.full(sttc.size, np.nan)
    none = np.array([], dtype=np.intp)
    valid = np.flatnonzero(np.isfinite(distance) & np.isfinite(sttc))
    if valid.size < max(min_partners, 3):
        return SurprisingPartners(none, none, score, expected, np.nan)

    x, y = distance[valid], sttc[valid]
    keep = np.full(x.size, True)
    curve, center, width = y, 0.0, 0.0
    for _ in range(_MAX_REFITS):
        n_keep = int(keep.sum())
        # Units on one channel share a distance; a neighborhood of only such
        # ties has no extent and its fit is undefined.
        ties = int(np.unique(x[keep], return_counts=True)[1].max())
        neighbors = max(_MIN_NEIGHBORS, ties + 1)
        curve = np.asarray(
            lowess(
                y[keep],
                x[keep],
                frac=min(1.0, max(frac, neighbors / n_keep)),
                it=3,
                xvals=x,
            )
        )
        residuals = y - curve
        center, width = _band(residuals[keep])
        inside = residuals <= center + mad_threshold * width
        if np.array_equal(inside, keep) or inside.sum() < _MIN_NEIGHBORS:
            break
        keep = inside

    expected[valid] = curve + center
    # Identical STTC values leave rounding error as the only spread.
    if not width > 1e-12 * max(1.0, float(np.abs(y).max())):
        return SurprisingPartners(none, none, score, expected, 0.0)
    score[valid] = (y - expected[valid]) / width
    return SurprisingPartners(
        positive=np.flatnonzero(score > mad_threshold),
        negative=np.flatnonzero(score < -mad_threshold),
        score=score,
        expected=expected,
        width=width,
    )


def _check_pairs(cluster1_ids, cluster2_ids, *values):
    """Convert to arrays and require each unordered pair at most once."""
    ids1, ids2 = np.asarray(cluster1_ids), np.asarray(cluster2_ids)
    arrays = [np.asarray(v, dtype=np.float64) for v in values]
    if any(a.shape != ids1.shape for a in (ids2, *arrays)) or ids1.ndim != 1:
        raise ValueError("All pair arrays must be 1d and of equal length.")
    if np.any(ids1 == ids2):
        raise ValueError("A unit cannot be paired with itself.")
    if ids1.size:
        pairs = np.sort(np.column_stack((ids1, ids2)), axis=1)
        if np.unique(pairs, axis=0).shape[0] != ids1.size:
            raise ValueError(
                "Every pair must occur once: pass one recording at a time, "
                "without mirrored pairs."
            )
    return ids1, ids2, arrays


def score_pairs(
    cluster1_ids: np.ndarray,
    cluster2_ids: np.ndarray,
    distance: np.ndarray,
    sttc_values: np.ndarray,
    mad_threshold: float = 3.5,
    frac: float = 0.3,
    min_partners: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every pair from the point of view of each of its two units.

    Takes the pairs as returned by ``SpkManager.compute_sttc`` (each pair
    once) and runs ``surprising_sttc`` on all partners of every unit.

    Args:
        cluster1_ids (np.ndarray): First unit of each pair.
        cluster2_ids (np.ndarray): Second unit of each pair.
        distance (np.ndarray): Distance between the units of each pair.
        sttc_values (np.ndarray): STTC of each pair.
        mad_threshold (float, optional): See ``surprising_sttc``.
        frac (float, optional): See ``surprising_sttc``.
        min_partners (int, optional): See ``surprising_sttc``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Per pair, the score of unit 2 among
        the partners of unit 1, and of unit 1 among the partners of unit 2.
    """
    ids1, ids2, (dist, values) = _check_pairs(
        cluster1_ids, cluster2_ids, distance, sttc_values
    )
    score_1 = np.full(ids1.size, np.nan)
    score_2 = np.full(ids1.size, np.nan)
    for unit in np.union1d(ids1, ids2):
        first = ids1 == unit
        rows = np.flatnonzero(first | (ids2 == unit))
        score = surprising_sttc(
            dist[rows], values[rows], mad_threshold, frac, min_partners
        ).score
        is_first = first[rows]
        score_1[rows[is_first]] = score[is_first]
        score_2[rows[~is_first]] = score[~is_first]
    return score_1, score_2


def create_surprise_graph(
    cluster1_ids: np.ndarray,
    cluster2_ids: np.ndarray,
    distance: np.ndarray,
    sttc_values: np.ndarray,
    mad_threshold: float = 3.5,
    frac: float = 0.3,
    min_partners: int = 20,
    sign: Literal["positive", "negative"] = "positive",
) -> nx.DiGraph:
    """Directed graph with an edge ``u -> v`` if ``v`` stands out for ``u``.

    The direction describes hubness, not which unit leads (see the module
    docstring). All units are nodes, also those without edges. Edges carry
    ``weight`` (STTC), ``score`` and ``distance``.

    Args:
        cluster1_ids (np.ndarray): First unit of each pair.
        cluster2_ids (np.ndarray): Second unit of each pair.
        distance (np.ndarray): Distance between the units of each pair.
        sttc_values (np.ndarray): STTC of each pair.
        mad_threshold (float, optional): See ``surprising_sttc``.
        frac (float, optional): See ``surprising_sttc``.
        min_partners (int, optional): See ``surprising_sttc``.
        sign (str, optional): Connect partners above ("positive") or below
            ("negative") the band. Defaults to "positive".

    Returns:
        nx.DiGraph: The graph.
    """
    if sign not in ("positive", "negative"):
        raise ValueError("sign must be 'positive' or 'negative'.")
    ids1, ids2, (dist, values) = _check_pairs(
        cluster1_ids, cluster2_ids, distance, sttc_values
    )
    score_1, score_2 = score_pairs(
        ids1, ids2, dist, values, mad_threshold, frac, min_partners
    )
    direction = 1.0 if sign == "positive" else -1.0
    graph = nx.DiGraph()
    graph.add_nodes_from(np.union1d(ids1, ids2).tolist())
    for source, target, score in ((ids1, ids2, score_1), (ids2, ids1, score_2)):
        for i in np.flatnonzero(direction * score > mad_threshold):
            graph.add_edge(
                source[i].item(),
                target[i].item(),
                weight=float(values[i]),
                score=float(score[i]),
                distance=float(dist[i]),
            )
    return graph


def _with_abs_weights(G: nx.DiGraph) -> nx.DiGraph:
    """Copy with absolute weights; PageRank and clustering need them."""
    out = nx.DiGraph()
    out.add_nodes_from(G)
    out.add_weighted_edges_from((u, v, abs(w)) for u, v, w in G.edges(data="weight"))
    return out


def compute_network_metrics(G: nx.DiGraph) -> dict[str, float]:
    """Summary of one graph, for comparing recordings.

    Density and degree depend on the number of units and on their firing
    rates, so match or model both when comparing groups.

    Args:
        G (nx.DiGraph): Graph from ``create_surprise_graph``.

    Returns:
        dict[str, float]: Metrics; ``nan`` where undefined (no nodes or no
        edges). ``log_mean_weight`` is the mean of the log weights and is
        ``nan`` if any weight is not positive.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    weights = np.array([w for _, _, w in G.edges(data="weight")], dtype=np.float64)
    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": nx.density(G) if n_nodes > 1 else np.nan,
        "reciprocity": nx.reciprocity(G) if n_edges else np.nan,
        "reciprocal_pairs": sum(G.has_edge(v, u) for u, v in G.edges()) // 2,
        "avg_clustering": nx.average_clustering(G) if n_nodes else np.nan,
        "n_strongly_connected_components": nx.number_strongly_connected_components(G),
        "n_weakly_connected_components": nx.number_weakly_connected_components(G),
        "avg_in_degree": n_edges / n_nodes if n_nodes else np.nan,
        "mean_weight": float(weights.mean()) if n_edges else np.nan,
        "log_mean_weight": (
            float(np.log(weights).mean())
            if n_edges and np.all(weights > 0)
            else np.nan
        ),
        "std_weight": float(weights.std()) if n_edges else np.nan,
    }


def compute_node_metrics(G: nx.DiGraph) -> dict[str, np.ndarray]:
    """Hubness of every unit.

    Args:
        G (nx.DiGraph): Graph from ``create_surprise_graph``.

    Returns:
        dict[str, np.ndarray]: One entry per unit in each array.
        ``asymmetry`` is ``(in - out) / (in + out)``: 1 if the unit only
        stands out for others, -1 if others only stand out for it.
        ``reciprocal_frac`` is the fraction of the connected partners that
        are connected both ways. Both are ``nan`` for units without edges.
        PageRank and clustering use absolute weights.
    """
    nodes = list(G)
    in_deg = np.array([G.in_degree(n) for n in nodes], dtype=int)
    out_deg = np.array([G.out_degree(n) for n in nodes], dtype=int)
    in_str = np.array([G.in_degree(n, weight="weight") for n in nodes], dtype=float)
    out_str = np.array([G.out_degree(n, weight="weight") for n in nodes], dtype=float)
    recip = np.array(
        [sum(G.has_edge(v, n) for v in G.successors(n)) for n in nodes], dtype=int
    )
    magnitude = _with_abs_weights(G)
    pagerank = nx.pagerank(magnitude, weight="weight")
    clustering = {n: nx.clustering(magnitude, n, weight="weight") for n in nodes}
    total = in_deg + out_deg
    connected = np.where(total > 0, total, np.nan)
    return {
        "neuron": np.array(nodes),
        "in_degree": in_deg,
        "out_degree": out_deg,
        "in_strength": in_str,
        "out_strength": out_str,
        "reciprocal_degree": recip,
        "pagerank": np.array([pagerank[n] for n in nodes], dtype=float),
        "clustering": np.array([clustering[n] for n in nodes], dtype=float),
        "total_degree": total,
        "total_strength": in_str + out_str,
        "asymmetry": (in_deg - out_deg) / connected,
        "reciprocal_frac": recip / (connected - recip),
    }


def compute_edge_metrics(G: nx.DiGraph) -> dict[str, np.ndarray]:
    """Properties of every edge.

    Args:
        G (nx.DiGraph): Graph from ``create_surprise_graph``.

    Returns:
        dict[str, np.ndarray]: One entry per edge in each array.
        ``reverse_score`` is the score of the opposite edge (``nan`` if there
        is none); the opposite weight is always the same STTC.
    """
    edges = list(G.edges(data=True))
    reciprocal = [G.has_edge(v, u) for u, v, _ in edges]
    return {
        "source": np.array([u for u, _, _ in edges]),
        "target": np.array([v for _, v, _ in edges]),
        "weight": np.array([d["weight"] for _, _, d in edges], dtype=float),
        "distance": np.array([d["distance"] for _, _, d in edges], dtype=float),
        "score": np.array([d["score"] for _, _, d in edges], dtype=float),
        "reciprocal": np.array(reciprocal, dtype=bool),
        "reverse_score": np.array(
            [
                G[v][u]["score"] if both else np.nan
                for (u, v, _), both in zip(edges, reciprocal)
            ],
            dtype=float,
        ),
    }


def flag_unusual_neurons(
    node_metrics: dict[str, np.ndarray], z_thresh: float = 2.0
) -> dict[str, np.ndarray]:
    """Flag units with unusual hubness compared with the other units.

    Args:
        node_metrics (dict[str, np.ndarray]): From ``compute_node_metrics``.
        z_thresh (float, optional): Z-score beyond which a unit is flagged.
            Defaults to 2.0.

    Returns:
        dict[str, np.ndarray]: The input plus a ``<metric>_z`` array for five
        metrics and the boolean arrays ``high_in_degree``,
        ``high_out_degree``, ``hub`` (either of them) and ``asymmetric``.
    """
    out = dict(node_metrics)
    for key in (
        "in_degree",
        "out_degree",
        "asymmetry",
        "reciprocal_frac",
        "total_strength",
    ):
        values = np.asarray(node_metrics[key], dtype=np.float64)
        finite = values[np.isfinite(values)]
        std = finite.std(ddof=1) if finite.size > 1 else 0.0
        out[f"{key}_z"] = (
            (values - finite.mean()) / std if std > 0 else np.zeros(values.size)
        )
    out["high_in_degree"] = out["in_degree_z"] > z_thresh
    out["high_out_degree"] = out["out_degree_z"] > z_thresh
    out["hub"] = out["high_in_degree"] | out["high_out_degree"]
    out["asymmetric"] = np.abs(out["asymmetry_z"]) > z_thresh
    return out


def detect_communities(
    G: nx.DiGraph,
    method: Literal["louvain", "label_prop"] = "louvain",
    seed: int | None = 42,
) -> tuple[dict, int]:
    """Group units that stand out for each other.

    Only mutual edges are used. Units without one form their own community.

    Args:
        G (nx.DiGraph): Graph from ``create_surprise_graph``.
        method (str, optional): "louvain" (weighted by STTC) or "label_prop".
            Defaults to "louvain".
        seed (int | None, optional): Seed for "louvain". Defaults to 42.

    Returns:
        tuple[dict, int]: Community index of each unit and the number of
        communities.

    Raises:
        ValueError: For an unknown method or a mutual edge whose weight is
            not positive.
    """
    if method not in ("louvain", "label_prop"):
        raise ValueError("method must be 'louvain' or 'label_prop'.")
    mutual = nx.Graph()
    mutual.add_nodes_from(G)
    for u, v, weight in G.edges(data="weight"):
        if G.has_edge(v, u):
            if not weight > 0:
                raise ValueError("Communities need positive edge weights.")
            mutual.add_edge(u, v, weight=weight)
    if method == "louvain":
        communities = nx.community.louvain_communities(
            mutual, weight="weight", seed=seed
        )
    else:
        communities = nx.community.label_propagation_communities(mutual)
    labels = {node: i for i, group in enumerate(communities) for node in group}
    return labels, len(communities)
