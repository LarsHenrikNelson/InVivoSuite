"""Distance-corrected STTC outliers and the hubness graph built from them."""

import subprocess
import sys

import networkx as nx
import numpy as np
import pytest

from invivosuite.functions import spike_functions as spkf


def _band(rng, n, cloud=0.0):
    distance = rng.uniform(0, 1500, n)
    in_cloud = rng.random(n) < cloud
    values = 0.1 * np.exp(-distance / 300) + rng.normal(0, 0.006, n)
    values += in_cloud * (0.03 + rng.exponential(0.05, n))
    return distance, values, in_cloud


def _pairs(n, rng, hub_partners=0):
    """All pairs of n units; unit 0 is strongly coupled to the first partners."""
    first, second = np.triu_indices(n, 1)
    depth = rng.uniform(0, 1500, n)
    distance = np.abs(depth[first] - depth[second])
    values = 0.1 * np.exp(-distance / 300) + rng.normal(0, 0.006, first.size)
    values[(first == 0) & (second <= hub_partners)] += 0.2
    return first + 10, second + 10, distance, values


def test_few_false_flags_without_a_cloud():
    rng = np.random.default_rng(0)
    results = [spkf.surprising_sttc(*_band(rng, 100)[:2]) for _ in range(60)]
    assert np.mean([r.positive.size for r in results]) / 100 < 0.01
    assert np.mean([r.negative.size for r in results]) / 100 < 0.01


def test_width_is_the_sd_of_the_band():
    rng = np.random.default_rng(1)
    widths = [spkf.surprising_sttc(*_band(rng, 200)[:2]).width for _ in range(40)]
    assert np.mean(widths) == pytest.approx(0.006, rel=0.1)


def test_cloud_above_the_band_is_found():
    rng = np.random.default_rng(2)
    hits, false = [], []
    for _ in range(40):
        distance, values, cloud = _band(rng, 100, cloud=0.3)
        flagged = np.zeros(100, bool)
        flagged[spkf.surprising_sttc(distance, values).positive] = True
        hits.append(flagged[cloud].mean())
        false.append(flagged[~cloud].mean())
    assert np.mean(hits) > 0.9
    assert np.mean(false) < 0.015


def test_nan_is_ignored_and_keeps_alignment():
    distance, values, _ = _band(np.random.default_rng(3), 60)
    values[20] += 0.3
    clean = spkf.surprising_sttc(distance, values)
    padded = spkf.surprising_sttc(
        np.insert(distance, 5, 100.0), np.insert(values, 5, np.nan)
    )
    assert 20 in clean.positive
    assert np.isnan(padded.score[5])
    np.testing.assert_allclose(np.delete(padded.score, 5), clean.score)


def test_too_few_partners_or_no_spread_flags_nothing():
    distance, values, _ = _band(np.random.default_rng(4), 19)
    few = spkf.surprising_sttc(distance, values)
    assert few.positive.size == few.negative.size == 0
    assert np.isnan(few.score).all()
    flat = spkf.surprising_sttc(np.arange(40.0), np.full(40, 0.1))
    assert flat.positive.size == flat.negative.size == 0


@pytest.mark.parametrize("counts", [(30, 30, 30), (60, 20, 10), (85, 4, 1)])
def test_tied_distances(counts):
    """Units on the same channel share a distance."""
    rng = np.random.default_rng(5)
    distance = np.repeat([0.0, 200.0, 400.0], counts)
    values = 0.1 - distance / 5000 + rng.normal(0, 0.005, 90)
    values[40] += 0.2
    result = spkf.surprising_sttc(distance, values)
    assert np.isfinite(result.score).all()
    assert 40 in result.positive


@pytest.mark.parametrize(
    "kwargs", [{"mad_threshold": 0}, {"frac": 0}, {"frac": 1.5}]
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        spkf.surprising_sttc(np.arange(30.0), np.arange(30.0), **kwargs)


def test_scores_match_the_single_unit_analysis():
    ids1, ids2, distance, values = _pairs(30, np.random.default_rng(6))
    score_1, score_2 = spkf.score_pairs(ids1, ids2, distance, values)
    rows = (ids1 == 15) | (ids2 == 15)
    expected = spkf.surprising_sttc(distance[rows], values[rows]).score
    np.testing.assert_array_equal(
        np.where(ids1 == 15, score_1, score_2)[rows], expected
    )


def test_duplicate_or_mirrored_pairs_are_refused():
    values = np.array([0.1, 0.1])
    with pytest.raises(ValueError, match="once"):
        spkf.score_pairs(np.array([1, 2]), np.array([2, 1]), values, values)


def test_hub_has_high_in_degree():
    data = _pairs(60, np.random.default_rng(7), hub_partners=15)
    graph = spkf.create_surprise_graph(*data)
    assert graph.number_of_nodes() == 60
    assert all(graph.has_edge(i, 10) for i in range(11, 26))
    assert graph[11][10]["weight"] > 0.2
    metrics = spkf.compute_node_metrics(graph)
    assert metrics["neuron"][np.argmax(metrics["in_degree"])] == 10
    flags = spkf.flag_unusual_neurons(metrics)
    assert flags["hub"][metrics["neuron"] == 10].all()


def test_dominant_hub_loses_outgoing_edges():
    """Documented limit: no band is left when most partners are coupled."""
    data = _pairs(60, np.random.default_rng(8), hub_partners=45)
    graph = spkf.create_surprise_graph(*data)
    assert graph.in_degree(10) >= 44
    assert graph.out_degree(10) < 15


def _small_graph(weight=0.1):
    graph = nx.DiGraph()
    graph.add_nodes_from([1, 2, 3, 4])
    for u, v in ((1, 2), (2, 1), (2, 3)):
        graph.add_edge(u, v, weight=weight, score=float(u), distance=1.0)
    return graph


def test_node_and_edge_metrics():
    nodes = spkf.compute_node_metrics(_small_graph())
    np.testing.assert_array_equal(nodes["in_degree"], [1, 1, 1, 0])
    np.testing.assert_array_equal(nodes["out_degree"], [1, 2, 0, 0])
    np.testing.assert_allclose(nodes["reciprocal_frac"], [1, 0.5, 0, np.nan])
    np.testing.assert_allclose(nodes["asymmetry"], [0, -1 / 3, 1, np.nan])
    edges = spkf.compute_edge_metrics(_small_graph())
    np.testing.assert_array_equal(edges["reciprocal"], [True, True, False])
    np.testing.assert_allclose(edges["reverse_score"], [2, 1, np.nan])


def test_negative_weights():
    graph = _small_graph(-0.1)
    assert np.isfinite(spkf.compute_node_metrics(graph)["pagerank"]).all()
    assert np.isnan(spkf.compute_network_metrics(graph)["log_mean_weight"])
    with pytest.raises(ValueError, match="positive"):
        spkf.detect_communities(graph)


def test_empty_graph():
    graph = nx.DiGraph()
    assert np.isnan(spkf.compute_network_metrics(graph)["density"])
    assert spkf.compute_node_metrics(graph)["neuron"].size == 0
    assert spkf.compute_edge_metrics(graph)["source"].size == 0
    assert spkf.flag_unusual_neurons(spkf.compute_node_metrics(graph))["hub"].size == 0
    graph.add_nodes_from([1, 2])
    assert spkf.compute_network_metrics(graph)["n_edges"] == 0


@pytest.mark.parametrize("method", ["louvain", "label_prop"])
def test_communities_use_mutual_edges(method):
    labels, count = spkf.detect_communities(_small_graph(), method)
    assert labels[1] == labels[2]
    assert count == 3


def test_unknown_community_method():
    with pytest.raises(ValueError, match="method"):
        spkf.detect_communities(_small_graph(), "other")  # ty: ignore[invalid-argument-type]


def test_import_does_not_load_pandas():
    code = (
        "import sys, invivosuite.functions.spike_functions; "
        "sys.exit('pandas' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
