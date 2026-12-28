import numpy as np
import pytest

from snapcortex.network import AssociativeNetwork, NetworkConfig


def chain(n: int = 4, **config: float) -> AssociativeNetwork:
    """Orthogonal nodes experienced one after the other, plus one stranger."""
    net = AssociativeNetwork(NetworkConfig(dim=16, **config))
    for i in range(n + 1):
        net.add(np.eye(16)[i], text=str(i))
    for i in range(n - 1):
        net.link(i, i + 1, 0.8)
    return net


def test_recall_follows_links_not_only_similarity():
    net = chain()
    assert set(net.recall(np.eye(16)[0], k=2)) == {0, 1}
    linked = net.recall(np.eye(16)[0], k=3)
    assert 4 not in linked, "the unlinked node looks exactly as unlike the cue as node 2"
    assert 2 in linked


def test_without_links_only_similarity_remains():
    net = chain(alpha=0.0)
    assert net.recall(np.eye(16)[2], k=1) == [2]


def test_links_are_two_way_bounded_and_reinforced():
    net = AssociativeNetwork(NetworkConfig(dim=4))
    a, b = net.add([1, 0, 0, 0]), net.add([0, 1, 0, 0])
    for _ in range(50):
        net.link(a, b, 0.3)
    assert net.weights[a].max() == pytest.approx(1.0, abs=1e-3)
    assert net.weights[a].max() <= 1
    assert b in net.neighbours[a]
    assert a in net.neighbours[b]


def test_a_node_keeps_its_strongest_links():
    net = AssociativeNetwork(NetworkConfig(dim=8, degree=2))
    for i in range(5):
        net.add(np.eye(8)[i])
    for j, w in ((1, 0.2), (2, 0.9), (3, 0.5), (4, 0.1)):
        net.link(0, j, w)
    assert set(net.neighbours[0]) == {2, 3}


def test_experience_links_what_happened_together():
    net = AssociativeNetwork(NetworkConfig(dim=8))
    for i in range(4):
        net.add(np.eye(8)[i])
    net.experience(0)
    net.experience(1)
    net.end_session()
    net.experience(2)
    assert 1 in net.neighbours[0]
    assert not (net.neighbours[2] >= 0).any()


def test_feedback_strengthens_useful_and_weakens_useless():
    net = chain(eta=0.3, weaken=0.3)
    before = net.weights[1][net.neighbours[1] == 2].item()
    net.feedback(useful=[0, 1], recalled=[0, 1, 2])
    assert net.weights[1][net.neighbours[1] == 2].item() < before
    assert net.weights[0][net.neighbours[0] == 1].item() > 0.8


def test_forgotten_and_excluded_nodes_stay_away():
    net = chain()
    assert 1 not in net.recall(np.eye(16)[1], exclude=[1])
    net.forget(1)
    assert 1 not in net.recall(np.eye(16)[1])


def test_consolidation_merges_doubles_with_their_links():
    net = AssociativeNetwork(NetworkConfig(dim=8))
    a, b, c = net.add(np.eye(8)[0]), net.add(np.eye(8)[0] + 0.01), net.add(np.eye(8)[1])
    net.link(a, c, 0.7)
    assert net.consolidate() == 1
    assert int(net.alive[: net.n].sum()) == 2
    kept = next(i for i in (a, b) if net.alive[i])
    assert c in net.neighbours[kept]


def test_grows_and_survives_saving(tmp_path):
    rng = np.random.default_rng(0)
    net = AssociativeNetwork(NetworkConfig(dim=16))
    for i, key in enumerate(rng.normal(size=(3000, 16))):
        net.add(key, number=i)
        net.experience(i)
    cue = rng.normal(size=(2, 16))
    net.save(tmp_path)
    again = AssociativeNetwork.load(tmp_path)
    assert len(again) == len(net) == 3000
    assert np.allclose(again.keys[:3000], net.keys[:3000], atol=1e-3)  # half precision on disk
    assert again.recall(cue)[0] == net.recall(cue)[0]
    again.save(tmp_path)
    assert AssociativeNetwork.load(tmp_path).recall(cue) == again.recall(cue)
    assert again.meta[7]["number"] == 7


def test_empty_network_recalls_nothing():
    assert AssociativeNetwork(NetworkConfig(dim=4)).recall([1, 0, 0, 0]) == []
