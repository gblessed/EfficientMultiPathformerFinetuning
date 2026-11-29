import numpy as np

from selection_strategies import SELECTION_STRATEGIES, select_user_indices


def test_all_selection_strategies_are_reproducible_and_unique():
    rng = np.random.default_rng(7)
    positions = rng.normal(size=(100, 3)).astype(np.float32)
    environment = rng.normal(size=(100, 12)).astype(np.float32)

    for strategy in SELECTION_STRATEGIES:
        kwargs = {"environment_features": environment} if strategy == "environmental_coverage" else {}
        first, _ = select_user_indices(strategy, positions, budget=10, seed=11, **kwargs)
        second, _ = select_user_indices(strategy, positions, budget=10, seed=11, **kwargs)
        assert np.array_equal(first, second)
        assert len(first) == 10
        assert len(np.unique(first)) == 10
        assert first.min() >= 0
        assert first.max() < len(positions)


def test_clustered_selection_is_local():
    positions = np.arange(20, dtype=np.float32)[:, None]
    selected, metadata = select_user_indices("clustered", positions, budget=4, seed=3)
    anchor = metadata["anchor_index"]
    selected_distances = np.abs(positions[selected, 0] - positions[anchor, 0])
    omitted = np.setdiff1d(np.arange(len(positions)), selected)
    omitted_distances = np.abs(positions[omitted, 0] - positions[anchor, 0])
    assert selected_distances.max() <= omitted_distances.min()


def test_coverage_follows_the_greedy_max_min_rule():
    positions = np.arange(101, dtype=np.float32)[:, None]
    selected, _ = select_user_indices("spatial_coverage", positions, budget=5, seed=0)
    for step in range(1, len(selected)):
        prior = selected[:step]
        distances = np.min(np.abs(positions - positions[prior].T), axis=1)
        distances[prior] = -np.inf
        assert selected[step] == int(np.argmax(distances))


if __name__ == "__main__":
    test_all_selection_strategies_are_reproducible_and_unique()
    test_clustered_selection_is_local()
    test_coverage_follows_the_greedy_max_min_rule()
    print("3 selector tests passed")
