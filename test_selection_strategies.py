import numpy as np

from selection_strategies import SELECTION_STRATEGIES, select_user_indices


def test_all_selection_strategies_are_reproducible_and_unique():
    rng = np.random.default_rng(7)
    positions = rng.normal(size=(100, 3)).astype(np.float32)
    environment = rng.normal(size=(100, 12)).astype(np.float32)

    for strategy in SELECTION_STRATEGIES:
        kwargs = {}
        if strategy == "environmental_coverage":
            kwargs["environment_features"] = environment
        elif strategy.startswith("contextual_"):
            kwargs.update(
                contextual_features=environment,
                facility_neighbors=8,
                facility_device="cpu",
            )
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


def test_contextual_facility_location_covers_distinct_modes():
    features = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.98, -0.01],
            [-1.0, 0.0],
            [-0.99, 0.01],
            [-0.98, -0.01],
        ],
        dtype=np.float32,
    )
    positions = np.arange(len(features), dtype=np.float32)[:, None]
    selected, metadata = select_user_indices(
        "contextual_facility_location",
        positions,
        budget=2,
        seed=0,
        contextual_features=features,
        facility_neighbors=len(features),
        facility_device="cpu",
    )
    assert np.any(selected < 3)
    assert np.any(selected >= 3)
    assert metadata["facility_mean_coverage"] > 0.99


def test_d_optimal_greedy_matches_brute_force_logdet_gains():
    from selection_strategies import _d_optimal_value

    rng = np.random.default_rng(3)
    features = rng.normal(size=(40, 6))
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    positions = np.zeros((40, 3), dtype=np.float32)
    lam = 0.5
    selected, metadata = select_user_indices(
        "contextual_d_optimal", positions, budget=5, seed=0,
        contextual_features=features, facility_neighbors=8,
        facility_device="cpu", dopt_lambda=lam,
    )
    # Unit-norm rows tie at the first step, so compare gains, not indices.
    normalized = features.astype(np.float32).astype(np.float64)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    chosen = []
    for index in selected:
        base = _d_optimal_value(normalized, chosen, lam) if chosen else 0.0
        gains = [
            -np.inf if u in chosen else _d_optimal_value(normalized, chosen + [u], lam) - base
            for u in range(len(features))
        ]
        assert np.isclose(gains[index], max(gains), rtol=1e-6, atol=1e-9)
        chosen.append(int(index))
    assert np.isclose(metadata["d_optimal_final_logdet"], _d_optimal_value(normalized, chosen, lam))


def test_d_optimal_prefers_orthogonal_directions():
    features = np.asarray(
        [[1.0, 0.0, 0.0], [0.999, 0.04, 0.0], [0.998, 0.0, 0.06], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    positions = np.zeros((5, 3), dtype=np.float32)
    selected, _ = select_user_indices(
        "contextual_d_optimal", positions, budget=3, seed=0,
        contextual_features=features, facility_neighbors=5, facility_device="cpu",
        dopt_lambda=0.1,
    )
    assert {3, 4}.issubset(set(selected.tolist()))


def test_hybrid_endpoints_recover_standalone_objectives():
    rng = np.random.default_rng(5)
    features = rng.normal(size=(80, 5)).astype(np.float32)
    positions = np.zeros((80, 3), dtype=np.float32)
    common = dict(contextual_features=features, facility_neighbors=10, facility_device="cpu")
    fl, fl_meta = select_user_indices("contextual_facility_location", positions, 8, **common)
    _, hy1 = select_user_indices("contextual_hybrid", positions, 8, hybrid_alpha=1.0, **common)
    dopt, d_meta = select_user_indices("contextual_d_optimal", positions, 8, **common)
    hy0_sel, hy0 = select_user_indices("contextual_hybrid", positions, 8, hybrid_alpha=0.0, **common)
    assert np.isclose(hy1["facility_final_objective"], fl_meta["facility_final_objective"])
    assert list(hy0_sel) == list(dopt)
    assert np.isclose(hy0["d_optimal_final_logdet"], d_meta["d_optimal_final_logdet"])


if __name__ == "__main__":
    test_d_optimal_greedy_matches_brute_force_logdet_gains()
    test_d_optimal_prefers_orthogonal_directions()
    test_hybrid_endpoints_recover_standalone_objectives()
    test_all_selection_strategies_are_reproducible_and_unique()
    test_clustered_selection_is_local()
    test_coverage_follows_the_greedy_max_min_rule()
    test_contextual_facility_location_covers_distinct_modes()
    print("7 selector tests passed")
