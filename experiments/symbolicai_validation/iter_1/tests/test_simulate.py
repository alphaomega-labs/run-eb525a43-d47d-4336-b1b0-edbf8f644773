from symbolicai_validation.simulate import bridge_experiment, drift_experiment, router_experiment


def test_router_has_expected_baselines() -> None:
    router_df, frontier_df, regret_df = router_experiment([11])
    assert not router_df.empty
    assert set(["Proposed_Router", "OR_Toolformer", "SymbolicAI_fixed_route"]).issubset(set(router_df["baseline"]))
    assert not frontier_df.empty
    assert not regret_df.empty


def test_bridge_gamma_nonnegative() -> None:
    bridge_df, _ = bridge_experiment([11])
    assert (bridge_df["bridge_gain_Gamma"] >= 0).all()


def test_drift_bounds() -> None:
    drift_df = drift_experiment([11])
    assert drift_df["drift_robust_success"].between(0, 1).all()
    assert drift_df["invalid_api_call_rate"].between(0, 1).all()
