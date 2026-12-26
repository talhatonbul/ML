"""Verify the persisted outputs without accessing any network resources."""

import json

import numpy as np
import pandas as pd

from fetch_data import COLUMNS, ROOT

OUT = ROOT / "results"


def main():
    frame = pd.read_csv(OUT / "pilot_per_jet.csv")
    original = pd.read_csv(OUT / "nominal_pilot.csv").set_index("jet_id").sort_index()
    holdout = pd.read_csv(OUT / "nominal_baseline.csv")
    small = pd.read_csv(OUT / "nominal_small.csv")
    smoke = pd.read_csv(OUT / "nominal_smoke.csv")
    assert not set(original.index) & set(holdout.jet_id)
    assert set(smoke.jet_id) <= set(small.jet_id) <= set(original.index)
    for df, n in ((original, 1000), (holdout, 3000), (small, 300), (smoke, 8)):
        assert len(df) == n and df.label.value_counts().to_dict() == {0: n//2, 1: n//2}
    assert holdout.jet_id.is_unique and original.index.is_unique
    raw = pd.read_parquet(ROOT / "data" / "test_pilot_raw.parquet", columns=COLUMNS + ["jet_id"])
    sample_momenta = raw[raw.jet_id.isin(set(original.index) | set(holdout.jet_id))]
    assert len(sample_momenta) == 4000 and not sample_momenta.duplicated(COLUMNS).any()
    names = ("e_QCD", "e_top", "p_QCD", "p_top", "u")
    alpha = frame[["e_QCD", "e_top"]].to_numpy() + 1
    p = frame[["p_QCD", "p_top"]].to_numpy()
    u = frame.u.to_numpy()
    strength = alpha.sum(1)
    assert np.isfinite(frame.loc[:, names]).all().all()
    assert (alpha >= 1).all() and ((u > 0) & (u <= 1)).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-7, rtol=0)
    np.testing.assert_allclose(p, alpha / strength[:, None], atol=2e-7, rtol=0)
    np.testing.assert_allclose(u, 2 / strength, atol=2e-7, rtol=0)

    groups = {name: group.set_index("jet_id").sort_index() for name, group in frame.groupby("condition")}
    assert len(groups) == 19 and len(frame) == 19000
    for group in groups.values():
        pd.testing.assert_index_equal(group.index, original.index)
        n = group.particles
        assert (group.valid_edges == n * (n - 1) // 2).all()
        pd.testing.assert_series_equal(group.label, original.label)
    n = groups["B0"].particles
    expected = {
        "B0": 0, "E1": 1, "E2": 2*n-4, "E3": 2*n-3, "P": 2*n-3, "D": 0,
        "R_E1_full": 0, "R_E3_AB": 2*n-4, "R_E3_other": 1, "R_P_AB": 2*n-4,
        "R_P_nodes": 2*n-3, "R_P_edges": 0, "R_full": 0, "padding": 0,
        "random_one": 1, "random_many": 2*n-3, "random_neighbors": 2*n-3,
        "E1_energy": 1, "E3_energy": 2*n-3,
    }
    for name, count in expected.items():
        g = groups[name]
        assert (g.disabled_valid_edges == count).all() and (g.changed_valid_vectors == count).all()
        assert (g.changed_direct_phi_nodes == (2 if name == "D" else 0)).all()
        for metric in names:
            tolerance = 1e-3 if metric.startswith("e_") else 2e-7
            np.testing.assert_allclose(g["delta_" + metric], g[metric] - original[metric], atol=tolerance, rtol=1e-6)
    pad = groups["padding"]
    assert (pad.selected_edges == (n < 60).astype(int)).all()
    for a, b in (("B0", "B0"), ("R_full", "B0"), ("R_E1_full", "B0"),
                 ("padding", "B0"), ("R_E3_AB", "E2"), ("R_E3_other", "E1"), ("R_P_AB", "P")):
        expected_values = original if a == b == "B0" else groups[b]
        np.testing.assert_array_equal(groups[a].loc[:, names], expected_values.loc[:, names])
    deltas = groups["D"]
    assert (deltas.delta_phi_i2_sum_l2 == 0).all()
    assert (groups["E1"].changed_phi_i2_nodes == 2).all()
    assert (groups["P"].delta_phi_sum_l2 == 0).all()
    with np.load(OUT / "tensor_examples.npz", allow_pickle=False) as tensors:
        assert tensors["phi_i_raw"].shape == (2, 1770, 64)
        assert tensors["pair_features"].shape == (2, 4, 1770)
        assert tensors["P.phi_i2"].shape == (2, 64, 60)
        assert not tensors["P.phi_i2"][:, :, :2].any()
        assert not tensors["E3.neighborhood"][:, :, :2].any()
        np.testing.assert_array_equal(tensors["B0.latent"], tensors["R_full.latent"])
    pilot = json.loads((OUT / "metrics_pilot.json").read_text())
    assert pilot["model"]["strict"] and pilot["model"]["keys"] == 26
    assert pilot["torch_cuda"] is None and pilot["edl_invariants_passed"]
    assert len(pilot["equivalence_max_abs"]) == 6
    assert all(p["p_max_abs"] <= 1e-5 for p in pilot["equivalence_max_abs"].values())
    source = json.loads((ROOT / "logs" / "desy_range_comparison.json").read_text())
    assert source["all_zenodo_pilot_ranges_matched"]
    provenance = json.loads((ROOT / "logs" / "provenance.json").read_text())
    assert sum("verified_git_blob" in x for x in provenance["files"]) == 9
    auc = pd.read_csv(OUT / "auc_summary.csv").set_index("stage")
    assert auc.loc["baseline", "ci95_low"] <= auc.loc["baseline", "reference"] <= auc.loc["baseline", "ci95_high"]
    result = {"status": "PASS", "pilot_rows": len(frame), "distinct_pilot_jets": len(original),
              "independent_baseline_jets": len(holdout), "conditions": list(expected),
              "distinct_raw_momentum_rows": len(sample_momenta),
              "tested_padding_jets": int(pad.selected_edges.sum()),
              "equal_desy_zenodo_bytes": source["compared_bytes"]}
    (OUT / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


