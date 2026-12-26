"""Verify the new analysis, frozen pilot, and saved mechanistic interventions."""

import json

import h5py
import numpy as np
import pandas as pd
import torch

from core import load_model
from stage4_data import (JET_INFO, OUT, PLAN_SHA256, PROCESSED, RAW_FULL, RAW_MODEL, ROOT, dump,
                         prior_integrity, sha256)


def verify_sources():
    prior_integrity()
    assert sha256(OUT / "PLAN.md") == PLAN_SHA256
    supplement = json.loads((OUT / "plan_addendum_lock.json").read_text())
    assert supplement["sha256"] == sha256(OUT / "PLAN_EKI.md") and supplement["before_new_model_outputs"]
    ranges = json.loads((OUT / "data_ranges.json").read_text())
    for item in ranges["ranges"]:
        path = ROOT / item["path"]
        assert item["sha256"] == sha256(path) and path.stat().st_size == item["bytes"]
    assert sum(x["bytes"] for x in ranges["ranges"]) == ranges["http_range_bytes"]
    identity = json.loads((OUT / "data_identity.json").read_text())
    sample = json.loads((OUT / "sample_identity.json").read_text())
    for digest, path in ((identity["data_sha256"], RAW_FULL), (sample["model_file_sha256"], RAW_MODEL),
                         (sample["processed_file_sha256"], PROCESSED)):
        assert digest == sha256(path)
    return ranges["http_range_bytes"]


def verify_output():
    checks = json.loads((OUT / "analysis_checks.json").read_text())
    calibration = json.loads((OUT / "calibration.json").read_text())
    assert checks["status"] == "PASS" and checks["cuda"] is None
    plan = json.loads((OUT / "plan_lock.json").read_text())
    assert plan["before_new_model_outputs"] and plan["sha256"] == checks["plan_sha256"]
    ds = pd.read_csv(OUT / "sample_index.csv")
    old = pd.read_csv(ROOT / "results" / "sample_index.csv")
    assert ds.jet_id.is_unique and not set(ds.jet_id) & set(old.jet_id)
    ran = ds[ds.split == "analysis"]
    cal = ds[ds.split == "calibration"]
    assert len(ran) == checks["n"] and len(cal) == 4000
    assert cal.is_signal_new.value_counts().to_dict() == {0: 2000, 1: 2000}
    assert ran.is_signal_new.value_counts().to_dict() == {0: len(ran)//2, 1: len(ran)//2}
    assert not set(cal.jet_id) & set(ran.jet_id)
    assert calibration["calibration_qcd_fpr"] <= .05
    qcd = pd.read_csv(OUT / "calibration_scores.csv").query("label == 0")
    assert (qcd.nominal_p_top.to_numpy(dtype=np.float32) > np.float32(calibration["threshold"])).mean() == calibration["calibration_qcd_fpr"]
    near = pd.read_csv(OUT / "mechanism_and_matching.csv").set_index("jet_id").sort_index()
    meta = pd.read_csv(JET_INFO).query("split == 'analysis'").set_index("jet_id").sort_index()
    assert near.index.equals(meta.index)
    assert (near.match_common_support == (near.match_available & (near.match_rms <= .75))).all()
    assert (near[near.match_available][["match_A", "match_B"]] >= 2).all().all()
    values = pd.read_csv(OUT / "per_jet.csv")
    assert len(values) == checks["n"] * checks["conditions"]
    groups = {name: q.set_index("jet_id").sort_index() for name, q in values.groupby("condition")}
    n = meta.n60
    incident = 2*n - 3
    all_edges = {
        "B0": 0, "E1": 1, "E2": incident - 1, "E3": incident, "P": incident, "D": 0,
        "E1_energy": 1, "E2_energy": incident - 1, "E3_energy": incident, "P_energy": incident,
        "R_E1_full": 0, "R_E3_AB": incident - 1, "R_E3_other": 1, "R_P_AB": incident - 1,
        "R_P_nodes": incident, "R_P_edges": 0, "R_full": 0, "padding": 0,
        "random_one": (n >= 4).astype(int), "random_many": incident,
        "random_neighbors": incident.where(n >= 4, 0), "matched_one": near.match_available.astype(int),
        "matched_neighbors": incident.where(near.match_available, 0),
        "R_E2_sum": incident - 1, "R_P_sum": incident, "R_D_sum": 0,
        "R_E2_subspace": incident - 1, "R_E2_complement": incident - 1,
        **{f"R_E2_dir{i}": incident - 1 for i in range(1, 5)},
    }
    assert set(groups) == set(all_edges)
    for name, group in groups.items():
        assert group.index.equals(meta.index)
        assert np.array_equal(group.label, meta.label)
        assert (group.disabled_valid_edges == all_edges[name]).all()
        assert (group.changed_edge_vectors <= group.disabled_valid_edges).all()
        assert (group.accept == (group.p_top.to_numpy(dtype=np.float32) > np.float32(calibration["threshold"]))).all()
    assert (groups["padding"].selected_padding_edges == (n < 60)).all()
    eqnames = ("R_full", "R_E1_full", "R_E2_sum", "R_P_sum", "R_D_sum", "padding")
    for name in eqnames:
        for key in ("e_top", "e_QCD", "p_top", "p_QCD", "u"):
            np.testing.assert_array_equal(groups[name][key], groups["B0"][key])
    assert (groups["D"].phi_i2_l2 == 0).all() and (groups["P"].phi_l2 == 0).all()
    assert np.isfinite(values.select_dtypes(include="number")).all().all()
    np.testing.assert_allclose(values.S, values.alpha_QCD + values.alpha_top, atol=1e-8)
    np.testing.assert_allclose(values.p_top, values.alpha_top / values.S, atol=2e-7, rtol=0)
    np.testing.assert_allclose(values.u, 2 / values.S, atol=2e-7, rtol=0)
    np.testing.assert_allclose(values.delta_p_top,
                               values.delta_p_top_via_e_top + values.delta_p_top_via_e_QCD,
                               atol=2e-7, rtol=0)

    torch.set_num_threads(2)
    model, _ = load_model()
    with h5py.File(OUT / "representations.h5", "r") as vectors, torch.inference_mode():
        assert np.array_equal(vectors["jet_id"][:], meta.index)
        for name, group in groups.items():
            part = vectors[name]
            phi, interaction, z, logits = [part[key][:] for key in
                                           ("phi_sum", "interaction_sum", "latent", "f_logits")]
            assert z.shape == phi.shape == interaction.shape == (len(ran), 64)
            np.testing.assert_array_equal(phi + interaction, z)
            np.testing.assert_array_equal(np.maximum(logits, 0), group[["e_QCD", "e_top"]].to_numpy(dtype="float32"))
            if name in eqnames:
                np.testing.assert_array_equal(z, vectors["B0/latent"][:])
            # Verify the frozen readout on a fixed row subset in all conditions.
            selection = np.arange(0, len(ran), 79)
            expected = model.fc(torch.from_numpy(z[selection])).numpy()
            np.testing.assert_allclose(expected, group[["e_QCD", "e_top"]].to_numpy()[selection],
                                       atol=1e-4, rtol=1e-5)
        basis = np.load(OUT / "calibration_basis.npy", allow_pickle=False)
        e2_int = vectors["E2/interaction_sum"][:]
        nominal_int = vectors["B0/interaction_sum"][:]
        patch = vectors["R_E2_subspace/interaction_sum"][:] - e2_int
        complement = vectors["R_E2_complement/interaction_sum"][:] - e2_int
        np.testing.assert_allclose(patch + complement, nominal_int - e2_int, atol=2e-4, rtol=1e-5)
        target = np.linalg.norm(patch, axis=1)
        for i in range(1, 5):
            displace = vectors[f"R_E2_dir{i}/interaction_sum"][:] - e2_int
            np.testing.assert_allclose(displace @ basis, 0, atol=2e-4, rtol=0)
            np.testing.assert_allclose(np.linalg.norm(displace, axis=1), target, atol=2e-4, rtol=1e-5)

    intervals = pd.read_csv(OUT / "primary_family_top.csv")
    assert len(intervals) == 10 and intervals.n.eq(len(ran)//2).all()
    assert (intervals.simultaneous95_low <= intervals["mean"]).all()
    assert (intervals.simultaneous95_high >= intervals["mean"]).all()
    return {
        "status": "PASS", "analysis_n": len(ran), "calibration_n": len(cal),
        "unique_selected_ids": len(ran) + len(cal), "conditions": len(groups),
        "saved_intervention_rows": len(values), "tested_padding_jets": int((n < 60).sum()),
        "saved_vectors_verified": True, "frozen_readout_replay": True,
        "orthogonal_equal_norm_controls_verified": True,
        "max_probability_error_vs_two_evidence_terms": float(np.max(np.abs(
            values.delta_p_top - values.delta_p_top_via_e_top - values.delta_p_top_via_e_QCD))),
    }


def main():
    size = verify_sources()
    result = verify_output()
    result["verified_http_range_bytes"] = size
    result["pilot_unchanged"] = True
    dump("verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


