"""Audit persisted Stage 7 records and summarize paired robustness."""

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ileri_data import A6, A7, OLD, PLAN, check_plan, get, put, sha256, stamp
from ileri_run import DIRECTION_SEEDS, EDGE_EXTRA_SEEDS, SUBSPACE_SEEDS
from stage4_stats import boot_weights

CLASSES = {0: "QCD", 1: "Top"}
PRIMARY = [
    ("E1", "B0"), ("E2", "E1"), ("E3", "mean_random_many"), ("E3", "mean_random_neighbors"),
    ("P", "E3"), ("D", "B0"), ("R_E2_subspace", "E2"),
    ("R_E2_subspace", "mean_plane_norm"), ("R_E2_subspace", "mean_direction_norm"),
]
METRICS = ["p_top", "e_top", "e_QCD", "u", "latent_delta_l2", "phi_delta_l2", "interaction_delta_l2",
           "delta_p_top_via_e_top", "delta_p_top_via_e_QCD"]


def paired(values, weights):
    x = np.asarray(values)
    if x.ndim == 1:
        x = x[:, None]
    output = weights @ x.astype("float32")
    lo, hi = np.quantile(output, [.025, .975], axis=0)
    return [{"n": len(col), "mean": float(col.mean()), "median": float(np.median(col)),
             "ci95_low": float(a), "ci95_high": float(b)}
            for col, a, b in zip(x.T, lo, hi)], output


def verify_and_load():
    check_plan()
    run = get(A7 / "run.json")
    sample = get(A7 / "sample_identity.json")
    assert run["status"] == "PASS" and run["plan_sha256"] == PLAN
    assert run["fixed_basis_sha256"] == sha256(OLD / "calibration_basis.npy")
    assert run["threshold"] == get(OLD / "calibration.json")["threshold"]
    assert sample["model_inputs_sha256"] == sha256(A7 / "model_inputs.parquet")
    assert sample["processed_inputs_sha256"] == sha256(A7 / "processed_inputs.h5")
    assert sample["overlap_prior_ID"] == sample["overlap_prior_60_sha256"] == 0
    meta = pd.read_csv(A7 / "jets.csv").set_index("jet_id")
    frame = pd.read_csv(A7 / "per_jet.csv")
    assert len(frame) == run["n"] * run["n_conditions"]
    groups = {name: group.set_index("jet_id") for name, group in frame.groupby("condition", sort=False)}
    inc = 2 * meta.n60 - 3
    for name, replace in (("E1", 1), ("E2", inc-1), ("E3", inc), ("P", inc), ("D", 0),
                          ("random_many", inc), ("random_neighbors", inc),
                          *((f"random_many_{i}", inc) for i in EDGE_EXTRA_SEEDS),
                          *((f"random_neighbors_{i}", inc) for i in EDGE_EXTRA_SEEDS)):
        assert (groups[name].disabled_valid_edges == replace).all()
    for name, f in groups.items():
        assert f.index.equals(meta.index) and np.array_equal(f.label, meta.label)
        assert (f.accept == (f.p_top.to_numpy("float32") > np.float32(run["threshold"]))).all()
        assert np.isfinite(f.select_dtypes("number")).all().all()
    for name in ("R_E2_sum", "R_P_sum", "R_D_sum", "R_full", "R_E1_full", "padding"):
        np.testing.assert_array_equal(groups[name][["p_top", "u", "e_top", "e_QCD"]],
                                      groups["B0"][["p_top", "u", "e_top", "e_QCD"]])
    r = frame[["p_top", "u"]].to_numpy()
    alpha = frame[["e_QCD", "e_top"]].to_numpy() + 1
    np.testing.assert_allclose(r, np.c_[alpha[:, 1], np.full(len(alpha), 2)] / alpha.sum(1)[:, None],
                               atol=2e-7, rtol=0)
    with h5py.File(A7 / "latent.h5", "r") as latent:
        assert np.array_equal(meta.index, latent["jet_id"][:])
        for name in ("B0", "E2", "D", "P", "R_E2_subspace", "R_full"):
            phi, interaction, z = (latent[f"{name}/{key}"][:] for key in ("phi_sum", "interaction_sum", "z"))
            np.testing.assert_array_equal(phi + interaction, z)
    for record in get(A7 / "ranges.json")["ranges"]:
        from ileri_data import ROOT
        assert sha256(ROOT / record["path"]) == record["sha256"]
    return run, meta, groups


def add_means(groups):
    seed_names = {
        "mean_random_many": ["random_many"] + [f"random_many_{s}" for s in EDGE_EXTRA_SEEDS],
        "mean_random_neighbors": ["random_neighbors"] + [f"random_neighbors_{s}" for s in EDGE_EXTRA_SEEDS],
        "mean_plane_raw": [f"plane_raw_{s}" for s in SUBSPACE_SEEDS],
        "mean_plane_norm": [f"plane_norm_{s}" for s in SUBSPACE_SEEDS],
        "mean_direction_norm": [f"direction_norm_{s}" for s in DIRECTION_SEEDS],
    }
    for label, names in seed_names.items():
        total = groups[names[0]][METRICS].copy()
        for other in names[1:]:
            total += groups[other][METRICS]
        groups[label] = total / len(names)
    return seed_names


def main():
    run, meta, groups = verify_and_load()
    auc = [{"condition": name, "auc": roc_auc_score(f.label, f.p_top)}
           for name, f in groups.items()]
    auc0 = next(x["auc"] for x in auc if x["condition"] == "B0")
    for item in auc:
        item["delta_auc"] = item["auc"] - auc0
    pd.DataFrame(auc).to_csv(A7 / "auc.csv", index=False)
    seed_names = add_means(groups)
    put(A7 / "random_seed_groups.json", seed_names)
    class_rows, comparisons, decision, world = [], [], [], []
    for cls, label in CLASSES.items():
        ids = meta.index[meta.label == cls]
        w = boot_weights(len(ids), 117+cls)
        nominal = groups["B0"].loc[ids]
        for name, tbl in groups.items():
            actual = tbl.loc[ids, METRICS]
            delta = actual.copy()
            delta[["p_top", "e_top", "e_QCD", "u"]] -= nominal[["p_top", "e_top", "e_QCD", "u"]]
            summary, _ = paired(delta, w)
            class_rows.extend({"class": label, "condition": name, "metric": m, **s}
                              for m, s in zip(METRICS, summary))
        additional = [
            ("R_E2_subspace", "B0"), ("R_E2_sum", "E2"), ("R_E2_complement", "E2"), ("mean_plane_raw", "E2"),
            ("mean_plane_norm", "E2"), ("mean_direction_norm", "E2"),
            ("R_E3_AB", "E3"), ("R_E3_other", "E3"), ("R_P_nodes", "P"), ("R_P_edges", "P"),
            ("R_P_AB", "P"), *((f"{n}_energy", n) for n in ("E1", "E2", "E3", "P")),
        ]
        all_con = PRIMARY + additional
        matrix = [(groups[a].loc[ids, "p_top"]-groups[b].loc[ids, "p_top"]).to_numpy() for a, b in all_con]
        summaries, boots = paired(np.column_stack(matrix), w)
        stab = np.array([z["mean"] for z in summaries[:len(PRIMARY)]])
        std = boots[:, :len(PRIMARY)].std(axis=0, ddof=1)
        scores = np.divide(np.abs(boots[:, :len(PRIMARY)]-stab), std,
                           out=np.zeros_like(boots[:, :len(PRIMARY)]), where=std > 0)
        crit = np.quantile(scores.max(axis=1), .95)
        for j, ((a, b), z) in enumerate(zip(all_con, summaries)):
            comparisons.append({"class": label, "condition": a, "reference": b, "subset": "all",
                                **z, "simultaneous95_low": float(stab[j]-crit*std[j]) if j < len(PRIMARY) else None,
                                "simultaneous95_high": float(stab[j]+crit*std[j]) if j < len(PRIMARY) else None})
        eid = meta.loc[ids].query("energy_pair_differs").index
        energy = [(groups[f"{name}_energy"].loc[eid,"p_top"]-groups[name].loc[eid,"p_top"]).to_numpy()
                  for name in ("E1", "E2", "E3", "P")]
        bands, _ = paired(np.column_stack(energy), boot_weights(len(eid), 125+cls))
        comparisons.extend({"class": label, "condition": f"{name}_energy", "reference": name,
                            "subset": "energy_pair_differs", **z}
                           for name, z in zip(("E1", "E2", "E3", "P"), bands))
        base = nominal.accept.to_numpy(bool)
        parent = groups["E2"].loc[ids, "accept"].to_numpy(bool)
        affected = base & ~parent
        for name, tbl in groups.items():
            if "accept" not in tbl:
                continue
            selected = tbl.loc[ids].accept.to_numpy(bool)
            changes = selected.astype("float32") - base
            summary, _ = paired(changes, w)
            decision.append({"class": label, "condition": name, "n": len(ids), "accepted": int(selected.sum()),
                             "accept_rate": float(selected.mean()), "nominal_accept_to_reject": int((base & ~selected).sum()),
                             "nominal_reject_to_accept": int((~base & selected).sum()), "B0_lost_by_E2": int(affected.sum()),
                             "E2_lost_restored": int((affected & selected).sum()), "paired_rate_change": summary[0]["mean"],
                             "ci95_low": summary[0]["ci95_low"], "ci95_high": summary[0]["ci95_high"]})
        co = pd.read_csv(A7 / "coordinates.csv").set_index("jet_id").loc[ids]
        world.append({"class": label, "n": len(ids), "explained_squared_norm": float(
            np.sum(co.projected_L2**2) / np.sum(co.lost_L2**2)),
                      "axis1_squared_norm_fraction": float(np.sum(co.axis1**2) / np.sum(co.lost_L2**2))})
    for name, rows in (("class_effects", class_rows), ("paired_contrasts", comparisons),
                       ("threshold", decision), ("direction_capture", world)):
        pd.DataFrame(rows).to_csv(A7 / f"{name}.csv", index=False)
    top = {(v["condition"], v["reference"]): v for v in comparisons if v["class"] == "Top" and v["subset"] == "all"}
    rec = next(x for x in decision if x["class"] == "Top" and x["condition"] == "R_E2_subspace")
    fraction = rec["E2_lost_restored"] / rec["B0_lost_by_E2"]
    put(A7 / "verification.json", {
        "status": "PASS", "utc": stamp(), "n": run["n"], "conditions": run["n_conditions"],
        "raw_rows_validated": run["n"]*run["n_conditions"], "nominal_auc": auc0,
        "E2_recovery_fraction": fraction, "E2_decision_diagnostic_passed": fraction >= .8,
        "H1_supported": top["E1","B0"]["simultaneous95_high"] < 0 and
                        top["E2","E1"]["simultaneous95_low"] > 0,
        "H2_supported": all(top[k]["simultaneous95_high"] < 0 for k in PRIMARY[1:4]),
        "H3_endpoints_supported": top["P","E3"]["simultaneous95_high"] < 0,
        "H3_direct_supported": top["D","B0"]["simultaneous95_high"] < 0,
        "fixed_subspace_supported": all(top[k]["simultaneous95_low"] > 0 for k in PRIMARY[6:]),
        "audit_status": get(A6 / "audit.json")["status"], "plan_sha256": PLAN,
    })
    print("Stage 7 results verified.", flush=True)


if __name__ == "__main__":
    main()



