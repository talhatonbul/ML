"""Paired inference, fixed-threshold performance, and mechanistic summaries."""

import json

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from stage4_data import FEATURES, JET_INFO, OUT, SEED, dump, sha256

BOOTSTRAP = 2000
CLASS_NAME = {0: "QCD", 1: "Top"}
MAIN = ("B0", "E1", "E2", "E3", "P", "D")
LESIONS = ("E1", "E2", "E3", "P")
PRIMARY = [
    ("E1", "B0"), ("E2", "B0"), ("E2", "E1"), ("P", "E3"), ("D", "B0"),
    ("E3", "random_neighbors"), ("R_E3_AB", "E3"), ("R_E3_other", "E3"),
    ("R_P_nodes", "P"), ("R_P_edges", "P"),
]
RECOVERY_PARENTS = {
    "R_E1_full": "E1", "R_E3_AB": "E3", "R_E3_other": "E3",
    "R_P_AB": "P", "R_P_nodes": "P", "R_P_edges": "P", "R_full": "P",
    "R_E2_sum": "E2", "R_P_sum": "P", "R_D_sum": "D",
    "R_E2_subspace": "E2", "R_E2_complement": "E2",
    **{f"R_E2_dir{i}": "E2" for i in range(1, 5)},
}
EFFECT_METRICS = [
    "delta_p_top", "delta_e_top", "delta_e_QCD", "delta_u", "delta_S",
    "latent_l2", "phi_l2", "phi_i2_l2", "F_gate1_changes", "F_gate2_changes",
    "F_gate3_changes", "F_gate4_changes", "delta_p_top_via_e_top", "delta_p_top_via_e_QCD",
]


def boot_weights(n, tag, count=BOOTSTRAP):
    rng = np.random.default_rng([SEED, tag])
    weights = np.empty((count, n), dtype="float32")
    for i in range(count):
        weights[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    weights /= n
    return weights


def paired_rows(items, weights):
    matrix = np.column_stack([v for _, v in items])
    bootstrap = weights @ matrix
    lo, hi = np.quantile(bootstrap, (.025, .975), axis=0)
    return [
        {**keys, "n": matrix.shape[0], "mean": float(matrix[:, j].mean()),
         "median": float(np.median(matrix[:, j])), "ci95_low": float(lo[j]), "ci95_high": float(hi[j])}
        for j, (keys, _) in enumerate(items)
    ], bootstrap


def class_effects(tables, class_meta, cls, weights):
    records = []
    tag = CLASS_NAME[cls]
    for condition, values in tables.items():
        subset = values.loc[class_meta.index]
        records.extend(paired_rows([
            ({"class": tag, "condition": condition, "metric": metric}, subset[metric].to_numpy(dtype="float32"))
            for metric in EFFECT_METRICS
        ], weights)[0])
    return records


def absolute(tables, all_meta):
    records = []
    for cls, label in CLASS_NAME.items():
        subset = all_meta[all_meta.label == cls].index
        for condition in ("B0", "E1", "E2", "E3", "P", "D", "R_E2_subspace", "R_E2_complement"):
            data = tables[condition].loc[subset]
            for metric in ("e_top", "e_QCD", "p_top", "u", "S"):
                x = data[metric]
                records.append({"class": label, "condition": condition, "metric": metric,
                                "n": len(x), "mean": x.mean(), "median": x.median()})
    return records


def all_contrasts(tables, subset, cls, weights):
    comparisons = list(dict.fromkeys([
        *PRIMARY,
        ("E3", "B0"), ("P", "B0"), ("E3", "E2"), ("E3", "E1"), ("E1", "random_one"),
        ("E3", "random_many"), ("E3", "matched_neighbors"), ("E1", "matched_one"),
        ("R_E1_full", "E1"), ("R_P_AB", "P"), ("R_full", "P"),
        ("R_E2_sum", "E2"), ("R_P_sum", "P"), ("R_D_sum", "D"),
        ("R_E2_subspace", "E2"), ("R_E2_complement", "E2"),
        ("R_E2_random_mean", "E2"), ("R_E2_subspace", "R_E2_random_mean"),
        *((f"{name}_energy", name) for name in LESIONS),
    ]))
    metrics = ("p_top", "e_top", "e_QCD", "u")
    tag = CLASS_NAME[cls]
    items = contrast_inputs(tables, subset, comparisons, metrics, tag, "all")
    found, _ = paired_rows(items, weights)

    # Simultaneous centered bootstrap max statistic for the prespecified family.
    if cls == 1:
        fi = contrast_inputs(tables, subset, PRIMARY, ("p_top",), tag, "all")
        family, boots = paired_rows(fi, weights)
        point = np.array([x["mean"] for x in family])
        scale = boots.std(axis=0, ddof=1)
        standard = np.divide(np.abs(boots - point), scale, out=np.zeros_like(boots), where=scale > 0)
        crit = np.quantile(standard.max(axis=1), .95)
        for i, row in enumerate(family):
            row.update({"simultaneous95_low": point[i] - crit * scale[i],
                        "simultaneous95_high": point[i] + crit * scale[i],
                        "bootstrap_max_critical": float(crit)})
    else:
        family = []

    groups = [
        ("different_energy_pair", subset.energy_pair_differs, [(f"{c}_energy", c) for c in LESIONS]),
        ("matched_available", subset.match_available, [("E3", "matched_neighbors"), ("E1", "matched_one")]),
        ("matched_common_support", subset.match_common_support,
         [("E3", "matched_neighbors"), ("E1", "matched_one"),
          ("E3", "B0"), ("matched_neighbors", "B0"), ("E1", "B0"), ("matched_one", "B0")]),
    ]
    for i, (scope, mask, comparisons) in enumerate(groups):
        group = subset[mask]
        if not len(group):
            continue
        extra, _ = paired_rows(contrast_inputs(tables, group, comparisons, metrics, tag, scope),
                               boot_weights(len(group), 40 + 3 * cls + i))
        found.extend(extra)
    return found, family


def contrast_inputs(tables, subset, comparisons, metrics, tag, scope):
    records = []
    for condition, reference in comparisons:
        left, right = (tables[name].loc[subset.index] for name in (condition, reference))
        for metric in metrics:
            records.append(({"class": tag, "condition": condition, "reference": reference,
                             "subsample": scope, "low_n": len(subset) < 100, "metric": metric},
                            (left[metric] - right[metric]).to_numpy(dtype="float32")))
    return records


def kinematic_slices(tables, subset, cls, bins):
    records = []
    for j, key in enumerate(FEATURES):
        low, high = bins[key]
        assignment = np.where(subset[key] <= low, 1, np.where(subset[key] <= high, 2, 3))
        for bin_number in (1, 2, 3):
            block = subset.loc[assignment == bin_number]
            if not len(block):
                continue
            w = boot_weights(len(block), 60 + 50 * cls + 3 * j + bin_number)
            result, _ = paired_rows([
                ({"class": CLASS_NAME[cls], "feature": key, "bin": bin_number,
                  "low_n": len(block) < 100, "lower_bound_open": [None, low, high][bin_number - 1],
                  "upper_bound_closed": [low, high, None][bin_number - 1],
                  "condition": name, "metric": metric}, tables[name].loc[block.index, metric].to_numpy("float32"))
                for name in LESIONS for metric in ("delta_p_top", "delta_u", "phi_i2_l2")
            ], w)
            records.extend(result)
    return records


def threshold_results(tables, subset, cls, weights, threshold):
    nominal = tables["B0"].loc[subset.index, "accept"].to_numpy(dtype=bool)
    signed = []
    records = []
    for name, table in tables.items():
        if name == "R_E2_random_mean":
            continue
        value = table.loc[subset.index, "accept"].to_numpy(dtype=bool)
        delta = value.astype("float32") - nominal
        signed.append(({"condition": name}, delta))
        parent = RECOVERY_PARENTS.get(name)
        eligible = restored = reversed_negative = None
        if parent:
            parent_value = tables[parent].loc[subset.index, "accept"].to_numpy(dtype=bool)
            lost = nominal & ~parent_value
            eligible = int(lost.sum())
            restored = int((lost & value).sum())
            reversed_negative = int((~nominal & parent_value & ~value).sum())
        records.append({
            "class": CLASS_NAME[cls], "condition": name, "threshold": threshold, "n": len(value),
            "accepted": int(value.sum()), "accept_rate": float(value.mean()),
            "B0_accepted": int(nominal.sum()),
            "B0_accept_to_reject": int((nominal & ~value).sum()),
            "B0_reject_to_accept": int((~nominal & value).sum()),
            "recovery_parent": parent, "B0_positive_lost_by_parent": eligible,
            "restored_B0_accepts": restored, "restored_B0_rejections": reversed_negative,
            "recovery_fraction": restored / eligible if eligible else None,
        })
    boot, _ = paired_rows(signed, weights)
    for row, interval in zip(records, boot):
        assert row["condition"] == interval["condition"]
        row.update({"paired_delta_accept_rate": interval["mean"], "ci95_low": interval["ci95_low"],
                    "ci95_high": interval["ci95_high"]})
    return records


def p_auc(tables):
    records = []
    ref = tables["B0"]
    baseline = roc_auc_score(ref.label, ref.p_top)
    for name, table in tables.items():
        if name == "R_E2_random_mean":
            continue
        auc = roc_auc_score(table.label, table.p_top)
        records.append({"condition": name, "n": len(table), "auc": auc, "delta_auc": auc - baseline})
    return records


def direction_tables(meta, tables, calibration):
    basis = np.load(OUT / "calibration_basis.npy", allow_pickle=False)
    with h5py.File(OUT / "representations.h5", "r") as vec:
        ids = vec["jet_id"][:]
        lost = vec["B0/interaction_sum"][:] - vec["E2/interaction_sum"][:]
    assert np.array_equal(ids, meta.index.to_numpy())
    coords = lost @ basis
    delta_sq = np.sum(lost.astype("float64")**2, axis=1)
    coord_sq = np.sum(coords**2, axis=1)
    per_jet = pd.DataFrame({"jet_id": ids, "lost_sq_norm": delta_sq, "projection_sq_norm": coord_sq,
                            **{f"axis_{k + 1}": coords[:, k] for k in range(coords.shape[1])}})
    per_jet.to_csv(OUT / "direction_per_jet.csv", index=False)
    rows, relations = [], []
    for cls, label in CLASS_NAME.items():
        select = meta.label.to_numpy() == cls
        energy = delta_sq[select].sum()
        for i in range(coords.shape[1]):
            strongest = np.argsort(np.abs(basis[:, i]))[-3:][::-1]
            rows.append({
                "class": label, "axis": i + 1, "n": int(select.sum()),
                "calibration_singular_value": calibration["svd_values"][i],
                "mean_coordinate": float(coords[select, i].mean()),
                "rms_coordinate": float(np.sqrt(np.mean(coords[select, i]**2))),
                "test_lost_energy_fraction": float(np.sum(coords[select, i]**2) / energy),
                "strongest_latent_channels_zero_based": ",".join(map(str, strongest)),
                "strongest_loadings": ",".join(f"{x:.6f}" for x in basis[strongest, i]),
            })
        for physical in FEATURES:
            for name, column in [("E2_lost_I_l2", np.sqrt(delta_sq)),
                                 ("calibration_axis_1", coords[:, 0]),
                                 ("E2_delta_p_top", tables["E2"].delta_p_top.to_numpy())]:
                r = spearmanr(meta[physical].to_numpy()[select], column[select]).statistic
                relations.append({"class": label, "n": int(select.sum()), "physical": physical,
                                  "measurement": name, "spearman_rho": r})
    pd.DataFrame(rows).to_csv(OUT / "direction_summary.csv", index=False)
    pd.DataFrame(relations).to_csv(OUT / "physical_associations_exploratory.csv", index=False)


def main():
    calibration = json.loads((OUT / "calibration.json").read_text())
    metrics = json.loads((OUT / "analysis_checks.json").read_text())
    assert metrics["n"] in (12000, 10000) and metrics["status"] == "PASS"
    jets = pd.read_csv(JET_INFO).query("split == 'analysis'").sort_values("jet_id").set_index("jet_id")
    matches = pd.read_csv(OUT / "mechanism_and_matching.csv").set_index("jet_id")
    meta = jets.join(matches, validate="one_to_one")
    assert len(meta) == metrics["n"]
    frame = pd.read_csv(OUT / "per_jet.csv")
    tables = {condition: group.set_index("jet_id").sort_index() for condition, group in frame.groupby("condition")}
    for name, group in tables.items():
        assert group.index.equals(meta.index)
        assert np.array_equal(group.label, meta.label)
    random_names = [f"R_E2_dir{i}" for i in range(1, 5)]
    # This virtual control averages four independent equal-norm intervention responses per jet.
    mean_columns = list(dict.fromkeys(["p_top", "e_QCD", "e_top", "u", *EFFECT_METRICS]))
    virtual = tables[random_names[0]].loc[:, mean_columns].copy()
    for name in random_names[1:]:
        virtual += tables[name].loc[:, mean_columns]
    tables["R_E2_random_mean"] = virtual / len(random_names)
    main, contrasts, primary, slices, accepted, matched = [], [], [], [], [], []
    for cls, label in CLASS_NAME.items():
        subset = meta[meta.label == cls]
        assert len(subset) == metrics["n"] // 2
        weights = boot_weights(len(subset), 11 + cls)
        main += class_effects(tables, subset, cls, weights)
        effect_rows, family = all_contrasts(tables, subset, cls, weights)
        contrasts += effect_rows
        primary += family
        slices += kinematic_slices(tables, subset, cls, calibration["tertiles"])
        accepted += threshold_results(tables, subset, cls, weights, calibration["threshold"])
        for scope, sub in (("available", subset[subset.match_available]),
                           ("common_support", subset[subset.match_common_support])):
            if not len(sub):
                continue
            row = {"class": label, "scope": scope, "class_n": len(subset), "n": len(sub),
                   "distance_median": sub.match_rms.median(), "distance_q90": sub.match_rms.quantile(.9)}
            row.update({f"mean_{x}": sub[x].mean() for x in sub.columns if x.startswith("match_scaled_delta")})
            matched.append(row)
        print(f"Stage 4 inference complete for {label}.", flush=True)
    for name, records in (
        ("class_effects", main), ("paired_contrasts", contrasts), ("primary_family_top", primary),
        ("kinematic_slices", slices), ("threshold_metrics", accepted), ("match_balance", matched),
        ("absolute_scores", absolute(tables, meta)), ("auc_by_condition", p_auc(tables)),
    ):
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False)
    direction_tables(meta, tables, calibration)
    dump("statistics_protocol.json", {
        "plan_sha256": sha256(OUT / "PLAN.md"), "bootstrap_replicates": BOOTSTRAP,
        "ci": "Class-specific same-jet percentile bootstrap for mean, except simultaneous primary family",
        "primary_simultaneous_ci": "Centered bootstrap max statistic with bootstrap scale",
        "threshold": calibration["threshold"], "threshold_operator": ">",
        "percent_points": "CSV probability changes are fractions. Multiply by 100 for percentage points.",
        "matched_common_support": "Prespecified RMS <= 0.75 on calibration-standardized features",
        "random_latent_control": "Four equal-norm orthogonal direction additions averaged per jet",
        "physical_associations": "Exploratory within-class Spearman correlations. Point estimates.",
    })


if __name__ == "__main__":
    main()

