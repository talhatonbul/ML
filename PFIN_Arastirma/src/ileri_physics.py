"""Stage 8: predeclared physical slices, covariate matching and conditional relations."""

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from core import edl, load_model
from ileri_data import A6, A7, A8, OLD, PHYS_CONTROLS, PHYS_PAIR, PLAN, check_plan, get, put, sha256, stamp
from ileri_stats import CLASSES, paired
from stage4_stats import boot_weights

FEATURES = PHYS_CONTROLS + PHYS_PAIR
OUTCOMES = ["E2_delta", "recovery_delta", "axis1", "axis2", "axis3", "axis4"]


def input_frames():
    cal_x = pd.read_csv(A8 / "calibration_physical.csv").set_index("jet_id")
    cal_y = pd.read_csv(A6 / "calibration_replay.csv").set_index("jet_id")
    test_x = pd.read_csv(A7 / "jets.csv").set_index("jet_id")
    test_y = pd.read_csv(A7 / "coordinates.csv").set_index("jet_id")
    assert cal_x.index.equals(cal_y.index) and test_x.index.equals(test_y.index)
    assert (cal_x.label == cal_y.label).all() and not (set(cal_x.index) & set(test_x.index))
    f = pd.read_csv(A7 / "per_jet.csv", usecols=["jet_id", "condition", "p_top"])
    w = f[f.condition.isin(["B0", "E2", "R_E2_subspace"])].pivot(index="jet_id", columns="condition", values="p_top")
    test_y = test_y.assign(E2_delta=w.E2-w.B0, recovery_delta=w.R_E2_subspace-w.E2, p_sub=w.R_E2_subspace)
    return {"calibration": cal_x.join(cal_y.drop(columns=["label"])), "independent": test_x.join(test_y)}


def sq_scale(frame, fit, fields):
    return (frame[fields] - pd.Series(fit["median"])[fields]) / pd.Series(fit["iqr"])[fields]


def match(low, high):
    if not len(low) or not len(high):
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])
    low, high = np.asarray(low), np.asarray(high)
    k = min(40, len(low))
    cost, candidates = cKDTree(low).query(high, k=k)
    if cost.ndim == 1:
        cost, candidates = cost[:, None], candidates[:, None]
    diff = np.abs(high[:, None, :] - low[candidates])
    rms = cost/np.sqrt(low.shape[1])
    upper_idx, rank = np.where((rms <= .35) & (diff.max(2) <= .75))
    bottom_idx = candidates[upper_idx, rank]
    distances = rms[upper_idx, rank]
    sort = np.lexsort((bottom_idx, upper_idx, distances))
    used_hi, used_lo = set(), set()
    keep = []
    for row in sort:
        hi, lo = upper_idx[row], bottom_idx[row]
        if hi in used_hi or lo in used_lo:
            continue
        keep.append(row)
        used_hi.add(hi)
        used_lo.add(lo)
    return upper_idx[keep], bottom_idx[keep], distances[keep]


def standardized_difference(upper, lower):
    pooled = np.sqrt((upper.var(axis=0, ddof=1) + lower.var(axis=0, ddof=1)) / 2)
    delta = upper.mean(axis=0) - lower.mean(axis=0)
    return delta / pooled.replace(0, np.nan)


def matching_table(info, fit, subset_name, cls, feature, tag):
    low_cut, high_cut = fit["tertiles"][feature]
    low, high = info[info[feature] <= low_cut], info[info[feature] > high_cut]
    lows, highs = sq_scale(low, fit, PHYS_CONTROLS), sq_scale(high, fit, PHYS_CONTROLS)
    him, lom, dist = match(lows, highs)
    assert len(np.unique(him)) == len(him) and len(np.unique(lom)) == len(lom)
    differences = highs.iloc[him].to_numpy()-lows.iloc[lom].to_numpy()
    assert np.all(dist <= .35) and np.all(np.abs(differences) <= .75)
    np.testing.assert_allclose(dist, np.sqrt((differences**2).mean(1)), atol=1e-12)
    before = standardized_difference(highs, lows)
    after = standardized_difference(highs.iloc[him], lows.iloc[lom])
    max_smd = float(after.abs().max()) if len(him) > 1 else None
    good = len(him) >= 100 and max_smd is not None and max_smd <= .10
    record = {"sample": subset_name, "class": CLASSES[cls], "feature": feature, "n_low": len(low),
              "n_high": len(high), "pairs": len(him), "upper_coverage": len(him)/len(high),
              "lower_coverage": len(lom)/len(low), "max_abs_SMD": max_smd,
              "median_RMS": float(np.median(dist)) if len(dist) else None,
              "p90_RMS": float(np.quantile(dist, .9)) if len(dist) else None,
              "adequate_support": bool(good)}
    for col in PHYS_CONTROLS:
        record[f"SMD_before_{col}"] = before[col]
        record[f"SMD_after_{col}"] = after[col]
    pairs = pd.DataFrame({
        "sample": subset_name, "class": CLASSES[cls], "feature": feature,
        "upper_ID": high.index[him], "lower_ID": low.index[lom], "RMS": dist,
    })
    effects = []
    if len(him):
        delta = high.iloc[him][OUTCOMES].to_numpy() - low.iloc[lom][OUTCOMES].to_numpy()
        s, _ = paired(delta, boot_weights(len(him), tag))
        effects = [{"sample": subset_name, "class": CLASSES[cls], "feature": feature,
                    "adequate_support": bool(good), "outcome": name, **z} for name, z in zip(OUTCOMES, s)]
    return record, pairs, effects


def conditional(info, fit, subset, cls, feature):
    nuisance = [col for col in PHYS_CONTROLS if col != feature]
    controls = sq_scale(info, fit, nuisance).to_numpy()
    x = sq_scale(info, fit, [feature]).to_numpy()
    design = np.column_stack([np.ones(len(x)), x, controls, controls**2])
    outcome = info[OUTCOMES].to_numpy()
    inv = np.linalg.pinv(design)
    coeff = inv @ outcome
    leverage = np.einsum("ij,ji->i", design, inv)
    residual = (outcome - design @ coeff) / (1-leverage[:, None])
    robust_se = np.sqrt(np.sum((residual * inv[1, :, None])**2, axis=0))
    rank = np.linalg.matrix_rank(design)
    assert rank == design.shape[1]
    return [{"sample": subset, "class": CLASSES[cls], "feature": feature, "outcome": name,
             "n": len(info), "coefficient_per_cal_IQR": coeff[1, j],
             "ci95_low_HC3": coeff[1, j]-1.96*robust_se[j],
             "ci95_high_HC3": coeff[1, j]+1.96*robust_se[j],
             "spearman_unadjusted": spearmanr(info[feature], info[name]).statistic,
             "design_condition_number": np.linalg.cond(design),
             "linear_and_quadratic_controls": ",".join(nuisance)}
            for j, name in enumerate(OUTCOMES)]


def slices(info, fit, subset, cls, feature, tag):
    cut1, cut2 = fit["tertiles"][feature]
    bins = np.where(info[feature] <= cut1, 1, np.where(info[feature] <= cut2, 2, 3))
    outcomes = info[OUTCOMES].to_numpy()
    records = []
    for i in range(1, 4):
        x = outcomes[bins == i]
        if not len(x):
            continue
        s, _ = paired(x, boot_weights(len(x), tag+i))
        records.extend({"sample": subset, "class": CLASSES[cls], "feature": feature, "tertile": i,
                        "n_below_100": len(x) < 100, "outcome": name, **z} for name, z in zip(OUTCOMES, s))
    return records


def gate_patch(frames, matches, effect, balance):
    rms = float(np.sqrt(np.mean(frames["calibration"].query("label==1").axis1**2)))
    e = effect[(effect["class"] == "Top") & (effect.feature == "AB_dr") & (effect.outcome == "axis1")]
    b = balance[(balance["class"] == "Top") & (balance.feature == "AB_dr")]
    signs = np.sign(e["mean"])
    conditions = {
        "matched_at_least_100_and_max_smd_at_most_point10": bool(len(b) == 2 and b.adequate_support.all()),
        "same_nonzero_sign": bool(len(e) == 2 and len(set(signs)) == 1 and (signs != 0).all()),
        "magnitude_each_at_least_0p35_calibration_RMS": bool(len(e) == 2 and (e["mean"].abs() >= .35*rms).all()),
        "paired_intervals_each_exclude_zero": bool(len(e) == 2 and ((e.ci95_low*e.ci95_high) > 0).all()),
    }
    result = {"utc": stamp(), "calibration_axis1_RMS": rms, "minimum_abs_difference": .35*rms,
              "matched": b[["sample", "pairs", "max_abs_SMD"]].to_dict("records"),
              "contrasts": e[["sample", "n", "mean", "ci95_low", "ci95_high"]].to_dict("records"),
              "criteria": conditions, "ran_swap": all(conditions.values())}
    if result["ran_swap"]:
        selected = matches[(matches["sample"] == "independent") & (matches["class"] == "Top") &
                           (matches.feature == "AB_dr")]
        pos = selected[["upper_ID", "lower_ID"]].to_numpy()
        result["swap"] = swap_axis_one(frames["independent"], pos)
    put(A8 / "activation_patch_gate.json", result)
    return result


@torch.inference_mode()
def swap_axis_one(info, pairs):
    torch.set_num_threads(2)
    model, _ = load_model()
    with h5py.File(A7 / "latent.h5", "r") as f:
        ids = pd.Index(f["jet_id"][:])
        phi = f["R_E2_subspace/phi_sum"][:][ids.get_indexer(pairs.flatten())]
        inter = f["R_E2_subspace/interaction_sum"][:][ids.get_indexer(pairs.flatten())]
    basis = np.load(OLD / "calibration_basis.npy", allow_pickle=False)[:, 0]
    observed = info.loc[pairs.flatten(), "axis1"].to_numpy().reshape(-1, 2)
    adjustment = ((observed[:, ::-1]-observed).reshape(-1, 1) * basis).astype("float32")
    own = edl(model.fc(torch.from_numpy(phi + inter)))[0][:, 1].numpy()
    exchanged = edl(model.fc(torch.from_numpy(phi + (inter + adjustment))))[0][:, 1].numpy()
    np.testing.assert_allclose(own, info.loc[pairs.flatten()].p_sub, atol=1e-5, rtol=0)
    delta = (exchanged-own).reshape(-1, 2)
    vals = pd.DataFrame({"upper_ID": pairs[:, 0], "lower_ID": pairs[:, 1],
                         "upper_delta_p": delta[:, 0], "lower_delta_p": delta[:, 1]})
    vals.to_csv(A8 / "activation_swap_per_pair.csv", index=False)
    s, _ = paired(delta, boot_weights(len(delta), 709))
    return {"upper_receives_lower_axis": s[0], "lower_receives_upper_axis": s[1]}


def main():
    check_plan()
    assert get(A7 / "verification.json")["status"] == "PASS"
    fit = get(A8 / "frozen_physics.json")
    assert fit["plan_sha256"] == PLAN
    assert sha256(A8 / "frozen_physics.json") == get(A7 / "sample_identity.json")["physics_lock_sha256"]
    frames = input_frames()
    balances, matched, effects, adjusted, sliced = [], [], [], [], []
    for k, (subset, full) in enumerate(frames.items()):
        for cls, label in CLASSES.items():
            g = full[full.label == cls]
            assert g[FEATURES+OUTCOMES].notna().all().all()
            for j, feat in enumerate(FEATURES):
                no = k*500 + cls*150 + 4*j
                adjusted.extend(conditional(g, fit, subset, cls, feat))
                sliced.extend(slices(g, fit, subset, cls, feat, no + 101))
                if feat in PHYS_PAIR:
                    b, p, e = matching_table(g, fit, subset, cls, feat, no + 5004)
                    balances.append(b)
                    matched.append(p)
                    effects.extend(e)
        print(f"Physical summaries complete for {subset}.", flush=True)
    b, p, e = pd.DataFrame(balances), pd.concat(matched, ignore_index=True), pd.DataFrame(effects)
    b.to_csv(A8 / "matching_balance.csv", index=False)
    p.to_csv(A8 / "matched_ids.csv", index=False)
    e.to_csv(A8 / "matched_effects.csv", index=False)
    pd.DataFrame(adjusted).to_csv(A8 / "conditional_HC3.csv", index=False)
    pd.DataFrame(sliced).to_csv(A8 / "tertile_effects.csv", index=False)
    gate = gate_patch(frames, p, e, b)
    put(A8 / "verification.json", {
        "status": "PASS", "utc": stamp(), "calibration_n": len(frames["calibration"]),
        "independent_n": len(frames["independent"]), "conditional_rows": len(adjusted),
        "matched_comparisons": len(b), "adequate_matching_comparisons": int(b.adequate_support.sum()),
        "matched_pair_reuse_within_comparison": False, "activation_swap_executed": gate["ran_swap"],
        "plan_sha256": PLAN,
    })
    print("Stage 8 complete.", flush=True)


if __name__ == "__main__":
    main()


