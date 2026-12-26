"""Stage 6: independently replay calibration, mask semantics and published summaries."""

import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import core
from core import compute_inputs, equivalence, evaluator_parts, load_model
from ileri_data import A6, OLD, ROOT, PLAN, check_plan, get, model_hashes, old_momenta, previous_ids, put, sha256, stamp
from interventions import check_source_mask, run_interventions
from stage4_data import prior_integrity, read_inputs
from stage4_run import nominal_and_e2

REPS = 2000
COLS = ["p_top", "e_top", "e_QCD", "u"]


def snapshot():
    files = [ROOT / s for s in ("PFIN_PILOT_RAPORU.md", "PFIN_ARASTIRMA_TOPLU_RAPORU.md", "README.md")]
    files += [p for p in (ROOT / "results").iterdir() if p.is_file()]
    files += [p for p in OLD.rglob("*") if p.is_file()]
    files += [p for p in (ROOT / "src").glob("*.py") if not p.name.startswith("ileri_")]
    files += [p for loc in ("data", "models", "sources", "logs") for p in (ROOT / loc).rglob("*") if p.is_file()]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(files))}


def replay_mask(model, dataset, positions, jet_ids, e_pairs):
    r, s = torch.triu_indices(60, 60, offset=1)
    assert torch.equal(r, model.Rr.argmax(0)) and torch.equal(s, model.Rs.argmax(0))
    evaluator = evaluator_parts()
    maximum = 0.
    total = {}
    for offset in range(0, len(positions), 16):
        j = positions[offset:offset+16]
        x, m, aug, y = dataset[j]
        first = torch.tensor([[0, 1]]).expand(len(j), -1)
        shared = compute_inputs(model, x, aug, m)
        traces, masks, _ = run_interventions(model, shared, first, torch.from_numpy(e_pairs[j]), jet_ids[j])
        base = traces["B0"]
        maximum = max(maximum, *equivalence(base.evidence, model(x, aug, m)).values())
        ev = check_source_mask(model, evaluator, shared, x, aug, m, y, first, traces)
        maximum = max(maximum, *(a for val in ev.values() for a in val.values()))
        valid = m[:, 0, r].bool() & m[:, 0, s].bool()
        touches = (r < 2) | (s < 2)
        for name, kill in (("E1", r.eq(0) & s.eq(1)), ("E2", touches & ~(r.eq(0) & s.eq(1))),
                           ("E3", touches), ("P", touches)):
            drop = kill & valid
            assert torch.equal(masks[name], drop)
            weights = shared.raw_edges * (valid & ~drop)[:, :, None]
            torch.testing.assert_close(traces[name].edges, weights, atol=0, rtol=0)
            edge_t = weights.transpose(1, 2).contiguous()
            result = (edge_t @ model.Rr.T.contiguous() + edge_t @ model.Rs.T.contiguous())
            result = (result / aug[:, 6, None, None]) * m
            torch.testing.assert_close(result, traces[name].neighborhood, atol=0, rtol=0)
            assert torch.equal(traces[name].phi, base.phi)
            total[name] = total.get(name, 0) + int(drop.sum())
        assert (traces["P"].phi_i2[:, :, :2] == 0).all()
        assert torch.equal(traces["E3"].phi_i2[:, :, 2:], traces["P"].phi_i2[:, :, 2:])
        assert torch.equal(traces["D"].phi_i2, base.phi_i2)
        assert (traces["D"].phi[:, :, :2] == 0).all()
        assert torch.equal(traces["D"].phi[:, :, 2:], base.phi[:, :, 2:])
        assert torch.equal(base.evidence, traces["R_full"].evidence)
    return {"n": len(positions), "max_e_p_u_absolute_error": maximum,
            "sum_of_masked_edges": total, "original_N_normalization_exact": True}


def identities():
    a, b = previous_ids()
    pa, pb = old_momenta()
    for index, data in ((a, pa), (b, pb)):
        source = data.set_index("jet_id").loc[index.jet_id]
        for col in ("is_signal_new", "ttv"):
            assert np.array_equal(index[col], source[col])
        assert set(source.ttv) == {1}
    is_cal = b.split.eq("calibration")
    is_test = b.split.eq("analysis")
    assert not (is_cal & is_test).any()
    h = pd.Series(model_hashes(pb), index=pb.jet_id)
    cal, test = [set(h.loc[b.loc[sel, "jet_id"]]) for sel in (is_cal, is_test)]
    prior = set(model_hashes(pa))
    assert len(cal) == 4000 and len(test) == 12000 and not (cal & test or cal & prior or test & prior)
    assert not set(a.loc[a.pilot, "jet_id"]) & set(a.loc[a.baseline, "jet_id"])
    return {"pilot_pool": len(a), "stage4_pool": len(b), "calibration": len(cal),
            "stage4_analysis": len(test), "ID_and_selected_input_overlap": 0,
            "duplicate_old_candidates_excluded_by_stage4": int(b.split.eq("duplicate_excluded").sum())}


def bootstrap(matrix, seed):
    rng = np.random.default_rng(seed)
    n = len(matrix)
    draws = np.empty((REPS, n), dtype="float32")
    for i in range(REPS):
        draws[i] = rng.multinomial(n, np.full(n, 1/n))
    draws /= n
    return draws @ matrix.astype("float32")


def raw_summary():
    frame = pd.read_csv(OLD / "per_jet.csv")
    groups = {name: f.set_index("jet_id").sort_index() for name, f in frame.groupby("condition")}
    persisted = pd.read_csv(OLD / "class_effects.csv").set_index(["class", "condition", "metric"])
    measured_rates = pd.read_csv(OLD / "threshold_metrics.csv").set_index(["class", "condition"])
    alpha = frame[["e_QCD", "e_top"]].to_numpy() + 1
    np.testing.assert_allclose(alpha[:, 1] / alpha.sum(1), frame.p_top, atol=2e-7, rtol=0)
    np.testing.assert_allclose(2 / alpha.sum(1), frame.u, atol=2e-7, rtol=0)
    threshold = np.float32(get(OLD / "calibration.json")["threshold"])
    rates, summary = [], []
    arc = pd.Series({name: roc_auc_score(tab.label, tab.p_top) for name, tab in groups.items()}, name="auc")
    old_auc = pd.read_csv(OLD / "auc_by_condition.csv").set_index("condition")
    np.testing.assert_allclose(arc, old_auc.loc[arc.index, "auc"], atol=1e-12)
    for label, label_name in ((0, "QCD"), (1, "Top")):
        ids = groups["B0"].query("label == @label").index
        base = groups["B0"].loc[ids]
        nominal = base.p_top.to_numpy(dtype="float32") > threshold
        parent = groups["E2"].loc[ids].p_top.to_numpy(dtype="float32") > threshold
        contrasts = {}
        for condition, table in groups.items():
            assert table.index.equals(groups["B0"].index)
            test = table.loc[ids]
            accepted = test.p_top.to_numpy(dtype="float32") > threshold
            ref = measured_rates.loc[(label_name, condition)]
            lost, gained = int((nominal & ~accepted).sum()), int((~nominal & accepted).sum())
            assert lost == ref.B0_accept_to_reject and gained == ref.B0_reject_to_accept
            assert accepted.sum() == ref.accepted
            recovery = int((nominal & ~parent & accepted).sum()) if condition == "R_E2_subspace" else None
            if recovery is not None:
                assert recovery == ref.restored_B0_accepts
            rates.append({"class": label_name, "condition": condition, "accepted": int(accepted.sum()),
                          "loss": lost, "gain": gained, "recovered_E2": recovery})
            for col in COLS:
                contrasts[(condition, col)] = (test[col] - base[col]).to_numpy()
        ans = bootstrap(np.column_stack(list(contrasts.values())), 8871 + label)
        for j, ((condition, col), delta) in enumerate(contrasts.items()):
            ref = persisted.loc[(label_name, condition, "delta_" + col)]
            ci = np.quantile(ans[:, j], [.025, .975])
            np.testing.assert_allclose(delta.mean(), ref["mean"], rtol=1e-5, atol=1e-6)
            if col == "p_top":
                np.testing.assert_allclose(ci, ref[["ci95_low", "ci95_high"]].to_numpy(dtype=float),
                                           atol=.0035, rtol=0)
            summary.append({"class": label_name, "condition": condition, "metric": col,
                            "mean": delta.mean(), "median": np.median(delta),
                            "ci95_low": ci[0], "ci95_high": ci[1]})
        direct = [("E2", "E1"), ("P", "E3"), ("D", "B0"), ("R_E2_subspace", "E2")]
        ans = bootstrap(np.column_stack([(groups[c].loc[ids].p_top-groups[r].loc[ids].p_top)
                                         for c, r in direct]), 8874 + label)
        old = pd.read_csv(OLD / "paired_contrasts.csv").query("subsample == 'all' and metric == 'p_top'")
        for j, (c, r) in enumerate(direct):
            vals = groups[c].loc[ids].p_top-groups[r].loc[ids].p_top
            old_row = old[(old["class"] == label_name) & (old.condition == c) & (old.reference == r)].iloc[0]
            ci = np.quantile(ans[:, j], [.025, .975])
            np.testing.assert_allclose(vals.mean(), old_row["mean"], atol=1e-7)
            np.testing.assert_allclose(ci, [old_row.ci95_low, old_row.ci95_high], atol=.0035)
            summary.append({"class": label_name, "condition": c, "reference": r, "metric": "p_top",
                            "mean": vals.mean(), "median": vals.median(), "ci95_low": ci[0], "ci95_high": ci[1]})
    arc.to_csv(A6 / "stage4_auc_recomputed.csv")
    pd.DataFrame(rates).to_csv(A6 / "stage4_decisions_recomputed.csv", index=False)
    pd.DataFrame(summary).to_csv(A6 / "stage4_effects_recomputed.csv", index=False)
    report = (ROOT / "PFIN_ARASTIRMA_TOPLU_RAPORU.md").read_text(encoding="utf-8-sig")
    top = next(row for row in rates if row["class"] == "Top" and row["condition"] == "R_E2_subspace")
    assert int(top["recovered_E2"]) == 1060 and "1.060" in report and "1.089" in report
    assert f"{arc['B0']:.5f}".replace(".", ",") in report
    pilot_nominal = pd.read_csv(ROOT / "results" / "nominal_baseline.csv")
    pilot_auc = roc_auc_score(pilot_nominal.label, pilot_nominal.p_top)
    assert f"{pilot_auc:.5f}".replace(".", ",") in report
    pilot = pd.read_csv(ROOT / "results" / "pilot_per_jet.csv")
    pilot_values = pilot.query("label == 1").groupby("condition").delta_p_top.mean()
    for key, target in (("E1", .61), ("E2", -13.88), ("E3", -13.42), ("P", -15.84), ("D", -9.95)):
        assert round(100 * pilot_values[key], 2) == target
    put(A6 / "report_correction.json", {
        "source": "results/pilot_per_jet.csv", "class": "Top", "condition": "E1",
        "raw_mean_percentage_points": float(100 * pilot_values["E1"]),
        "previous_display": "+0.60", "correct_two_decimal_display": "+0.61",
        "cause": "Presentation rounding at the 0.605 boundary. Raw scores and inference are unchanged.",
    })
    return {"stage4_auc": float(arc["B0"]), "pilot_independent_auc": float(pilot_auc),
            "recovered_top": int(top["recovered_E2"]), "outputs_recalculated": len(frame), "bootstrap_reps": REPS}


def calibration_replay(model, data, info):
    ref = get(OLD / "calibration.json")
    basis = np.load(OLD / "calibration_basis.npy", allow_pickle=False)
    assert sha256(OLD / "calibration_basis.npy") == ref["basis_sha256"]
    j = np.flatnonzero(info.split.eq("calibration"))
    cal_logged = pd.read_csv(OLD / "calibration_scores.csv")
    assert np.array_equal(info.jet_id.to_numpy()[j], cal_logged.jet_id)
    records, summaries = [], []
    B = torch.from_numpy(basis.astype("float32"))
    for offset in range(0, len(j), 16):
        idx = j[offset:offset+16]
        base, e2, _ = nominal_and_e2(model, data, idx)
        phi = e2.phi.sum(-1)
        inter = e2.phi_i2.sum(-1)
        lost = base.phi_i2.sum(-1) - inter
        zfix = phi + (inter + (lost @ B) @ B.T)
        score = [core.edl(e)[0][:, 1].numpy() for e in (base.evidence, e2.evidence, model.fc(zfix))]
        records.append(lost.numpy())
        summaries.append(pd.DataFrame({
            "jet_id": info.jet_id.to_numpy()[idx], "label": info.label.to_numpy()[idx],
            "p_B0": score[0], "p_E2": score[1], "p_sub": score[2],
            "E2_delta": score[1] - score[0], "recovery_delta": score[2] - score[1],
        }))
    result = pd.concat(summaries, ignore_index=True)
    lost = np.concatenate(records).astype("float64")
    _, _, vh = np.linalg.svd(lost[result.label == 1], full_matrices=False)
    projector_error = float(np.linalg.norm(vh[:4].T @ vh[:4] - basis @ basis.T, ord="fro"))
    assert projector_error <= 1e-8
    scores = result.p_B0.to_numpy()
    np.testing.assert_allclose(scores, cal_logged.nominal_p_top, atol=1e-7, rtol=0)
    threshold = float(np.quantile(scores[result.label == 0], .95, method="higher"))
    assert abs(threshold - ref["threshold"]) <= 1e-7
    coords = lost @ basis
    for i in range(4):
        result[f"axis{i+1}"] = coords[:, i]
    result.to_csv(A6 / "calibration_replay.csv", index=False)
    return {"projector_Fro_error": projector_error, "threshold_recomputed": threshold,
            "threshold_abs_error": abs(threshold - ref["threshold"]), "basis_sha256": ref["basis_sha256"],
            "calibration_count": len(result), "direction_fit_top": int((result.label == 1).sum())}


def historical():
    p = core.SOURCE / "evaluation" / "PFIN-Explorer.ipynb"
    nb = get(p)
    text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    wanted = [line.strip() for line in text.splitlines()
              if any(k in line for k in ("nominal_1.0_baseline", "batch_size=512", "mask_index=(i,j)",
                                         "shuffle=False", "test.h5", "removeOutliers", "figures/"))]
    assert "nominal_1.0_baseline" in text and "mask_index=(i,j)" in text
    assert re.search(r"if idx == 100:\s+break", core.PAIRWISE.read_text())
    put(A6 / "historical_evidence.json", {
        "paper_2023": "https://doi.org/10.1088/2632-2153/ace0a1",
        "paper_2025": "https://arxiv.org/html/2501.05656v1#S6",
        "notebook_sha256": sha256(p), "public_notebook_lines": wanted,
        "public_notebook_max_test_rows_with_512_batch": 51712,
        "finding": "Notebook points to the nominal EDL TopData baseline and public PairwiseEvaluator. "
                   "Exact historical checkpoint bytes, row IDs, figure-build logs or linkage "
                   "for either published figure are not established.",
    })


@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    check_plan()
    prior_integrity()
    target = A6 / "preserved_files.json"
    frozen = snapshot()
    if target.exists():
        assert frozen == get(target)
    else:
        put(target, frozen)
    print("Old files, manifests and sample archives read.", flush=True)
    ids = identities()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.version.cuda is None
    model, state = load_model()
    pilot_data, pil_raw, order = core.inputs()
    pilot_idx = pd.read_csv(ROOT / "results" / "nominal_pilot.csv").jet_id.to_numpy()[:64]
    pos = pd.Index(pil_raw.jet_id).get_indexer(pilot_idx)
    assert (pos >= 0).all()
    pilot = replay_mask(model, pilot_data, pos, pil_raw.jet_id.to_numpy(), order["energy_ab"])
    data, info, orders, _ = read_inputs()
    test = np.flatnonzero(info.split.eq("analysis"))[:64]
    recent = replay_mask(model, data, test, info.jet_id.to_numpy(), orders["energy_ab"])
    print("Mask replay and original CPU equality passed on both earlier samples.", flush=True)
    cal = calibration_replay(model, data, info)
    print("Frozen threshold and direction projector independently rebuilt.", flush=True)
    raw = raw_summary()
    historical()
    assert snapshot() == frozen
    put(A6 / "audit.json", {
        "status": "PASS", "utc": stamp(), "time_s": time.perf_counter() - t0, "plan_sha256": PLAN,
        "model": state, "preserved_files": len(frozen), "identities": ids, "pilot_replay": pilot,
        "stage4_replay": recent, "calibration_replay": cal, "raw_summary": raw,
        "historical_figure_equality": "UNVERIFIED",
    })
    print("Stage 6 PASS.", flush=True)


if __name__ == "__main__":
    main()


