"""Run preregistered CPU calibration and paired Stage 4 interventions."""

import argparse
import hashlib
import json
import platform
from time import perf_counter, process_time

import h5py
import numpy as np
import pandas as pd
import torch

from core import (assert_edl, compute_inputs, edl, equivalence, evaluator_parts, load_model, observe)
from interventions import check_source_mask, check_unchanged, run_interventions
from run_pilot import memory_mib
from stage4_data import FEATURES, OUT, PLAN_SHA256, SEED, dump, lock_plan, pair_columns, read_inputs, sha256

BASIS_SIZE = 4
RANDOM_DIRECTIONS = 4
MATCH_COLUMNS = ["log_pair_pt_share", "log_dr", "log_kt", "z", "log_mass"]


def weight_hash(model):
    digest = hashlib.sha256()
    for name, param in model.state_dict().items():
        digest.update(name.encode())
        digest.update(param.numpy().tobytes())
    return digest.hexdigest()


def rows(data, idx):
    return data[idx]


def energy_masks(model, shared, energy_ab):
    nodes = torch.zeros_like(shared.mask[:, 0].bool()).scatter_(1, energy_ab, True)
    r, s = model.Rr.argmax(0), model.Rs.argmax(0)
    both = nodes[:, r] & nodes[:, s] & shared.valid_edges
    incident = (nodes[:, r] | nodes[:, s]) & shared.valid_edges
    return nodes, both, incident


def nominal_and_e2(model, data, idx):
    x, mask, aug, _ = rows(data, idx)
    shared = compute_inputs(model, x, aug, mask)
    nominal = observe(model, shared)
    _, both, incident = energy_masks(model, shared, torch.tensor([[0, 1]]).expand(len(x), -1))
    e2 = observe(model, shared, remove_edges=incident & ~both)
    equivalence(nominal.evidence, model(x, aug, mask))
    return nominal, e2, shared


def calibrate(model, data, info, saved, batch):
    t0 = perf_counter()
    basis_inputs, nominal_ps = [], []
    cal_positions = np.flatnonzero(info.split.to_numpy() == "calibration")
    for offset in range(0, len(cal_positions), batch):
        idx = cal_positions[offset:offset + batch]
        nominal, e2, _ = nominal_and_e2(model, data, idx)
        p, u = edl(nominal.evidence)
        assert_edl(nominal.evidence, p, u)
        lost = nominal.phi_i2.sum(-1) - e2.phi_i2.sum(-1)
        basis_inputs.append(lost[info.label.to_numpy()[idx] == 1].numpy())
        nominal_ps.append(p[:, 1].numpy())
    losses = np.concatenate(basis_inputs).astype("float64")
    _, values, directions = np.linalg.svd(losses, full_matrices=False)
    basis = directions[:BASIS_SIZE].T
    # Choose a reproducible sign for each axis. The projection does not depend on axis signs.
    dominant = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[dominant, np.arange(BASIS_SIZE)])
    np.testing.assert_allclose(basis.T @ basis, np.eye(BASIS_SIZE), atol=1e-12)
    np.save(OUT / "calibration_basis.npy", basis)
    cal = info.iloc[cal_positions].copy()
    cal["nominal_p_top"] = np.concatenate(nominal_ps)
    cal.to_csv(OUT / "calibration_scores.csv", index=False)
    qcd = cal.loc[cal.label == 0, "nominal_p_top"].to_numpy()
    threshold = float(np.quantile(qcd, .95, method="higher"))
    fpr = float(np.mean(qcd > threshold))
    assert len(losses) == len(qcd) == 2000 and fpr <= .05
    saved_cal = saved[:, cal_positions].astype("float64")
    denom = np.hypot(saved_cal[1], saved_cal[2]).sum(1)
    phys = pair_columns(saved_cal, np.array([0]), np.array([1]), denom)[:, 0]
    scale = np.maximum(np.std(phys, axis=0), 1e-6)
    result = {
        "n_top": int((cal.label == 1).sum()), "n_QCD": len(qcd),
        "threshold": threshold, "threshold_operator": "strict >",
        "calibration_qcd_fpr": fpr, "qcd_nominal_equal_to_threshold": int((qcd == threshold).sum()),
        "calibration_basis": "uncentered SVD of I(B0)-I(E2) on calibration top jets",
        "basis_k": BASIS_SIZE, "basis_sha256": sha256(OUT / "calibration_basis.npy"),
        "svd_values": values.tolist(), "calibration_explained_uncentered_energy": float(
            np.sum(values[:BASIS_SIZE]**2) / np.sum(values**2)),
        "match_features": dict(zip(MATCH_COLUMNS, scale.tolist())), "match_support_distance": .75,
        "tertiles": {key: np.quantile(cal[key], [1/3, 2/3]).tolist() for key in FEATURES},
        "elapsed_s": perf_counter() - t0, "memory": memory_mib(),
        "plan_sha256": PLAN_SHA256, "frozen_model_state_sha256": weight_hash(model),
    }
    dump("calibration.json", result)
    print(f"Calibration completed for {len(cal)} jets in {result['elapsed_s']:.2f}s", flush=True)


def matched_controls(model, shared, saved, ids, scale):
    r, s = model.Rr.argmax(0).numpy(), model.Rs.argmax(0).numpy()
    assert r[0] == 0 and s[0] == 1
    particle_pt = np.hypot(saved[1], saved[2])
    features = pair_columns(saved.astype("float64"), r, s, particle_pt.sum(1))
    distances = np.sqrt(np.mean(((features - features[:, :1]) / scale)**2, axis=2))
    eligible = shared.valid_edges.numpy() & (r > 1)[None, :] & (s > 1)[None, :]
    distances = np.where(eligible, distances, np.inf)
    best = np.argsort(distances, axis=1, kind="stable")[:, :5]
    pick = np.full(len(ids), -1, dtype=int)
    for i, jet in enumerate(ids):
        candidate = best[i][eligible[i, best[i]]]
        if len(candidate):
            pick[i] = np.random.default_rng([SEED, int(jet), 71]).choice(candidate)
    has = pick >= 0
    safe = np.maximum(pick, 0)
    endpoints = np.stack([r[safe], s[safe]], 1)
    aa = endpoints[:, 0, None]
    bb = endpoints[:, 1, None]
    one = torch.from_numpy((np.arange(len(r))[None, :] == pick[:, None]) & has[:, None])
    neighbors = torch.from_numpy(has[:, None] & (
        (r[None, :] == aa) | (s[None, :] == aa) | (r[None, :] == bb) | (s[None, :] == bb)
    )) & shared.valid_edges
    n = shared.mask[:, 0].bool().sum(1)
    assert torch.equal(one.sum(1), torch.from_numpy(has).long())
    assert torch.equal(neighbors.sum(1), torch.where(torch.from_numpy(has), 2*n-3, 0))
    row = np.arange(len(ids))
    dist = distances[row, safe]
    differences = np.where(has[:, None], (features[row, safe] - features[:, 0]) / scale, np.nan)
    details = {"match_A": np.where(has, endpoints[:, 0], -1),
               "match_B": np.where(has, endpoints[:, 1], -1),
               "match_available": has, "match_rms": dist,
               "match_common_support": has & (dist <= .75)}
    details.update({f"match_scaled_delta_{name}": differences[:, col]
                    for col, name in enumerate(MATCH_COLUMNS)})
    return one, neighbors, details


def f_trace(model, phi, interaction):
    latent = phi + interaction
    x = latent
    active = []
    for block in model.fc[:-2]:
        pre = block[0](x)
        active.append(pre > 0)
        x = block[1](pre)
    logits = model.fc[-2](x)
    active.append(logits > 0)
    return latent, logits, model.fc[-1](logits), active


def random_patches(ids, basis, norm):
    noise = np.asarray([np.random.default_rng([SEED, int(jet), 82]).normal(
        size=(RANDOM_DIRECTIONS, len(basis))) for jet in ids])
    plane = basis.numpy().astype("float64")
    unit = noise - (noise @ plane) @ plane.T
    unit /= np.linalg.norm(unit, axis=2, keepdims=True)
    np.testing.assert_allclose(unit @ plane, 0, atol=1e-6, rtol=0)
    deltas = torch.from_numpy(unit.astype("float32")) * norm[:, None, None]
    torch.testing.assert_close(deltas.norm(dim=2), norm[:, None].expand(-1, RANDOM_DIRECTIONS),
                               atol=2e-5, rtol=1e-5)
    return deltas


def latent_restorations(outputs, ids, basis):
    nom_phi, nom_int = (outputs["B0"].phi.sum(-1), outputs["B0"].phi_i2.sum(-1))
    e2_phi, e2_int = (outputs["E2"].phi.sum(-1), outputs["E2"].phi_i2.sum(-1))
    p_phi = outputs["P"].phi.sum(-1)
    d_int = outputs["D"].phi_i2.sum(-1)
    check_unchanged(e2_phi, nom_phi)
    check_unchanged(p_phi, nom_phi)
    check_unchanged(d_int, nom_int)
    delta = nom_int - e2_int
    projection = (delta @ basis) @ basis.T
    rest = delta - projection
    norm = projection.norm(dim=1)
    random = random_patches(ids, basis, norm)
    variants = {
        "R_E2_sum": (e2_phi, nom_int),
        "R_P_sum": (p_phi, nom_int),
        "R_D_sum": (nom_phi, d_int),
        "R_E2_subspace": (e2_phi, e2_int + projection),
        "R_E2_complement": (e2_phi, e2_int + rest),
    }
    for i in range(RANDOM_DIRECTIONS):
        variants[f"R_E2_dir{i + 1}"] = (e2_phi, e2_int + random[:, i])
    internal = {
        "E2_lost_int_l2": delta.norm(dim=1).numpy(),
        "E2_projection_l2": norm.numpy(), "E2_complement_l2": rest.norm(dim=1).numpy(),
    }
    return variants, internal


def svalues(e):
    v = e.numpy().astype("float64")
    alpha = v + 1
    return v, alpha, alpha.sum(axis=1)


def evidence_path(e, ref_e, p, u, p0, u0):
    val, alpha, total = svalues(e)
    _, alpha0, total0 = svalues(ref_e)
    denom = total * total0
    dp_top = (alpha[:, 1] - alpha0[:, 1]) * (alpha[:, 0] + alpha0[:, 0]) * .5 / denom
    dp_qcd = -(alpha[:, 0] - alpha0[:, 0]) * (alpha[:, 1] + alpha0[:, 1]) * .5 / denom
    du = -2 * (total - total0) / denom
    np.testing.assert_allclose(dp_top + dp_qcd, (p[:, 1] - p0[:, 1]).numpy(), atol=2e-7, rtol=0)
    np.testing.assert_allclose(du, (u - u0).numpy(), atol=2e-7, rtol=0)
    return {"e_QCD": val[:, 0], "e_top": val[:, 1],
            "alpha_QCD": alpha[:, 0], "alpha_top": alpha[:, 1], "S": total,
            "delta_S": total - total0, "delta_p_top_via_e_top": dp_top,
            "delta_p_top_via_e_QCD": dp_qcd}


def analyze_batch(model, data, info, order, saved, idx, calibration, basis, source_test=None):
    t0, cpu0 = perf_counter(), process_time()
    x, mask, aug, y = rows(data, idx)
    m = info.iloc[idx].reset_index(drop=True)
    ids = m.jet_id.to_numpy()
    ab = torch.from_numpy(order["source_ab"][idx])
    by_energy = torch.from_numpy(order["energy_ab"][idx])
    t = perf_counter()
    original = model(x, aug, mask)
    t_nominal = perf_counter() - t
    shared = compute_inputs(model, x, aug, mask)
    conditions, masks, timings = run_interventions(model, shared, ab, by_energy, ids)
    base = conditions["B0"]
    verified = {"nominal": equivalence(base.evidence, original)}
    if source_test is not None:
        verified.update({f"EvalTools_{key}": val for key, val in check_source_mask(
            model, source_test, shared, x, aug, mask, y, ab, conditions).items()})
    energy_nodes, energy_both, energy_incident = energy_masks(model, shared, by_energy)
    match_one, match_neighbors, match_info = matched_controls(
        model, shared, saved[:, idx], ids, np.array(list(calibration["match_features"].values())))
    for name, edge, nodes in (
        ("E2_energy", energy_incident & ~energy_both, None),
        ("P_energy", energy_incident, energy_nodes),
        ("matched_one", match_one, None), ("matched_neighbors", match_neighbors, None),
    ):
        conditions[name] = observe(model, shared, remove_edges=edge, remove_endpoints=nodes)
        masks[name] = edge
        check_unchanged(conditions[name].phi, base.phi)
        check_unchanged(conditions[name].edges, base.edges, edge[:, :, None])
        assert not conditions[name].edges[edge].any()
    assert torch.equal(masks["E2_energy"].sum(1), mask[:, 0].bool().sum(1) * 2 - 4)
    assert not conditions["P_energy"].phi_i2.transpose(1, 2)[energy_nodes].any()
    same_pair = ~torch.from_numpy(m.energy_pair_differs.to_numpy(copy=True))
    for name in ("E1", "E2", "E3", "P"):
        if same_pair.any():
            check_unchanged(conditions[f"{name}_energy"].evidence[same_pair], conditions[name].evidence[same_pair])
    for name in ("R_full", "R_E1_full", "padding"):
        verified[name] = equivalence(conditions[name].evidence, base.evidence)

    restorations, projection_info = latent_restorations(conditions, ids, basis)
    p0, u0 = edl(base.evidence)
    e0 = base.evidence
    b_phi, b_int = base.phi.sum(-1), base.phi_i2.sum(-1)
    _, _, _, base_active = f_trace(model, b_phi, b_int)
    threshold = calibration["threshold"]
    vectors, tables = {}, []
    for name in [*conditions, *restorations]:
        if name in conditions:
            trace = conditions[name]
            edge_mask = masks[name]
            phi, interaction = trace.phi.sum(-1), trace.phi_i2.sum(-1)
        else:
            parent = "P" if name == "R_P_sum" else "D" if name == "R_D_sum" else "E2"
            trace = conditions[parent]
            edge_mask = masks[parent]
            phi, interaction = restorations[name]
        latent, logits, e, active = f_trace(model, phi, interaction)
        if name in conditions:
            check_unchanged(trace.latent, latent)
            check_unchanged(trace.f_logits, logits)
            check_unchanged(trace.evidence, e)
        if name in ("R_E2_sum", "R_P_sum", "R_D_sum"):
            verified[name] = equivalence(e, e0)
            check_unchanged(base.latent, latent)
        p, u = edl(e)
        assert_edl(e, p, u)
        vectors[name] = {"phi_sum": phi.numpy(), "interaction_sum": interaction.numpy(),
                         "latent": latent.numpy(), "f_logits": logits.numpy()}
        evidence = evidence_path(e, e0, p, u, p0, u0)
        gate = {f"F_gate{j + 1}_changes": (x != ref).sum(1).numpy()
                for j, (x, ref) in enumerate(zip(active, base_active))}
        tables.append(pd.DataFrame({
            "jet_id": ids, "label": m.label, "condition": name, **evidence, **gate,
            "p_top": p[:, 1].numpy(), "p_QCD": p[:, 0].numpy(), "u": u.numpy(),
            "delta_p_top": (p[:, 1] - p0[:, 1]).numpy(),
            "delta_e_top": (e[:, 1] - e0[:, 1]).numpy(), "delta_e_QCD": (e[:, 0] - e0[:, 0]).numpy(),
            "delta_u": (u - u0).numpy(), "accept": p[:, 1].numpy() > threshold,
            "latent_l2": (latent - base.latent).norm(dim=1).numpy(),
            "phi_l2": (phi - b_phi).norm(dim=1).numpy(),
            "phi_i2_l2": (interaction - b_int).norm(dim=1).numpy(),
            "disabled_valid_edges": (edge_mask & shared.valid_edges).sum(1).numpy(),
            "changed_edge_vectors": ((trace.edges != base.edges).any(-1) & shared.valid_edges).sum(1).numpy(),
            "selected_padding_edges": (edge_mask & ~shared.valid_edges).sum(1).numpy(),
        }))

    match = pd.DataFrame({"jet_id": ids, **match_info, **projection_info})
    timing = {"n": len(idx), "wall_s": perf_counter() - t0, "cpu_s": process_time() - cpu0,
              "nominal_s": t_nominal, "pilot_core_conditions_s": sum(v[0] for v in timings.values()),
              **memory_mib()}
    return vectors, pd.concat(tables, ignore_index=True), match, timing, verified


def save_batch(file, vectors, ids, offset, n, width):
    if offset == 0:
        file.create_dataset("jet_id", shape=(n,), dtype="i8")
    file["jet_id"][offset:offset + len(ids)] = ids
    for condition, items in vectors.items():
        group = file.require_group(condition)
        for name, array in items.items():
            if offset == 0:
                group.create_dataset(name, shape=(n, array.shape[1]), dtype="f4",
                                     chunks=(width, array.shape[1]), compression="lzf")
            group[name][offset:offset + len(ids)] = array


def analysis(model, data, info, order, saved, batch, smoke):
    import csv

    calibration = json.loads((OUT / "calibration.json").read_text())
    assert calibration["plan_sha256"] == PLAN_SHA256
    assert calibration["frozen_model_state_sha256"] == weight_hash(model)
    assert sha256(OUT / "calibration_basis.npy") == calibration["basis_sha256"]
    basis = torch.from_numpy(np.load(OUT / "calibration_basis.npy", allow_pickle=False).astype("float32"))
    ids = np.flatnonzero(info.split.to_numpy() == "analysis")
    t0, c0 = perf_counter(), process_time()
    n = 64 if smoke else len(ids)
    ids = ids[:n]
    checks = {}
    times = []
    evaluator = evaluator_parts()
    if smoke:
        for offset in range(0, n, batch):
            _, _, _, timing, verified = analyze_batch(model, data, info, order, saved,
                                                       ids[offset:offset + batch], calibration, basis, evaluator)
            times.append(timing)
            checks.update(verified)
        dump("smoke_checks.json", {"n": n, "checks": checks, "timing": times,
                                  "run_s": perf_counter() - t0, "memory": memory_mib()})
        print(f"Stage 4 checks passed on {n} jets ({perf_counter() - t0:.2f}s).", flush=True)
        return
    assert (OUT / "smoke_checks.json").is_file()
    assert n in (10000, 12000)
    before = weight_hash(model)
    tables_path = OUT / "per_jet.csv.part"
    match_path = OUT / "mechanism_and_matching.csv.part"
    vectors_path = OUT / "representations.h5.part"
    with h5py.File(vectors_path, "w") as vector_file:
        for offset in range(0, n, batch):
            idx = ids[offset:offset + batch]
            vs, result, match, timing, verified = analyze_batch(
                model, data, info, order, saved, idx, calibration, basis, evaluator if offset == 0 else None)
            save_batch(vector_file, vs, info.jet_id.to_numpy()[idx], offset, n, batch)
            result.to_csv(tables_path, mode="a" if offset else "w", header=offset == 0, index=False)
            match.to_csv(match_path, mode="a" if offset else "w", header=offset == 0, index=False)
            times.append({"batch_start": offset, **timing})
            for name, values in verified.items():
                record = checks.setdefault(name, {})
                for key, value in values.items():
                    record[key] = max(record.get(key, 0), value)
            if offset % (40 * batch) == 0 or offset + len(idx) == n:
                print(f"Stage 4: {offset + len(idx)}/{n} analysis jets", flush=True)
    assert weight_hash(model) == before
    tables_path.replace(OUT / "per_jet.csv")
    match_path.replace(OUT / "mechanism_and_matching.csv")
    vectors_path.replace(OUT / "representations.h5")
    with (OUT / "timing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(times[0]))
        writer.writeheader()
        writer.writerows(times)
    dump("analysis_checks.json", {
        "n": n, "conditions": len(vs), "condition_names": list(vs), "status": "PASS",
        "e_p_u_max_abs": checks, "batch": batch, "torch_threads": torch.get_num_threads(),
        "elapsed_s": perf_counter() - t0, "process_cpu_s": process_time() - c0,
        "memory": memory_mib(), "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "model_state_sha256_before_and_after": before,
        "plan_sha256": PLAN_SHA256,
    })


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "smoke", "analyze"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    assert args.batch > 0 and args.threads > 0
    lock_plan()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    assert torch.version.cuda is None
    data, info, order, saved = read_inputs()
    model, config = load_model()
    dump("model.json", config)
    if args.phase == "calibrate":
        calibrate(model, data, info, saved, args.batch)
    else:
        analysis(model, data, info, order, saved, args.batch, args.phase == "smoke")


if __name__ == "__main__":
    main()


