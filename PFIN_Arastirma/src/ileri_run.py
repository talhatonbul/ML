"""Stage 7: frozen-threshold, fixed-basis interventions on new jets."""

import time

import h5py
import numpy as np
import pandas as pd
import torch

import core
from core import assert_edl, compute_inputs, edl, equivalence, evaluator_parts, load_model, observe
from ileri_data import A6, A7, A8, OLD, PLAN, check_plan, get, put, sha256, stamp
from interventions import check_source_mask, run_interventions
from run_pilot import memory_mib
from stage4_run import energy_masks, weight_hash

SUBSPACE_SEEDS = (101, 202, 303, 404)
DIRECTION_SEEDS = (501, 502, 503, 504)
EDGE_EXTRA_SEEDS = (133, 271)


def edge_controls(model, shared, ids, seed):
    r, s = model.Rr.argmax(0).numpy(), model.Rs.argmax(0).numpy()
    valid = shared.valid_edges.numpy()
    ok = shared.mask[:, 0].bool().numpy()
    edges_many = np.zeros_like(valid)
    nodes = np.zeros_like(ok)
    for i, jet in enumerate(ids):
        rng = np.random.default_rng([seed, int(jet)])
        available = np.flatnonzero(valid[i])
        count = int(ok[i].sum()) * 2 - 3
        edges_many[i, rng.choice(available, size=count, replace=False)] = True
        allowed = np.flatnonzero(ok[i])[2:]
        if len(allowed) >= 2:
            nodes[i, rng.choice(allowed, size=2, replace=False)] = True
    neighbors = (nodes[:, r] | nodes[:, s]) & valid
    assert np.all(edges_many.sum(1) == ok.sum(1)*2-3)
    assert np.all(neighbors.sum(1) == np.where(ok.sum(1) >= 4, ok.sum(1)*2-3, 0))
    return torch.from_numpy(edges_many), torch.from_numpy(neighbors)


def fixed_controls(basis):
    planes = {}
    for seed in SUBSPACE_SEEDS:
        Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((len(basis), 4)))
        np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-12)
        planes[seed] = torch.from_numpy(Q.astype("float32"))
    np.savez(A7 / "fixed_random_planes.npz", **{f"seed_{k}": v.numpy() for k, v in planes.items()})
    return planes


def project_norm(vector, goal):
    den = vector.norm(dim=1)
    assert (den > 0).all()
    return vector * (goal / den)[:, None]


def random_conditions(lost, ids, basis, planes, target):
    variants = {}
    for seed, Q in planes.items():
        d = (lost @ Q) @ Q.T
        variants[f"plane_raw_{seed}"] = d
        variants[f"plane_norm_{seed}"] = project_norm(d, target)
    for seed in DIRECTION_SEEDS:
        noise = np.asarray([np.random.default_rng([seed, int(jet)]).standard_normal(len(basis)) for jet in ids])
        raw = torch.from_numpy(noise.astype("float32"))
        d = raw - (raw @ basis) @ basis.T
        torch.testing.assert_close(d @ basis, torch.zeros(len(ids), 4), atol=2e-6, rtol=0)
        variants[f"direction_norm_{seed}"] = project_norm(d, target)
    for name, val in variants.items():
        if "_norm_" in name:
            torch.testing.assert_close(val.norm(dim=1), target, atol=2e-5, rtol=1e-5)
    return variants


def representations(model, traces, ids, basis, planes):
    maps = {name: (t.phi.sum(-1), t.phi_i2.sum(-1)) for name, t in traces.items()}
    p0, i0 = maps["B0"]
    p, i = maps["E2"]
    assert torch.equal(p, p0)
    lost = i0 - i
    coords = lost @ basis
    projection = coords @ basis.T
    complement = lost - projection
    maps.update({
        "R_E2_subspace": (p, i + projection), "R_E2_complement": (p, i + complement),
        "R_E2_sum": (p, i0), "R_P_sum": (maps["P"][0], i0), "R_D_sum": (p0, maps["D"][1]),
    })
    variants = random_conditions(lost, ids, basis, planes, projection.norm(dim=1))
    maps.update({name: (p, i + delta) for name, delta in variants.items()})
    for name in ("R_E2_sum", "R_P_sum", "R_D_sum"):
        assert torch.equal(maps[name][0] + maps[name][1], traces["B0"].latent)
    return maps, coords, lost.norm(dim=1), projection.norm(dim=1), variants



def evidence_terms(e, e0, p, u, p0, u0):
    values = e.numpy().astype("float64")
    alpha, base = values + 1, e0.numpy().astype("float64") + 1
    strength, old = alpha.sum(1), base.sum(1)
    denom = strength * old
    top = (alpha[:, 1]-base[:, 1]) * (alpha[:, 0]+base[:, 0]) / (2*denom)
    qcd = -(alpha[:, 0]-base[:, 0]) * (alpha[:, 1]+base[:, 1]) / (2*denom)
    du = -2 * (strength-old) / denom
    eps64 = np.finfo("float64").eps
    np.testing.assert_allclose(top+qcd, alpha[:, 1]/strength-base[:, 1]/old, atol=8*eps64, rtol=0)
    np.testing.assert_allclose(du, 2/strength-2/old, atol=8*eps64, rtol=0)
    # Two float32 EDL values involve sums and division before subtraction.
    # Audit their roundoff separately from the double precision identity.
    bound = 4*np.finfo("float32").eps
    np.testing.assert_allclose(top+qcd, (p[:, 1]-p0[:, 1]).numpy(), atol=bound, rtol=0)
    np.testing.assert_allclose(du, (u-u0).numpy(), atol=bound, rtol=0)
    return {"e_QCD": values[:, 0], "e_top": values[:, 1], "alpha_QCD": alpha[:, 0],
            "alpha_top": alpha[:, 1], "S": strength, "delta_S": strength-old,
            "delta_p_top_via_e_top": top, "delta_p_top_via_e_QCD": qcd}

def tabulate(model, traces, masks, maps, variants, meta, threshold):
    b = traces["B0"]
    e0 = b.evidence
    bphi, bi = maps["B0"]
    p0, u0 = edl(e0)
    table, actual = [], {}
    for name, (phi, inter) in maps.items():
        delta = (phi + inter) - b.latent
        e = traces[name].evidence if name in traces else model.fc(phi + inter)
        if name in traces:
            assert torch.equal(phi + inter, traces[name].latent)
        if name in ("R_E2_sum", "R_P_sum", "R_D_sum", "R_full", "R_E1_full", "padding"):
            assert torch.equal(e, e0)
        p, u = edl(e)
        assert_edl(e, p, u)
        pathways = evidence_terms(e, e0, p, u, p0, u0)
        if name in masks:
            dropped = masks[name].sum(1).numpy() if name != "padding" else np.zeros(len(e), dtype=int)
        else:
            parent = "D" if name == "R_D_sum" else "P" if name == "R_P_sum" else "E2"
            dropped = masks[parent].sum(1).numpy()
        patch_l2 = variants[name].norm(dim=1).numpy() if name in variants else np.zeros(len(e))
        table.append(pd.DataFrame({
            "jet_id": meta.jet_id, "label": meta.label, "condition": name, **pathways,
            "p_top": p[:, 1].numpy(), "u": u.numpy(), "accept": p[:, 1].numpy() > threshold,
            "delta_p_top": (p[:, 1]-p0[:, 1]).numpy(), "delta_u": (u-u0).numpy(),
            "delta_e_top": (e[:, 1]-e0[:, 1]).numpy(), "delta_e_QCD": (e[:, 0]-e0[:, 0]).numpy(),
            "phi_delta_l2": (phi-bphi).norm(dim=1).numpy(),
            "interaction_delta_l2": (inter-bi).norm(dim=1).numpy(),
            "latent_delta_l2": delta.norm(dim=1).numpy(), "disabled_valid_edges": dropped,
            "added_patch_l2": patch_l2,
        }))
        actual[name] = (e, p[:, 1], u)
    return pd.concat(table, ignore_index=True), actual


def example(model, meta, i, x, aug, traces, masks, maps, actual, basis):
    j = int(meta.jet_id.iloc[i])
    r = {}
    for name in ("B0", "E1", "E2", "E3", "P", "D", "R_E2_subspace", "R_E2_sum"):
        phi, inter = maps[name]
        e, p, u = actual[name]
        alpha = e[i] + 1
        z = phi[i] + inter[i]
        parent = traces.get(name, traces["E2"])
        edges = masks.get(name, masks["E2"])
        r[name] = {
            "disabled_valid_edges": int(edges[i].sum()),
            "phi_sum_l2": float(phi[i].norm()), "interaction_sum_l2": float(inter[i].norm()),
            "latent_l2": float(z.norm()), "latent_delta_L2": float((z-traces["B0"].latent[i]).norm()),
            "z_first6": z[:6].tolist(), "AB_edge_embedding_L2": float(parent.edges[i, 0].norm()),
            "A_B_neighborhood_L2": parent.neighborhood[i, :, :2].norm(dim=0).tolist(),
            "e_QCD": float(e[i, 0]), "e_top": float(e[i, 1]), "S": float(alpha.sum()),
            "p_top": float(p[i]), "u": float(u[i]), "accept": bool(p[i] > get(OLD / "calibration.json")["threshold"]),
        }
    item = meta.iloc[i].to_dict()
    item.update({"jet_id": j, "original_normalization": float(aug[i, 6]),
                 "normalized_A_B": x[i, :2].tolist(),
                 "E2_lost_coordinates": ((maps["B0"][1][i]-maps["E2"][1][i]) @ basis).tolist(),
                 "conditions": r})
    put(A7 / "representative_jet.json", item)


@torch.inference_mode()
def main():
    check_plan()
    audit = get(A6 / "audit.json")
    assert audit["status"] == "PASS"
    sample = get(A7 / "sample_identity.json")
    assert sha256(A8 / "frozen_physics.json") == sample["physics_lock_sha256"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.version.cuda is None
    model, _ = load_model()
    cal = get(OLD / "calibration.json")
    original_state = weight_hash(model)
    assert original_state == cal["frozen_model_state_sha256"]
    assert sha256(OLD / "calibration_basis.npy") == cal["basis_sha256"]
    basis = torch.from_numpy(np.load(OLD / "calibration_basis.npy", allow_pickle=False).astype("float32"))
    planes = fixed_controls(basis)
    dataset_cls, _ = core.original_modules()
    ds = dataset_cls(A7 / "processed_inputs.h5")
    meta = pd.read_csv(A7 / "jets.csv")
    ids = meta.jet_id.to_numpy()
    assert len(ids) == 10000 and len(ds) == len(meta)
    target = sample["representative_top_ID"]
    evaluator = evaluator_parts()
    frames = A7 / "per_jet.csv.part"
    internal = A7 / "coordinates.csv.part"
    t0, cpu = time.perf_counter(), time.process_time()
    peak_error = {"e_max_abs": 0, "p_max_abs": 0, "u_max_abs": 0}
    source_mask = []
    timing = []
    labels = None
    saved_names = ("B0", "E1", "E2", "E3", "P", "D", "R_E2_subspace", "R_E2_complement", "R_full")
    with h5py.File(A7 / "latent.h5.part", "w") as h5:
        h5["jet_id"] = ids
        for key in saved_names:
            group = h5.create_group(key)
            for value in ("phi_sum", "interaction_sum", "z"):
                group.create_dataset(value, shape=(len(ids), 64), dtype="f4", chunks=(32, 64), compression="lzf")
        for offset in range(0, len(ids), 16):
            t = time.perf_counter()
            end = min(offset+16, len(ids))
            x, m, a, y = ds[offset:end]
            batch = meta.iloc[offset:end].reset_index(drop=True)
            assert np.array_equal(y.argmax(1).numpy(), batch.label)
            first = torch.tensor([[0, 1]]).expand(len(x), -1)
            energy = torch.from_numpy(batch[["energy_A", "energy_B"]].to_numpy(copy=True))
            shared = compute_inputs(model, x, a, m)
            trace, masks, _ = run_interventions(model, shared, first, energy, ids[offset:end])
            eq = equivalence(trace["B0"].evidence, model(x, a, m))
            peak_error = {k: max(peak_error[k], val) for k, val in eq.items()}
            if offset < 64:
                source_mask.append(check_source_mask(model, evaluator, shared, x, a, m, y, first, trace))
            en_nodes, en_single, en_neighbors = energy_masks(model, shared, energy)
            additions = [
                ("E2_energy", en_neighbors & ~en_single, None),
                ("P_energy", en_neighbors, en_nodes),
            ]
            for seed in EDGE_EXTRA_SEEDS:
                many, near = edge_controls(model, shared, ids[offset:end], seed)
                additions += [(f"random_many_{seed}", many, None), (f"random_neighbors_{seed}", near, None)]
            for name, kill, nodes in additions:
                trace[name] = observe(model, shared, remove_edges=kill, remove_endpoints=nodes)
                masks[name] = kill
                assert torch.equal(trace[name].phi, trace["B0"].phi)
            same = ~torch.from_numpy(batch.energy_pair_differs.to_numpy(copy=True))
            for name in ("E1", "E2", "E3", "P"):
                assert torch.equal(trace[name].evidence[same], trace[name+"_energy"].evidence[same])
            if offset == 0:
                print("Stage 7 first batch passed forward, mask, padding and restore checks.", flush=True)
            maps, coords, lost, proj, variants = representations(model, trace, ids[offset:end], basis, planes)
            table, actual = tabulate(model, trace, masks, maps, variants, batch, cal["threshold"])
            table.to_csv(frames, mode="a" if offset else "w", header=not offset, index=False)
            pd.DataFrame({"jet_id": batch.jet_id, "lost_L2": lost.numpy(),
                          "projected_L2": proj.numpy(),
                          **{f"axis{k+1}": coords[:, k].numpy() for k in range(4)}}).to_csv(
                              internal, mode="a" if offset else "w", header=not offset, index=False)
            for name in saved_names:
                phi, inter = maps[name]
                for key, val in (("phi_sum", phi), ("interaction_sum", inter), ("z", phi + inter)):
                    h5[name][key][offset:end] = val.numpy()
            if target in ids[offset:end]:
                i = int(np.flatnonzero(ids[offset:end] == target)[0])
                example(model, batch, i, x, a, trace, masks, maps, actual, basis)
            labels = list(maps)
            timing.append({"start": offset, "n": len(x), "wall_s": time.perf_counter()-t, **memory_mib()})
            if offset % 640 == 0 or end == len(ids):
                print(f"{end}/{len(ids)}; working-set peak {timing[-1]['peak_rss_mib']:.0f} MiB", flush=True)
    assert weight_hash(model) == original_state
    assert (A7 / "representative_jet.json").is_file()
    frames.replace(A7 / "per_jet.csv")
    internal.replace(A7 / "coordinates.csv")
    (A7 / "latent.h5.part").replace(A7 / "latent.h5")
    pd.DataFrame(timing).to_csv(A7 / "timing.csv", index=False)
    put(A7 / "run.json", {"status": "PASS", "utc": stamp(), "plan_sha256": PLAN, "n": len(ids),
                          "conditions": labels, "n_conditions": len(labels), "wall_s": time.perf_counter()-t0,
                          "cpu_s": time.process_time()-cpu, "memory": memory_mib(),
                          "nominal_max_abs": peak_error, "open_eval_first64": source_mask,
                          "threshold": cal["threshold"], "fixed_basis_sha256": cal["basis_sha256"],
                          "model_state_sha256": original_state, "full_restore_exact": True,
                          "padding_jets": int((meta.n60 < 60).sum())})


if __name__ == "__main__":
    main()

