"""Run staged, balanced local EDL-PFIN feasibility checks."""

import argparse
import ctypes
import json
import os
import platform
from time import perf_counter, process_time

import numpy as np
import pandas as pd
import torch

from core import (PROCESSED, PROB_ATOL, EVIDENCE_ATOL, EVIDENCE_RTOL, ROOT, assert_edl,
                  compute_inputs, edl, equivalence, evaluator_parts, inputs, load_model,
                  prepare_data)
from interventions import SEED, check_source_mask, run_interventions

RESULTS = ROOT / "results"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def memory_mib():
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (k, ctypes.c_size_t) for k in ("peak_rss", "rss", "peak_paged", "paged",
                                           "peak_nonpaged", "nonpaged", "pagefile",
                                           "peak_pagefile", "private_bytes")
        ]

    get = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
    get.restype = ctypes.c_int
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    stats = Counters()
    stats.size = ctypes.sizeof(stats)
    if not get(kernel.GetCurrentProcess(), ctypes.byref(stats), stats.size):
        raise ctypes.WinError(ctypes.get_last_error())
    return {k + "_mib": getattr(stats, k) / 2**20 for k in ("rss", "peak_rss", "private_bytes")}


def make_samples(raw):
    rng = np.random.default_rng(SEED)
    pool = {}
    for cls in (0, 1):
        positions = np.flatnonzero(raw.is_signal_new.to_numpy() == cls)
        pool[cls] = rng.permutation(positions)
    samples = {}
    for name, start, end in (("smoke", 0, 4), ("small", 0, 150), ("pilot", 0, 500),
                             ("baseline", 500, 2000)):
        selected = np.stack([pool[0][start:end], pool[1][start:end]], axis=1).reshape(-1)
        assert len(np.unique(selected)) == len(selected) == 2 * (end - start)
        samples[name] = selected
    assert not set(samples["baseline"]) & set(samples["pilot"])
    index = raw.loc[:, ["jet_id", "hdf_index", "ttv", "is_signal_new"]].copy()
    for name, chosen in samples.items():
        index[name] = False
        index.loc[chosen, name] = True
    index.to_csv(RESULTS / "sample_index.csv", index=False)
    return samples


def snapshot(shared, outputs, jet_ids):
    tensors = {
        "particle_inputs": shared.particle_features.transpose(1, 2),
        "aug": shared.aug, "input_mask": shared.mask, "phi": shared.phi,
        "pair_features": shared.pair_features, "phi_i_raw": shared.raw_edges,
        "valid_edge_mask": shared.valid_edges,
    }
    for name in ("B0", "E1", "E3", "P", "D", "R_full"):
        out = outputs[name]
        tensors.update({f"{name}.{key}": val for key, val in vars(out).items() if key != "phi"})
    record = {}
    full = {}
    for key, val in tensors.items():
        row = val[0].flatten()
        record[key] = {"batch_shape": list(val.shape), "dtype": str(val.dtype),
                       "first_jet_first_eight": row[:8].tolist()}
        full[key] = val[:2].numpy()
    # First two jets are the first QCD/top pair in the deterministic sample.
    full["jet_id"] = np.asarray(jet_ids[:2])
    np.savez_compressed(RESULTS / "tensor_examples.npz", **full)
    dump(RESULTS / "tensor_shapes.json", {"jet_ids": jet_ids[:2].tolist(), "values": record})


def output_columns(e, p, u):
    return {
        "e_QCD": e[:, 0].numpy(), "e_top": e[:, 1].numpy(),
        "p_QCD": p[:, 0].numpy(), "p_top": p[:, 1].numpy(), "u": u.numpy(),
    }


def row_info(raw, order, indices, mask):
    source, pt, energy = (order[name][indices] for name in ("source_ab", "pt_ab", "energy_ab"))
    n = mask[:, 0].sum(1).numpy().astype(int)
    return {
        "jet_id": raw.jet_id.to_numpy()[indices],
        "hdf_index": raw.hdf_index.to_numpy()[indices],
        "label": raw.is_signal_new.to_numpy()[indices],
        "particles": n, "valid_edges": n * (n - 1) // 2,
        "A": source[:, 0], "B": source[:, 1], "pt_A": pt[:, 0], "pt_B": pt[:, 1],
        "energy_A": energy[:, 0], "energy_B": energy[:, 1],
        "pt_sorted": order["pt_sorted"][indices], "energy_sorted": order["energy_sorted"][indices],
    }


def max_update(dest, key, values):
    previous = dest.setdefault(key, {})
    for field, value in values.items():
        previous[field] = max(previous.get(field, 0), value)


def benchmark_row(stage, batch_no, n, condition, wall, cpu):
    return {"stage": stage, "batch": batch_no, "n": n, "condition": condition,
            "wall_s": wall, "cpu_s": cpu, **memory_mib()}


@torch.inference_mode()
def run(args):
    from sklearn.metrics import roc_auc_score

    launched = perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    prepare_t = perf_counter()
    if args.stage == "smoke" or not PROCESSED.exists():
        prepare_data()
    data, raw, order = inputs()
    load_data_s = perf_counter() - prepare_t
    selected = make_samples(raw)[args.stage]
    model, model_info = load_model()
    assert torch.version.cuda is None
    eval_code = evaluator_parts()
    timings, nominal, long_rows, maxima = [], [], [], {}
    started = perf_counter()
    for batch_no, offset in enumerate(range(0, len(selected), args.batch)):
        indices = selected[offset:offset + args.batch]
        x, mask, aug, y = data[indices]
        info = row_info(raw, order, indices, mask)
        wall, cpu = perf_counter(), process_time()
        e = model(x, aug, mask)
        p, u = edl(e)
        timings.append(benchmark_row(args.stage, batch_no, len(x), "upstream_forward",
                                      perf_counter() - wall, process_time() - cpu))
        assert_edl(e, p, u)
        nominal.append(pd.DataFrame({**info, **output_columns(e, p, u)}))
        if args.stage != "pilot":
            continue
        wall, cpu = perf_counter(), process_time()
        shared = compute_inputs(model, x, aug, mask)
        timings.append(benchmark_row(args.stage, batch_no, len(x), "shared_Phi_and_PhiI",
                                      perf_counter() - wall, process_time() - cpu))
        assert all(torch.isfinite(t).all() for t in vars(shared).values())
        ab = torch.from_numpy(order["source_ab"][indices])
        energy_ab = torch.from_numpy(order["energy_ab"][indices])
        outputs, masks, elapsed = run_interventions(model, shared, ab, energy_ab, info["jet_id"])
        for name, moments in elapsed.items():
            timings.append(benchmark_row(args.stage, batch_no, len(x), name, *moments))
        base = outputs["B0"]
        max_update(maxima, "decomposed_vs_upstream", equivalence(base.evidence, e))
        for name, value in check_source_mask(model, eval_code, shared, x, aug, mask, y, ab, outputs).items():
            max_update(maxima, f"EvalTools_CPU_{name}", value)
        for name in ("R_full", "R_E1_full", "padding"):
            max_update(maxima, f"{name}_vs_B0", equivalence(outputs[name].evidence, base.evidence))
        if batch_no == 0:
            snapshot(shared, outputs, info["jet_id"])
        for name, out in outputs.items():
            pp, uu = edl(out.evidence)
            assert_edl(out.evidence, pp, uu)
            current = output_columns(out.evidence, pp, uu)
            base_columns = output_columns(e, p, u)
            delta = {"delta_" + key: cur - base_columns[key] for key, cur in current.items()}
            norms = {"delta_latent_l2": (out.latent - base.latent).norm(dim=1).numpy(),
                     "delta_phi_sum_l2": (out.phi.sum(-1) - base.phi.sum(-1)).norm(dim=1).numpy(),
                     "delta_phi_i2_sum_l2": (out.phi_i2.sum(-1) - base.phi_i2.sum(-1)).norm(dim=1).numpy(),
                     "delta_neighborhood_l2": (out.neighborhood - base.neighborhood).flatten(1).norm(dim=1).numpy(),
                     "delta_f_logits_l2": (out.f_logits - base.f_logits).norm(dim=1).numpy()}
            silenced = masks[name]
            changed = (out.edges != base.edges).any(-1)
            nodes_changed = (out.phi_i2 != base.phi_i2).any(dim=1)
            long_rows.append(pd.DataFrame({
                **info, "condition": name, **current, **delta, **norms,
                "selected_edges": silenced.sum(1).numpy(),
                "disabled_valid_edges": (silenced & shared.valid_edges).sum(1).numpy(),
                "changed_valid_vectors": (changed & shared.valid_edges).sum(1).numpy(),
                "changed_phi_i2_nodes": nodes_changed.sum(1).numpy(),
                "changed_direct_phi_nodes": (out.phi != base.phi).any(dim=1).sum(1).numpy(),
            }))
        if (batch_no + 1) % 10 == 0:
            print(f"{args.stage}: {offset + len(x)}/{len(selected)} jets", flush=True)
    loop_s = perf_counter() - started
    nominal_frame = pd.concat(nominal, ignore_index=True)
    nominal_frame.to_csv(RESULTS / f"nominal_{args.stage}.csv", index=False)
    if long_rows:
        pd.concat(long_rows, ignore_index=True).to_csv(RESULTS / "pilot_per_jet.csv", index=False)
    pd.DataFrame(timings).to_csv(RESULTS / f"timing_{args.stage}.csv", index=False)
    auc = roc_auc_score(nominal_frame.label, nominal_frame.p_top)
    metrics = {
        "stage": args.stage, "n": len(selected), "auc": auc, "notebook_auc": .983832,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "python": platform.python_version(), "platform": platform.platform(),
        "logical_cores": os.cpu_count(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "threads": args.threads, "batch": args.batch, "seed": SEED,
        "data_preparation_and_loading_s": load_data_s, "run_loop_wall_s": loop_s,
        "end_to_end_wall_s": perf_counter() - launched,
        "memory": memory_mib(), "model": model_info, "equivalence_max_abs": maxima,
        "tolerances": {"evidence_atol": EVIDENCE_ATOL, "evidence_rtol": EVIDENCE_RTOL,
                       "p_and_u_atol": PROB_ATOL, "p_and_u_rtol": 0},
        "edl_invariants_passed": True,
        "input_order_full_raw_pool": {
            "n": len(raw), "ttv_values": sorted(map(int, raw.ttv.unique())),
            "pt_sorted": int(order["pt_sorted"].sum()), "energy_sorted": int(order["energy_sorted"].sum()),
            "source_pair_differs_from_pt": int(np.any(order["source_ab"] != order["pt_ab"], axis=1).sum()),
            "unordered_energy_pair_differs": int(np.any(
                np.sort(order["source_ab"], axis=1) != np.sort(order["energy_ab"], axis=1), axis=1).sum()),
        },
    }
    dump(RESULTS / f"metrics_{args.stage}.json", metrics)
    print({k: metrics[k] for k in ("stage", "n", "auc", "run_loop_wall_s", "memory", "equivalence_max_abs")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "small", "pilot", "baseline"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    assert min(args.batch, args.threads) > 0
    run(args)


if __name__ == "__main__":
    main()

