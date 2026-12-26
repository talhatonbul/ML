"""Local reference rows, integrity helpers, and independent physical observables."""

import argparse
import hashlib
import json
import pickletools
from datetime import datetime, timezone

import h5py
import hdf5plugin  # register Blosc
import numpy as np
import pandas as pd

import core
from fetch_data import COLUMNS, LABELS, ROOT, TestRanges
from stage4_data import FULL_COLUMNS, N_TEST, sha256

BASE = ROOT / "results" / "ileri"
A6, A7, A8, A9 = (BASE / f"stage{i}" for i in range(6, 10))
OLD = ROOT / "results" / "stage4"
PLAN = "49df66f37ae25bb2ef5a518f8e645b5ffc5a1fb58a74adbb33de4a2719058aab"
SEED = 20270118
PHYS_CONTROLS = ["mass200", "pt200", "n200", "share_A60", "share_B60"]
PHYS_PAIR = ["AB_dr", "AB_kt", "AB_mass", "AB_z"]


def put(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def check_plan():
    lock = get(BASE / "plan_lock.json")
    assert lock["before_new_experiment"] and lock["sha256"] == sha256(BASE / "PLAN.md") == PLAN


def previous_ids():
    a = pd.read_csv(ROOT / "results" / "sample_index.csv")
    b = pd.read_csv(OLD / "sample_index.csv")
    assert a.jet_id.is_unique and b.jet_id.is_unique and not set(a.jet_id) & set(b.jet_id)
    return a, b


def windows():
    a, b = previous_ids()
    used = np.zeros(N_TEST, dtype=np.int8)
    used[np.r_[a.jet_id.to_numpy(), b.jet_id.to_numpy()]] = 1
    w = 880
    chosen = []
    for i in range(16):
        target = int((i + .5) * N_TEST / 16) - w // 2
        prefix = np.r_[0, np.cumsum(used)]
        free = np.flatnonzero(prefix[w:] - prefix[:-w] == 0)
        s = int(free[np.argmin(np.abs(free - target))])
        chosen.append((s, w))
        used[s:s+w] = 1
    return chosen


class NewRanges(TestRanges):
    def __init__(self):
        super().__init__("hdf5")
        self.cache = A7 / "ranges"
        self.cache.mkdir(exist_ok=True)


def fetch():
    parts = []
    with NewRanges() as remote, h5py.File(remote, "r") as h5:
        tab = h5["table/table"]
        assert tab.shape == (N_TEST,)
        fields = {}
        for fld in ("values_block_0", "values_block_1"):
            ops = pickletools.genops(bytes(tab.attrs[f"{fld}_kind"]))
            fields[fld] = {name: i for i, name in enumerate(arg for op, arg, _ in ops if op.name == "STRING")}
        for i, (start, size) in enumerate(windows()):
            rows = tab[start:start+size]
            frame = {key: np.ascontiguousarray(rows[fld][:, fields[fld][key]])
                     for fld, names in (("values_block_0", FULL_COLUMNS), ("values_block_1", LABELS))
                     for key in names}
            frame.update(jet_id=np.arange(start, start+size), hdf_index=rows["index"], window=i)
            parts.append(pd.DataFrame(frame))
            print(f"{i+1}/16 [{start}, {start+size})", flush=True)
        put(A7 / "ranges.json", {"url": remote.url, "source_version": "Zenodo TopData v0",
                                  "remote_size": remote.size, "windows": windows(),
                                  "bytes_read": sum(x["bytes"] for x in remote.ranges.values()),
                                  "ranges": list(remote.ranges.values())})
    f = pd.concat(parts, ignore_index=True)
    p = A7 / "reference_windows.parquet"
    f.to_parquet(p, index=False)
    put(A7 / "raw_identity.json", {"path": p.name, "rows": len(f), "sha256": sha256(p)})


def model_hashes(frame):
    ary = np.array(frame[COLUMNS], dtype="<f4", order="C", copy=True)
    assert np.isfinite(ary).all()
    ary[ary == 0] = 0
    return np.asarray([hashlib.sha256(row.tobytes()).hexdigest() for row in ary])


def old_momenta():
    a = pd.read_parquet(ROOT / "data" / "test_pilot_raw.parquet", columns=COLUMNS + LABELS + ["jet_id"])
    b = pd.read_parquet(OLD / "reference_windows.parquet", columns=COLUMNS + LABELS + ["jet_id"])
    return a, b


def physical(frame):
    data = frame[FULL_COLUMNS].to_numpy(dtype="float64").reshape(-1, 4, 200)
    e, px, py, pz = data.transpose(1, 0, 2)
    pt = np.sqrt(px**2 + py**2)
    assert np.isfinite(data).all() and (e >= 0).all()
    assert (pt[:, :-1] + 1e-5 >= pt[:, 1:]).all()
    assert ((data != 0).any(axis=1) == (e > 0)).all()
    first_two = np.argsort(-(e[:, :60]), axis=1, kind="stable")[:, :2]
    record = {"jet_id": frame.jet_id, "label": frame.is_signal_new,
              "energy_A": first_two[:, 0], "energy_B": first_two[:, 1],
              "energy_pair_differs": (np.sort(first_two, axis=1) != [0, 1]).any(axis=1)}
    for take in (60, 200):
        es, xs, ys, zs = data[:, :, :take].sum(axis=2).T
        scal = pt[:, :take].sum(axis=1)
        record.update({f"mass{take}": np.sqrt(np.maximum(es**2-xs**2-ys**2-zs**2, 0)),
                       f"pt{take}": np.sqrt(xs**2+ys**2), f"n{take}": (e[:, :take] > 0).sum(axis=1),
                       f"share_A{take}": pt[:, 0]/scal, f"share_B{take}": pt[:, 1]/scal})
    pta, ptb = pt[:, :2].T
    assert (ptb > 0).all()
    eta = np.arcsinh(pz[:, :2] / pt[:, :2])
    phi = np.arctan2(py[:, :2], px[:, :2])
    dphi = phi[:, 0] - phi[:, 1]
    dr = np.sqrt((eta[:, 0]-eta[:, 1])**2 + np.arctan2(np.sin(dphi), np.cos(dphi))**2)
    ep, xp, yp, zp = data[:, :, :2].sum(axis=2).T
    record.update({"AB_dr": dr, "AB_kt": ptb*dr, "AB_z": ptb/(pta+ptb),
                   "AB_mass": np.sqrt(np.maximum(ep**2-xp**2-yp**2-zp**2, 0)),
                   "A_pt": pta, "B_pt": ptb, "A_E": e[:, 0], "B_E": e[:, 1]})
    return pd.DataFrame(record)


def get_old_calibration():
    ids = pd.read_csv(OLD / "calibration_scores.csv").jet_id
    raw = pd.read_parquet(OLD / "reference_windows.parquet").set_index("jet_id", drop=False).loc[ids]
    return raw.reset_index(drop=True)


def configure_physics():
    raw = get_old_calibration()
    m = physical(raw)
    old = pd.read_csv(OLD / "jets.csv").set_index("jet_id").loc[m.jet_id]
    for key, former in (("mass200", "jet_mass"), ("pt200", "jet_pt"), ("n200", "n200"),
                        *((k, k) for k in PHYS_PAIR)):
        np.testing.assert_allclose(m[key], old[former], atol=1e-9, rtol=1e-9)
    independent = m[PHYS_CONTROLS + PHYS_PAIR]
    fit = {"ids_sha256": hashlib.sha256(np.asarray(m.jet_id, dtype="<i8").tobytes()).hexdigest(),
           "n": len(m), "median": independent.median().to_dict(),
           "iqr": (independent.quantile(.75) - independent.quantile(.25)).to_dict(),
           "tertiles": {name: np.quantile(val, [1/3, 2/3]).tolist() for name, val in independent.items()},
           "plan_sha256": PLAN, "utc": stamp(), "fitted_on": "Stage 4 calibration only"}
    assert min(fit["iqr"].values()) > 0
    path = A8 / "frozen_physics.json"
    if path.exists():
        previous = get(path)
        for key in fit:
            if key != "utc":
                assert fit[key] == previous[key]
    else:
        put(path, fit)
    m.to_csv(A8 / "calibration_physical.csv", index=False)
    return fit


def prepare(per_class):
    fit = configure_physics()
    raw = pd.read_parquet(A7 / "reference_windows.parquet")
    a, b = old_momenta()
    assert raw.jet_id.is_unique and not set(raw.jet_id) & (set(a.jet_id) | set(b.jet_id))
    assert set(raw.ttv) == {1}
    a_hash, b_hash, hashes = (model_hashes(f) for f in (a, b, raw))
    previous = set(a_hash) | set(b_hash)
    dup = pd.Series(hashes).duplicated(keep=False).to_numpy()
    prior = np.isin(hashes, list(previous))
    rng = np.random.default_rng(SEED)
    fold = np.where(dup | prior, "duplicate_excluded", "reserve")
    for label in (0, 1):
        pool = np.flatnonzero((raw.is_signal_new == label) & ~(dup | prior))
        assert len(pool) >= per_class
        fold[rng.permutation(pool)[:per_class]] = "analysis"
    index = raw[["jet_id", "window", "ttv", "is_signal_new"]].assign(sha256_60=hashes, split=fold)
    index.to_csv(A7 / "sample_index.csv", index=False)
    cleaned = raw.loc[fold == "analysis"].reset_index(drop=True)
    assert len(cleaned) == 2 * per_class
    chosen = model_hashes(cleaned)
    assert len(set(chosen)) == len(chosen) and not (set(chosen) & previous)
    raw_model, pre = A7 / "model_inputs.parquet", A7 / "processed_inputs.h5"
    cleaned[COLUMNS + LABELS + ["jet_id", "hdf_index"]].to_parquet(raw_model, index=False)
    old_paths = core.RAW, core.PROCESSED
    try:
        core.RAW, core.PROCESSED = raw_model, pre
        core.prepare_data()
        ds, _, order = core.inputs()
    finally:
        core.RAW, core.PROCESSED = old_paths
    m = physical(cleaned)
    assert np.array_equal(ds.masks[:, 0].sum(1).numpy(), m.n60)
    assert np.array_equal(order["energy_ab"], m[["energy_A", "energy_B"]].to_numpy())
    m.assign(window=cleaned.window).to_csv(A7 / "jets.csv", index=False)
    params = PHYS_CONTROLS + ["AB_dr"]
    tops = m[m.label == 1].copy()
    dist = np.square((tops[params] - pd.Series(fit["median"])[params]) /
                     pd.Series(fit["iqr"])[params]).sum(axis=1)
    representative = int(tops.iloc[np.argmin(dist.to_numpy())].jet_id)
    put(A7 / "sample_identity.json", {
        "n": len(cleaned), "per_class": per_class, "seed": SEED, "reserve_pool": len(raw),
        "excluded_duplicate_rows": int((dup | prior).sum()), "overlap_prior_ID": 0,
        "overlap_prior_60_sha256": 0, "prior_pilot_pool": len(a), "prior_stage4_pool": len(b),
        "representative_top_ID": representative, "model_inputs_sha256": sha256(raw_model),
        "processed_inputs_sha256": sha256(pre), "physics_lock_sha256": sha256(A8 / "frozen_physics.json"),
    })
    print(f"prepared {len(cleaned)} disjoint jets; representative ID {representative}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fetch", "prepare"))
    args = parser.parse_args()
    check_plan()
    if args.phase == "fetch":
        fetch()
    else:
        prepare(5000)


if __name__ == "__main__":
    main()

