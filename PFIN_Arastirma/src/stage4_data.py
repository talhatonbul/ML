"""Read and prepare disjoint Stage 4 samples from the official test split."""

import argparse
import hashlib
import json
import pickletools
from datetime import datetime, timezone

import h5py
import hdf5plugin  # HDF5 Blosc registration
import numpy as np
import pandas as pd

import core
from fetch_data import COLUMNS, LABELS, ROOT, TestRanges

OUT = ROOT / "results" / "stage4"
SEED = 20270104
FULL_COLUMNS = [f"{axis}_{i}" for axis in ("E", "PX", "PY", "PZ") for i in range(200)]
PLAN_SHA256 = "5bd1a95b8e30fd1bccfa7900dcf1269575b8ef7df5821c4a5b8781f65fb3d1c1"
N_TEST = 404_000
N_WINDOWS = 20
WINDOW_ROWS = 1100
CAL_PER_CLASS = 2000
ANALYSIS_PER_CLASS = 6000
RAW_FULL = OUT / "reference_windows.parquet"
RAW_MODEL = OUT / "model_inputs.parquet"
PROCESSED = OUT / "processed_inputs.h5"
JET_INFO = OUT / "jets.csv"
FEATURES = ["jet_mass", "jet_pt", "n200", "AB_dr", "AB_kt", "AB_z", "AB_mass"]


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lock_plan():
    digest = sha256(OUT / "PLAN.md")
    assert digest == PLAN_SHA256
    path = OUT / "plan_lock.json"
    if path.exists():
        assert json.loads(path.read_text())["sha256"] == digest
    else:
        dump(path.name, {"sha256": digest, "recorded_utc": datetime.now(timezone.utc).isoformat(),
                         "before_new_model_outputs": True})


def prior_integrity():
    external = json.loads((ROOT / "logs" / "provenance.json").read_text())
    checked = {}
    for entry in external["files"]:
        rel = entry["path"]
        relevant = ("verified_git_blob" in entry or rel.startswith(("models/", "data/ranges/hdf5/"))
                    or rel in {"data/test_pilot_raw.parquet", "data/test_pilot_processed.h5"})
        if relevant:
            actual = sha256(ROOT / rel)
            assert actual == entry["sha256"] and (ROOT / rel).stat().st_size == entry["bytes"], rel
            checked[rel] = actual

    result = json.loads((ROOT / "results" / "verification.json").read_text())
    assert result["status"] == "PASS"
    assert result["distinct_pilot_jets"] == 1000 and result["pilot_rows"] == 19000
    assert result["tested_padding_jets"] == 727
    metrics = json.loads((ROOT / "results" / "metrics_pilot.json").read_text())
    assert metrics["edl_invariants_passed"]
    assert all(all(v == 0 for v in record.values()) for record in metrics["equivalence_max_abs"].values())
    frozen_paths = [p for p in (ROOT / "results").iterdir() if p.is_file()]
    frozen_paths.extend([ROOT / "README.md", ROOT / "PFIN_PILOT_RAPORU.md"])
    frozen_paths.extend(ROOT / "src" / name for name in (
        "core.py", "fetch_data.py", "interventions.py", "provenance.py", "run_pilot.py",
        "summarize.py", "verify_desy.py", "verify_results.py"))
    frozen_paths.extend(p for p in (ROOT / "logs").iterdir() if p.is_file())
    frozen = {p.relative_to(ROOT).as_posix(): sha256(p) for p in frozen_paths}
    existing = OUT / "pilot_integrity_before.json"
    if existing.exists():
        prior = json.loads(existing.read_text())
        assert prior["verified_pilot_files"] == frozen and prior["checked_inputs"] == checked
    else:
        dump(existing.name, {"checked_inputs": checked, "verified_pilot_files": frozen,
                             "pilot_equivalence": metrics["equivalence_max_abs"],
                             "pilot_verification": result})


class Stage4Ranges(TestRanges):
    def __init__(self):
        super().__init__("hdf5")
        self.cache = OUT / "ranges"
        self.cache.mkdir(parents=True, exist_ok=True)


def windows():
    starts = [int((i + 0.5) * N_TEST / N_WINDOWS) - WINDOW_ROWS // 2 for i in range(N_WINDOWS)]
    pilot = pd.read_csv(ROOT / "results" / "sample_index.csv")
    old = set(pilot.jet_id)
    assert len(old) == 5500
    for start in starts:
        assert not old.intersection(range(start, start + WINDOW_ROWS))
    assert len(set(starts)) == N_WINDOWS
    return starts


def fetch():
    parts = []
    range_info = {}
    with Stage4Ranges() as source:
        try:
            with h5py.File(source, "r") as file:
                table = file["table/table"]
                assert table.shape == (N_TEST,)
                names = {
                    field: [arg for op, arg, _ in pickletools.genops(bytes(table.attrs[f"{field}_kind"]))
                            if op.name == "STRING"]
                    for field in ("values_block_0", "values_block_1")
                }
                assert set(FULL_COLUMNS).issubset(names["values_block_0"])
                for window, start in enumerate(windows()):
                    rows = table[start:start + WINDOW_ROWS]
                    cols = {}
                    for field, columns in (("values_block_0", FULL_COLUMNS), ("values_block_1", LABELS)):
                        for name in columns:
                            cols[name] = np.ascontiguousarray(rows[field][:, names[field].index(name)])
                    cols["jet_id"] = np.arange(start, start + len(rows))
                    cols["hdf_index"] = rows["index"].copy()
                    cols["window"] = np.full(len(rows), window, dtype=np.int8)
                    parts.append(pd.DataFrame(cols))
                    print(f"Window {window + 1}/{N_WINDOWS}: original rows {start}:{start + len(rows)}",
                          flush=True)
        finally:
            range_info = {"source": source.url, "revision": "v0 (2018_03_27)", "total_rows": N_TEST,
                          "full_file_bytes": source.size, "published_md5": "13163479dee30a5fe546e4536cc3d04d",
                          "complete_file_digest_verified": False,
                          "http_range_bytes": sum(x["bytes"] for x in source.ranges.values()),
                          "ranges": sorted(source.ranges.values(), key=lambda x: x["start"])}
            dump("data_ranges.json", range_info)
    frame = pd.concat(parts, ignore_index=True)
    assert len(frame) == N_WINDOWS * WINDOW_ROWS and frame.jet_id.is_unique
    frame.to_parquet(RAW_FULL, index=False)
    dump("data_identity.json", {
        "range_bytes": range_info["http_range_bytes"], "source_url": range_info["source"],
        "data_sha256": sha256(RAW_FULL), "data_bytes": RAW_FULL.stat().st_size,
        "windows": [{"start": start, "rows": WINDOW_ROWS} for start in windows()],
        "pool_count": len(frame), "pool_classes": frame.is_signal_new.value_counts().to_dict(),
    })


def pt_eta_phi(components):
    _, px, py, pz = components
    pt = np.hypot(px, py)
    eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pt), where=pt > 0))
    return pt, eta, np.arctan2(py, px)


def pair_measures(components, r, s, saved_pt_sum):
    pt, eta, phi = pt_eta_phi(components)
    dphi = (phi[:, r] - phi[:, s] + np.pi) % (2 * np.pi) - np.pi
    dr = np.hypot(eta[:, r] - eta[:, s], dphi)
    ptmin = np.minimum(pt[:, r], pt[:, s])
    ptpair = pt[:, r] + pt[:, s]
    mass = invariant_mass(components[:, :, r] + components[:, :, s])
    z = np.divide(ptmin, ptpair, out=np.zeros_like(ptmin), where=ptpair > 0)
    return dr, ptmin * dr, z, mass, ptpair / saved_pt_sum[:, None]


def invariant_mass(components):
    energy, px, py, pz = components
    return np.sqrt(np.maximum(energy**2 - px**2 - py**2 - pz**2, 0))


def pair_columns(components, r, s, saved_pt_sum):
    dr, kt, z, mass, share = pair_measures(components, r, s, saved_pt_sum)
    return np.stack([np.log(share + 1e-5), np.log(dr + 1e-5), np.log(kt + 1e-5),
                     z, np.log(mass + 1e-5)], axis=-1)


def prepare(analysis_per_class):
    frame = pd.read_parquet(RAW_FULL)
    assert len(frame) == N_WINDOWS * WINDOW_ROWS and frame.jet_id.is_unique
    assert set(frame.ttv) == {1} and set(frame.is_signal_new) == {0, 1}
    pilot_momenta = pd.read_parquet(core.RAW, columns=COLUMNS)
    duplicate_pool = frame.duplicated(COLUMNS, keep=False).to_numpy()
    duplicate_or_seen = pd.concat([pilot_momenta, frame[COLUMNS]], ignore_index=True).duplicated().to_numpy()[len(pilot_momenta):]
    excluded = duplicate_pool | duplicate_or_seen
    rng = np.random.default_rng(SEED)
    assignments = np.full(len(frame), "reserve", dtype=object)
    assignments[excluded] = "duplicate_excluded"
    for label in (0, 1):
        group = rng.permutation(np.flatnonzero((frame.is_signal_new.to_numpy() == label) & ~excluded))
        assert len(group) >= CAL_PER_CLASS + analysis_per_class
        assignments[group[:CAL_PER_CLASS]] = "calibration"
        assignments[group[CAL_PER_CLASS:CAL_PER_CLASS + analysis_per_class]] = "analysis"
    selected = np.isin(assignments, ["calibration", "analysis"])
    picked = frame.loc[selected].reset_index(drop=True)
    fold = assignments[selected]
    pilot = pd.read_csv(ROOT / "results" / "sample_index.csv")
    assert not set(picked.jet_id) & set(pilot.jet_id)
    assert not picked.duplicated(FULL_COLUMNS).any()
    # Cross-check all provided pilot 60-slot values against the selected sample too.
    assert not pd.concat([pilot_momenta, picked[COLUMNS]], ignore_index=True).duplicated().any()
    picked[COLUMNS + LABELS + ["jet_id", "hdf_index"]].to_parquet(RAW_MODEL, index=False)
    frame[["jet_id", "hdf_index", "window", "ttv", "is_signal_new"]].assign(
        split=assignments).to_csv(OUT / "sample_index.csv", index=False)

    # The old modules write only to these new local destinations in the Stage 4 process.
    core.RAW, core.PROCESSED = RAW_MODEL, PROCESSED
    core.prepare_data()
    data, raw, order = core.inputs()
    assert np.array_equal(raw.jet_id, picked.jet_id)
    assert (order["source_ab"] == [0, 1]).all()
    assert order["pt_sorted"].all()
    array200 = picked[FULL_COLUMNS].to_numpy().reshape(len(picked), 4, 200).transpose(1, 0, 2).astype("float64")
    summed = array200.sum(axis=2)
    n200 = np.count_nonzero(array200[0], axis=1)
    n60 = data.masks[:, 0].sum(1).numpy().astype(int)
    assert (n200 >= n60).all()
    assert (n200 > 0).all()
    saved = array200[:, :, :60]
    saved_pt_sum = pt_eta_phi(saved)[0].sum(axis=1)
    dr, kt, z, mass, share = pair_measures(saved, np.array([0]), np.array([1]), saved_pt_sum)
    info = pd.DataFrame({
        "jet_id": raw.jet_id, "label": raw.is_signal_new, "hdf_index": raw.hdf_index,
        "window": picked.window, "split": fold, "n60": n60, "n200": n200,
        "jet_mass": invariant_mass(summed), "jet_pt": np.hypot(summed[1], summed[2]),
        "AB_dr": dr[:, 0], "AB_kt": kt[:, 0], "AB_z": z[:, 0], "AB_mass": mass[:, 0],
        "AB_share": share[:, 0], "energy_A": order["energy_ab"][:, 0], "energy_B": order["energy_ab"][:, 1],
        "energy_pair_differs": np.any(np.sort(order["energy_ab"], axis=1) != [0, 1], axis=1),
    })
    assert np.isfinite(info[FEATURES]).all().all()
    info.to_csv(JET_INFO, index=False)
    dump("sample_identity.json", {
        "seed": SEED, "raw_candidates": len(frame), "prior_ofsets_excluded": len(pilot),
        "selected": len(info), "split_class_counts": {
            f"{f}_{l}": int(n) for (f, l), n in info.groupby(["split", "label"]).size().items()},
        "selected_unique_jet_ids": int(info.jet_id.nunique()),
        "unique_selected_full_momenta": len(info), "pilot60_momenta_exact_duplicates": 0,
        "candidate_duplicate_rows_excluded": int(excluded.sum()),
        "excluded_with_duplicate_in_new_pool": int(duplicate_pool.sum()),
        "model_file_sha256": sha256(RAW_MODEL), "processed_file_sha256": sha256(PROCESSED),
    })
    print(info.groupby(["split", "label"]).size())


def read_inputs():
    core.RAW, core.PROCESSED = RAW_MODEL, PROCESSED
    data, raw, order = core.inputs()
    info = pd.read_csv(JET_INFO)
    assert np.array_equal(info.jet_id, raw.jet_id)
    saved = raw[COLUMNS].to_numpy().reshape(len(raw), 4, 60).transpose(1, 0, 2)
    return data, info, order, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "prepare"))
    parser.add_argument("--analysis-per-class", type=int, choices=(5000, 6000), default=ANALYSIS_PER_CLASS)
    args = parser.parse_args()
    lock_plan()
    prior_integrity()
    if args.action == "fetch":
        fetch()
    else:
        prepare(args.analysis_per_class)


if __name__ == "__main__":
    main()

