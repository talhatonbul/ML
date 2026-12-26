"""Independent Stage 4 activation replay directly from saved Phi and PhiI2 sums."""

import h5py
import numpy as np
import pandas as pd
import torch

from core import edl, load_model
from ileri_data import A6, OLD, check_plan, get, put, sha256


@torch.inference_mode()
def main():
    check_plan()
    assert get(A6 / "audit.json")["status"] == "PASS"
    cfg = get(OLD / "calibration.json")
    assert sha256(OLD / "calibration_basis.npy") == cfg["basis_sha256"]
    torch.set_num_threads(2)
    core, _ = load_model()
    basis = torch.from_numpy(np.load(OLD / "calibration_basis.npy", allow_pickle=False).astype("float32"))
    with h5py.File(OLD / "representations.h5", "r") as f:
        ids = f["jet_id"][:]
        direct = torch.from_numpy(f["E2/phi_sum"][:])
        assert np.array_equal(f["B0/phi_sum"][:], direct.numpy())
        change = torch.from_numpy(f["B0/interaction_sum"][:])
        e2 = torch.from_numpy(f["E2/interaction_sum"][:])
    records = []
    for i in range(0, len(ids), 16):
        p = direct[i:i+16]
        q, origin = e2[i:i+16], change[i:i+16]
        restored = q + ((origin-q) @ basis) @ basis.T
        evidence = core.fc(p + restored)
        probability, u = edl(evidence)
        records.append(np.column_stack([evidence.numpy(), probability[:, 1].numpy(), u.numpy()]))
    result = np.concatenate(records)
    f = pd.read_csv(OLD / "per_jet.csv", usecols=["jet_id", "label", "condition", "e_QCD", "e_top", "p_top", "u"])
    scores = {key: f[f.condition == key].set_index("jet_id").loc[ids] for key in ("R_E2_subspace", "B0", "E2")}
    expected = scores["R_E2_subspace"][["e_QCD", "e_top", "p_top", "u"]].to_numpy()
    np.testing.assert_allclose(result[:, :2], expected[:, :2], atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(result[:, 2:], expected[:, 2:], atol=1e-5, rtol=0)
    threshold = np.float32(cfg["threshold"])
    top = scores["B0"].label.to_numpy() == 1
    nominal = scores["B0"].p_top.to_numpy("float32") > threshold
    lesioned = scores["E2"].p_top.to_numpy("float32") > threshold
    positive = result[:, 2] > threshold
    lost = top & nominal & ~lesioned
    recovered = int((lost & positive).sum())
    assert lost.sum() == 1089 and recovered == 1060
    put(A6 / "stage4_projection_replay.json", {
        "status": "PASS", "n": len(ids), "max_abs": np.abs(result-expected).max(axis=0).tolist(),
        "columns": ["e_QCD", "e_top", "p_top", "u"], "lost_top": int(lost.sum()), "recovered_top": recovered,
        "E2_to_projection_mean_top_pp": float(100*np.mean(result[top, 2]-scores["E2"].p_top.to_numpy()[top])),
        "QCD_accept_rate": float(positive[~top].mean()),
    })
    print("Saved Stage 4 latent replay reproduced 1,060 of 1,089 restored Top decisions.", flush=True)


if __name__ == "__main__":
    main()

