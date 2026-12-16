"""civigio/lhc-anomalies-detection hazır MSE modeli için eğitim gerektirmeyen kontrol.

Kaynak: https://github.com/civigio/lhc-anomalies-detection/blob/2c717c8da1d0fd368ff59f26fc77f2e8fed99f97/models/dense_AE/dense_ae_10_mse.keras
"""
import hashlib
import io
from pathlib import Path
import zipfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "dense_ae_10_mse.keras"
SHA256 = "38e47ef38cee1591f01b2342b4726726225a08c36d555a1f6a1714e7757b4c59"
GROUPS = {"MET": slice(0, 1), "elektron": slice(1, 5),
          "müon": slice(5, 9), "jet": slice(9, 19)}


def load_weights():
    """Yalnızca doğrulanan modelin sayısal ağırlıklarını oku."""
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Model dosyasının SHA-256 değeri beklenenden farklı.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        weights = archive.read("model.weights.h5")
    with h5py.File(io.BytesIO(weights), "r") as model:
        return {
            name: [v[()] for v in layer["vars"].values()]
            for name, layer in model["layers"].items()
        }


def reconstruct(particles, weights):
    """Bu sabit modelin ileri geçişi. Girdi sırası (olay, 19, pT/eta/phi)."""
    def normalize(x, name):
        gamma, beta, mean, variance = weights[name]
        return (x - mean) * (gamma / np.sqrt(variance + 0.001)) + beta

    x = np.asarray(particles, dtype=np.float32).reshape(-1, 57)
    x = normalize(x, "batch_normalization")
    # Keras arşivindeki Dense ve BatchNormalization sırası.
    for index, norm in enumerate((1, 2, None, 3, 4, None)):
        layer = weights["dense" if index == 0 else f"dense_{index}"]
        x = x @ layer[0]
        if len(layer) == 2:
            x = x + layer[1]
        if norm is not None:
            x = normalize(x, f"batch_normalization_{norm}")
            x = np.where(x >= 0, x, 0.1 * x)
    return x.reshape(-1, 19, 3)


def check_sample(filename, weights):
    with h5py.File(ROOT / "lhc-deneme" / filename, "r") as source:
        raw = source["Particles"][:256]
    inputs = raw[:, :, :3].astype(np.float32)
    predicted = reconstruct(inputs, weights)
    assert predicted.shape == inputs.shape and np.isfinite(predicted).all()
    errors = (inputs.astype(np.float64) - predicted) ** 2
    scores = errors.mean(axis=(1, 2))
    contributions = {name: errors[:, slots].sum(axis=(1, 2)) / 57
                     for name, slots in GROUPS.items()}
    np.testing.assert_allclose(sum(contributions.values()), scores, rtol=1e-10)
    # Nesne sınıfı yalnızca sonradan dolu/boş ayrımı için kullanılır.
    empty = raw[:, :, 3] == 0
    slot_errors = errors.sum(axis=2) / 57
    empty_scores = (slot_errors * empty).sum(axis=1)
    filled_scores = (slot_errors * ~empty).sum(axis=1)
    np.testing.assert_allclose(empty_scores + filled_scores, scores, rtol=1e-10)
    print(filename, predicted.shape, "OK")
    print("İlk olay MSE", scores[0], "boş", empty_scores[0], "dolu", filled_scores[0])
    print({name: float(values[0]) for name, values in contributions.items()})


if __name__ == "__main__":
    weights = load_weights()
    check_sample("background_for_training.h5", weights)
    check_sample("Ato4l_lepFilter_13TeV_filtered.h5", weights)
