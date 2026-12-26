"""Class-stratified paired summaries, AUC intervals, and two pilot plots."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from fetch_data import ROOT
from interventions import SEED

OUT = ROOT / "results"
REPS = 2000
CLASSES = {0: "QCD", 1: "Top"}
CONTRASTS = [
    ("E2", "E1"), ("E3", "E1"), ("E3", "E2"), ("P", "E3"),
    ("D", "P"), ("E1", "random_one"), ("E3", "random_neighbors"), ("E3", "random_many"),
    ("R_E3_AB", "E3"), ("R_E3_other", "E3"), ("R_P_AB", "P"),
    ("R_P_nodes", "P"), ("R_P_edges", "P"), ("R_full", "P"),
    ("E1_energy", "E1"), ("E3_energy", "E3"),
]
FIELDS = [
    "delta_e_QCD", "delta_e_top", "delta_p_QCD", "delta_p_top", "delta_u",
    "delta_latent_l2", "delta_phi_sum_l2", "delta_phi_i2_sum_l2",
    "delta_neighborhood_l2", "delta_f_logits_l2",
]


def paired_stats(values, draws):
    mean = values[draws].mean(1)
    return {"n": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
            "ci95_low": float(np.quantile(mean, .025)), "ci95_high": float(np.quantile(mean, .975))}


def summarize_pilot(frame):
    baselines = []
    contrasts = []
    for cls, label in CLASSES.items():
        part = frame[frame.label == cls]
        by_cond = {key: g.set_index("jet_id").sort_index() for key, g in part.groupby("condition")}
        base = by_cond["B0"]
        assert len(base) == 500 and base.index.is_unique
        for table in by_cond.values():
            assert table.index.identical(base.index)
        rng = np.random.default_rng([SEED, cls, 1])
        same_draws = rng.integers(0, len(base), size=(REPS, len(base)))
        for cond, table in by_cond.items():
            for metric in FIELDS:
                baselines.append({"condition": cond, "class": label, "metric": metric,
                                  **paired_stats(table[metric].to_numpy(), same_draws)})
        eligible = {
            "all": np.ones(len(base), dtype=bool),
            "different_energy_pair": (np.sort(base[["A", "B"]].to_numpy(), 1) !=
                                      np.sort(base[["energy_A", "energy_B"]].to_numpy(), 1)).any(1),
            "random_control_available": base.particles.to_numpy() >= 4,
        }
        for a, b in CONTRASTS:
            subgroup = "different_energy_pair" if a.endswith("_energy") else "all"
            if b in ("random_one", "random_neighbors"):
                subgroup = "random_control_available"
            for subset in dict.fromkeys(("all", subgroup)):
                take = eligible[subset]
                n = int(take.sum())
                if not n:
                    continue
                draws = same_draws if n == len(base) else rng.integers(0, n, size=(REPS, n))
                for metric in ("e_top", "e_QCD", "p_top", "p_QCD", "u"):
                    values = (by_cond[a][metric] - by_cond[b][metric]).to_numpy()[take]
                    contrasts.append({"contrast": f"{a} minus {b}", "class": label,
                                      "subsample": subset, "metric": metric,
                                      **paired_stats(values, draws)})
    pd.DataFrame(contrasts).to_csv(OUT / "pilot_paired_contrasts.csv", index=False)
    return pd.DataFrame(baselines)


def auc_intervals():
    reference = .983832
    records = []
    for i, stage in enumerate(("smoke", "small", "pilot", "baseline")):
        data = pd.read_csv(OUT / f"nominal_{stage}.csv")
        labels, score = data.label.to_numpy(), data.p_top.to_numpy()
        auc = roc_auc_score(labels, score)
        info = {"stage": stage, "n": len(data), "auc": auc, "reference": reference,
                "auc_minus_reference": auc - reference}
        if stage != "smoke":
            rng = np.random.default_rng([SEED, i, 2])
            pools = [np.flatnonzero(labels == c) for c in CLASSES]
            drawn = [rng.choice(pool, size=(REPS, len(pool)), replace=True) for pool in pools]
            indices = np.concatenate(drawn, 1)
            fixed_labels = labels[indices[0]]
            boot = [roc_auc_score(fixed_labels, score[idx]) for idx in indices]
            info["ci95_low"], info["ci95_high"] = np.quantile(boot, [.025, .975]).tolist()
        records.append(info)
    pd.DataFrame(records).to_csv(OUT / "auc_summary.csv", index=False)
    return records


def runtime_summary():
    rows = []
    for stage in ("smoke", "small", "pilot", "baseline"):
        frame = pd.read_csv(OUT / f"timing_{stage}.csv")
        for condition, samples in frame.groupby("condition", sort=False):
            n = int(samples.n.sum())
            wall = samples.wall_s.sum()
            cpu = samples.cpu_s.sum()
            rows.append({
                "stage": stage, "condition": condition, "n": n, "batches": len(samples),
                "wall_s_sum": wall, "cpu_s_sum": cpu, "wall_ms_per_jet": wall / n * 1000,
                "wall_s_per_10000_jets": wall / n * 10000,
                "wall_s_per_404000_jets": wall / n * 404000,
                "wall_ms_per_batch_median": samples.wall_s.median() * 1000,
                "rss_mib_max_sampled": samples.rss_mib.max(),
                "process_peak_rss_mib": samples.peak_rss_mib.max(),
            })
    pd.DataFrame(rows).to_csv(OUT / "runtime_summary.csv", index=False)


def plot_effects(summary):
    setup = [("E1", "E1  ·  AB kenarı"), ("E2", "E2  ·  AB dışındaki komşuluk"),
             ("E3", "E3  ·  A/B komşuluğu"), ("P", "P  ·  E3 + uç çıktıları"),
             ("D", "D  ·  doğrudan Φ"),
             ("R_E3_AB", "R  ·  E3’e AB geri"), ("R_P_nodes", "R  ·  P’ye uçlar geri"),
             ("R_full", "R  ·  tam geri yükleme"),
             ("random_one", "Kontrol  ·  rastgele tek kenar"),
             ("random_neighbors", "Kontrol  ·  rastgele komşuluk")]
    fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
    y = np.arange(len(setup))
    ax.axvline(0, color="#525c68", lw=1)
    for idx, (cls, color) in enumerate((("Top", "#22589b"), ("QCD", "#b15e20"))):
        sub = summary[(summary["class"] == cls) & (summary.metric == "delta_p_top")].set_index("condition")
        sub = sub.loc[[name for name, _ in setup]]
        ax.errorbar(sub["mean"] * 100, y + (idx - .5) * .28,
                    xerr=np.maximum(0, np.stack([sub["mean"] - sub.ci95_low,
                                                  sub.ci95_high - sub["mean"]]) * 100),
                    color=color, label=cls, marker="o", ls="none", capsize=3, ms=5)
    ax.set_yticks(y, [label for _, label in setup])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.set_xlabel("B0’a göre ortalama Δp(top) (yüzde puan)")
    ax.set_title("Aynı jetlerde müdahale etkileri ve %95 güven aralıkları")
    ax.legend(frameon=False)
    fig.savefig(OUT / "pilot_etkileri.png", dpi=160)
    plt.close(fig)


def plot_roc(baseline):
    holdout = pd.read_csv(OUT / "nominal_baseline.csv")
    fpr, tpr, _ = roc_curve(holdout.label, holdout.p_top)
    fig, ax = plt.subplots(figsize=(7, 5.2), layout="constrained")
    ax.plot(fpr, tpr, lw=2, color="#22589b",
            label=f"AUC {baseline['auc']:.4f}  (%95 GA {baseline['ci95_low']:.4f}–{baseline['ci95_high']:.4f})")
    ax.plot([0, 1], [0, 1], color="#81909c", linestyle=":", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Yanlış pozitif oranı (QCD)",
           ylabel="Doğru pozitif oranı (top)", title="Nominal ROC · bağımsız 3.000 test jeti")
    ax.grid(alpha=.18)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "nominal_roc.png", dpi=160)
    plt.close(fig)


def main():
    frame = pd.read_csv(OUT / "pilot_per_jet.csv")
    summary = summarize_pilot(frame)
    summary.to_csv(OUT / "pilot_class_summary.csv", index=False)
    auc = auc_intervals()
    runtime_summary()
    plot_effects(summary)
    plot_roc(auc[-1])
    (OUT / "statistics_protocol.json").write_text(json.dumps({
        "replicates": REPS, "seed": SEED, "CI": "Two-sided 95% percentile bootstrap of the mean",
        "pairing": "Identical jet-ID resamples for all conditions within class",
        "AUC": "Class-stratified bootstrap of the original top score",
        "direction": "condition minus B0, or first condition minus second in contrasts",
        "scope": "Exploratory jets from five fixed test slice windows. No multiplicity correction.",
    }, indent=2))
    print(pd.DataFrame(auc).to_string(index=False))


if __name__ == "__main__":
    main()

