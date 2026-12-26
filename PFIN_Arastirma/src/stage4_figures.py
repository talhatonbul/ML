"""Render scientific figures from Stage 4 summary CSVs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage4_data import OUT

CLASS_COLORS = {"Top": "#23569d", "QCD": "#bd5b25"}
CONDITION_COLORS = {"E1": "#63636a", "E2": "#006b69", "E3": "#8c3692", "P": "#b34f22"}
FEATURE_LABELS = {
    "jet_mass": "Jet kütlesi [GeV]", "jet_pt": "Jet pT [GeV]", "n200": "Parçacık sayısı",
    "AB_dr": "AB açısal açıklığı ΔR", "AB_kt": "AB kT [GeV]", "AB_z": "AB pT paylaşımı z",
    "AB_mass": "AB çift kütlesi [GeV]",
}


def axis_style(ax):
    ax.axvline(0, color="#535c66", lw=1, zorder=0)
    ax.grid(axis="x", color="#d8dde2", alpha=.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def interval(ax, x, y, low, high, color, label):
    ax.errorbar(x, y, xerr=np.maximum(0, np.stack([x - low, high - x])),
                color=color, ls="none", marker="o", capsize=3, ms=5, label=label)


def effects(effect):
    choices = [
        ("E1", "E1 · yalnız AB"), ("E2", "E2 · AB dışı komşuluk"),
        ("E3", "E3 · tüm A/B komşuluğu"), ("P", "P · E3 + uç ΦI2"),
        ("D", "D · doğrudan Φ"), ("random_one", "Rastgele tek kenar"),
        ("random_many", "Aynı sayıda rastgele kenar"),
        ("random_neighbors", "Rastgele iki uçlu komşuluk"),
        ("matched_neighbors", "Fizikçe yakın iki uçlu komşuluk"),
    ]
    fig, ax = plt.subplots(figsize=(9.1, 5.8), layout="constrained")
    axis_style(ax)
    y = np.arange(len(choices))
    for c, offset in (("Top", -.14), ("QCD", .14)):
        rows = effect[(effect["class"] == c) & (effect.metric == "delta_p_top")].set_index("condition")
        values = rows.loc[[key for key, _ in choices]]
        interval(ax, values["mean"].to_numpy() * 100, y + offset, values.ci95_low.to_numpy() * 100,
                 values.ci95_high.to_numpy() * 100, CLASS_COLORS[c], c)
    ax.set_yticks(y, [title for _, title in choices])
    ax.invert_yaxis()
    ax.set(xlabel="B0’a göre ortalama Δp(top) [yüzde puan]",
           title="Aynı 12.000 jette müdahaleler ve rastgele kontroller")
    ax.legend(frameon=False)
    fig.savefig(OUT / "01_mudahale_etkileri.png", dpi=165)
    plt.close(fig)


def mechanistic(contrasts, absolute):
    choices = [
        ("R_E2_sum", "E2", "E2 · etkileşim toplamının tümü"),
        ("R_E2_subspace", "E2", "E2 · dört kalibrasyon doğrultusu"),
        ("R_E2_complement", "E2", "E2 · dik tümleyen"),
        ("R_E2_random_mean", "E2", "E2 · eşit normda rastgele"),
        ("R_P_nodes", "P", "P · iki uç ΦI2 çıktısı"),
        ("R_P_edges", "P", "P · bütün kenarlar"),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 5.2), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.18, 1]})
    for ax in (left, right):
        axis_style(ax)
    y = np.arange(len(choices))
    for c, offset in (("Top", -.14), ("QCD", .14)):
        rows = contrasts[(contrasts["class"] == c) & (contrasts.metric == "p_top") &
                         (contrasts.subsample == "all")].set_index(["condition", "reference"])
        pick = rows.loc[[(name, ref) for name, ref, _ in choices]]
        interval(left, pick["mean"].to_numpy() * 100, y + offset, pick.ci95_low.to_numpy() * 100,
                 pick.ci95_high.to_numpy() * 100, CLASS_COLORS[c], c)
    left.set_yticks(y, [title for _, _, title in choices])
    left.invert_yaxis()
    left.set(xlabel="Müdahaleli koşula göre Δp(top) [yüzde puan]", title="Geri yükleme")
    left.legend(frameon=False)

    names = ["E1", "E2", "E3", "P", "D"]
    y = np.arange(len(names))
    measure = absolute[absolute["class"] == "Top"].set_index(["condition", "metric"])
    for metric, offset, color, label in (
        ("delta_p_top_via_e_top", -.16, "#23569d", "Top kanıtı terimi"),
        ("delta_p_top_via_e_QCD", .16, "#bd5b25", "QCD kanıtı terimi"),
    ):
        pick = measure.loc[[(n, metric) for n in names]]
        interval(right, pick["mean"].to_numpy() * 100, y + offset, pick.ci95_low.to_numpy() * 100,
                 pick.ci95_high.to_numpy() * 100, color, label)
    right.set_yticks(y, names)
    right.invert_yaxis()
    right.set(xlabel="Top jetlerinde Δp(top) bileşeni [yüzde puan]", title="EDL skoruna yansıma")
    right.legend(frameon=False)
    fig.savefig(OUT / "02_temsil_ve_kanit.png", dpi=165)
    plt.close(fig)


def slices(summaries, cls, path):
    data = summaries[(summaries["class"] == cls) & (summaries.metric == "delta_p_top")]
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.6), layout="constrained", sharey=True)
    for i, (key, title) in enumerate(FEATURE_LABELS.items()):
        ax = axes.flat[i]
        ax.axhline(0, color="#535c66", lw=.8)
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title)
        selection = data[data.feature == key]
        for cond, color in CONDITION_COLORS.items():
            view = selection[selection.condition == cond].sort_values("bin")
            y = 100 * view["mean"].to_numpy()
            ci = np.maximum(0, np.stack([y - 100 * view.ci95_low, 100 * view.ci95_high - y]))
            ax.errorbar(view.bin, y, yerr=ci, color=color, marker="o", capsize=3, ms=4, label=cond)
        sample = selection[selection.condition == "E1"].sort_values("bin")
        labels = [f"T{b}\nn={n}" + ("*" if low else "") for b, n, low in zip(sample.bin, sample.n, sample.low_n)]
        ax.set_xticks(sample.bin, labels)
    axes.flat[7].axis("off")
    legend_items, legend_names = axes.flat[0].get_legend_handles_labels()
    axes.flat[7].legend(legend_items, legend_names, loc="center", frameon=False)
    fig.suptitle(f"{cls} jetleri · kalibrasyon tertillerinde müdahale etkileri")
    fig.supylabel("B0’a göre ortalama Δp(top) [yüzde puan]")
    fig.savefig(OUT / path, dpi=165)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "medium"})
    e = pd.read_csv(OUT / "class_effects.csv")
    c = pd.read_csv(OUT / "paired_contrasts.csv")
    k = pd.read_csv(OUT / "kinematic_slices.csv")
    effects(e)
    mechanistic(c, e)
    slices(k, "Top", "03_fizik_dilimleri_top.png")
    slices(k, "QCD", "04_fizik_dilimleri_qcd.png")


if __name__ == "__main__":
    main()

