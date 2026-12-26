"""Stage 9: static presentation figures from validated CSV outputs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ileri_data import A7, A8, A9, OLD, ROOT, get

TOP, QCD, MUTED = "#19518f", "#ac4d2c", "#008073"
MAIN_NAMES = {
    "E1": "E1 · yalnız AB", "E2": "E2 · AB dışı A/B kenarları",
    "E3": "E3 · tüm A/B kenarları", "P": "P · E3 + uç ΦI2", "D": "D · doğrudan Φ",
    "mean_random_many": "Eşit sayıda rastgele kenar",
    "mean_random_neighbors": "Rastgele iki uçlu komşuluk",
}
PHYS = {
    "mass200": "Jet kütlesi", "pt200": "Jet pT", "n200": "Parçacık sayısı",
    "share_A60": "A pT payı", "share_B60": "B pT payı",
    "AB_dr": "AB ΔR", "AB_kt": "AB kT", "AB_mass": "AB kütlesi", "AB_z": "AB z",
}


def adorn(ax):
    ax.axvline(0, color="#56616c", lw=.9, zorder=0)
    ax.grid(axis="x", color="#d9dfe5", lw=.65)
    ax.spines[["top", "right"]].set_visible(False)


def error(ax, x, y, lo, hi, color, label, scale=100, marker="o"):
    values = np.asarray(x) * scale
    errs = np.maximum(0, np.stack([values - np.asarray(lo)*scale, np.asarray(hi)*scale - values]))
    ax.errorbar(values, y, xerr=errs, color=color, ls="none", marker=marker, ms=5, capsize=3, label=label)


def finish(fig, name):
    fig.savefig(A9 / name, dpi=170, facecolor="white")
    plt.close(fig)


def graph_main(eff):
    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    adorn(ax)
    keys = list(MAIN_NAMES)
    y = np.arange(len(keys))
    for j, (cls, color) in enumerate((("Top", TOP), ("QCD", QCD))):
        f = eff[(eff["class"] == cls) & (eff.metric == "p_top")].set_index("condition").loc[keys]
        error(ax, f["mean"], y+(j-.5)*.24, f.ci95_low, f.ci95_high, color, cls)
    ax.set_yticks(y, list(MAIN_NAMES.values()))
    ax.invert_yaxis()
    ax.set(xlabel="B0’a göre ortalama Δp(top) [yüzde puan]",
           title="10.000 yeni jette kenar ve dal müdahaleleri")
    ax.legend(frameon=False)
    finish(fig, "01_mudahale_ve_kontrol.png")


def graph_rep(comparisons, rates):
    rows = [
        ("R_E2_sum", "Tam etkileşim toplamı"),
        ("R_E2_subspace", "Sabit dört doğrultu"),
        ("R_E2_complement", "Dik tümleyen"),
        ("mean_plane_raw", "Rastgele 4B altuzay"),
        ("mean_plane_norm", "Rastgele 4B, eşit norm"),
        ("mean_direction_norm", "Rastgele yön, eşit norm"),
    ]
    fig, (ax, right) = plt.subplots(1, 2, figsize=(12, 5.1), layout="constrained")
    adorn(ax)
    ys = np.arange(len(rows))
    for j, (cls, color) in enumerate((("Top", TOP), ("QCD", QCD))):
        a = comparisons[(comparisons["class"] == cls) & (comparisons.reference == "E2") &
                        (comparisons.subset == "all")].set_index("condition").loc[[n for n, _ in rows]]
        error(ax, a["mean"], ys+(j-.5)*.24, a.ci95_low, a.ci95_high, color, cls)
    ax.set_yticks(ys, [label for _, label in rows])
    ax.invert_yaxis()
    ax.set(xlabel="E2’ye göre ortalama Δp(top) [yüzde puan]", title="Temsil geri yüklemesi")
    ax.legend(frameon=False)

    f = rates.set_index(["class", "condition"])
    show = ["B0", "E2", "R_E2_subspace", "R_E2_complement", "R_E2_sum"]
    names = ["B0", "E2", "Dört yön", "Dik tümleyen", "Tam toplam"]
    for i, (condition, name) in enumerate(zip(show, names)):
        x = 100*f.loc[("QCD", condition), "accept_rate"]
        y = 100*f.loc[("Top", condition), "accept_rate"]
        right.scatter(x, y, color=[TOP, QCD, MUTED, "#815390", TOP][i], s=40)
        translation = [(8,-15),(8,-1),(8,6),(8,-5),(-85,8)][i]
        right.annotate(name, (x, y), xytext=translation, textcoords="offset points", fontsize=9)
    right.margins(x=.25, y=.16)
    right.grid(alpha=.2)
    right.spines[["top", "right"]].set_visible(False)
    right.set(title="Sabit eşiğin iki sonucu", xlabel="QCD yanlış kabulü [%]", ylabel="Top seçimi [%]")
    finish(fig, "02_temsil_ve_karar.png")


def graph_repro(new):
    a = pd.read_csv(ROOT / "results" / "pilot_class_summary.csv").query("metric == 'delta_p_top'")
    b = pd.read_csv(OLD / "class_effects.csv").query("metric == 'delta_p_top'")
    use = ["E1", "E2", "E3", "P", "D"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharey=True)
    for ax, cls in zip(axs, ("Top", "QCD")):
        adorn(ax)
        y = np.arange(len(use))
        for j, (f, label, col, mark) in enumerate((
            (a, "Pilot · 500/sınıf", "#6f6d7c", "D"),
            (b, "Aşama 4 · 6.000/sınıf", MUTED, "s"),
            (new[new.metric == "p_top"], "Aşama 7 · 5.000/sınıf", TOP, "o"),
        )):
            q = f[f["class"] == cls].set_index("condition").loc[use]
            error(ax, q["mean"], y+(j-1)*.22, q.ci95_low, q.ci95_high, col, label, marker=mark)
        ax.set_yticks(y, use)
        ax.set(title=f"{cls} jetleri", xlabel="B0’a göre Δp(top) [yüzde puan]")
    axs[0].invert_yaxis()
    axs[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Birbirinden ayrı üç örneklemde müdahale etkileri")
    finish(fig, "03_orneklemler_arasi.png")


def graph_physics(tertile, matched):
    fig, axs = plt.subplots(2, 3, figsize=(12.7, 8), layout="constrained")
    select = ["mass200", "pt200", "n200", "AB_dr", "AB_kt", "AB_mass"]
    colors = [(TOP, "Top"), (QCD, "QCD")]
    for ax, key in zip(axs.flat, select):
        data = tertile[(tertile["sample"] == "independent") & (tertile.feature == key) &
                       (tertile.outcome == "E2_delta")]
        ax.axhline(0, color="#56616c", lw=.8)
        for color, cls in colors:
            f = data[data["class"] == cls].sort_values("tertile")
            s = f["mean"].to_numpy()*100
            err = np.maximum(0, np.stack([s-f.ci95_low.to_numpy()*100, f.ci95_high.to_numpy()*100-s]))
            ax.errorbar(f.tertile, s, yerr=err, color=color, marker="o", capsize=3, ms=4, label=cls)
            for k, n, risk, effect in zip(f.tertile, f.n, f.n_below_100, s):
                if risk:
                    ax.annotate(f"n={n}", (k, effect), xytext=(4, 9), textcoords="offset points", fontsize=8)
        ax.set(xticks=[1,2,3], xticklabels=["Alt", "Orta", "Üst"], title=PHYS[key])
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 1].legend(frameon=False, loc="lower left")
    fig.suptitle("Kalibrasyon tertillerinde komşuluk etkisi")
    fig.supylabel("E2−B0 · Δp(top) [yüzde puan]")
    finish(fig, "04_fizik_tertil.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.7, 5.2), layout="constrained", sharey=True)
    features = ["AB_dr", "AB_kt", "AB_mass", "AB_z"]
    y = np.arange(len(features))
    for ax, measure, title in ((left, "E2_delta", "Komşuluk etkisi"), (right, "recovery_delta", "Dört yönün kurtarma etkisi")):
        adorn(ax)
        for j, (col, cls) in enumerate(colors):
            sub = matched[(matched["class"] == cls) & (matched["sample"] == "independent") &
                          (matched.outcome == measure)].set_index("feature").reindex(features)
            error(ax, sub["mean"], y+(j-.5)*.25, sub.ci95_low, sub.ci95_high, col, cls)
            for k, v in enumerate(features):
                row = sub.loc[v]
                if pd.notna(row["mean"]):
                    tag = f'{int(row["n"])}' + ("" if row.adequate_support else "*")
                    dx = -8 if row["mean"] < 0 else 8
                    ax.annotate(tag, (row["mean"]*100, k+(j-.5)*.25), xytext=(dx,6),
                                ha="right" if dx < 0 else "left", textcoords="offset points", fontsize=8, color=col)
        ax.set_yticks(y, [PHYS[f] for f in features])
        ax.set(title=title, xlabel="Eşlenmiş üst−alt tertil farkı [yüzde puan]")
        ax.margins(x=.18)
    left.invert_yaxis()
    left.legend(frameon=False)
    fig.suptitle("Fiziksel ortak destek · çift sayısı ve zayıf eşleme (*)")
    finish(fig, "05_fizik_esleme.png")


def main():
    assert get(A7 / "verification.json")["status"] == get(A8 / "verification.json")["status"] == "PASS"
    e = pd.read_csv(A7 / "class_effects.csv")
    p = pd.read_csv(A7 / "paired_contrasts.csv")
    r = pd.read_csv(A7 / "threshold.csv")
    k = pd.read_csv(A8 / "tertile_effects.csv")
    m = pd.read_csv(A8 / "matched_effects.csv")
    graph_main(e)
    graph_rep(p, r)
    graph_repro(e)
    graph_physics(k, m)
    print("Five presentation figures rendered.", flush=True)


if __name__ == "__main__":
    main()


