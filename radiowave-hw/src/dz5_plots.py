"""ДЗ-5: профили атмосферы, бюджет потерь L_доп(beta) и таблица результатов.

Запуск:  python src/dz5_plots.py --variant 5
Создаёт в results/: dz5_profiles.png (T, p, e от 0 до 20 км), dz5_budget.png
(L_доп от угла места с линией запаса), dz5_table.csv (вариант 0 и свой вариант).
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solution import ROOT, atm5, get_variant, ltot5, solve

RES = ROOT / "results"


def plot_profiles(v, n):
    h = np.arange(0, 20.0001, 0.1)
    T, p, e = atm5(h, v)
    fig, ax = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True)
    ax[0].plot(T, h)
    ax[0].set_xlabel("T, К")
    ax[1].semilogx(p, h)
    ax[1].set_xlabel("p, гПа")
    ax[2].semilogx(e, h)
    ax[2].set_xlabel("e, гПа")
    ax[0].set_ylabel("Высота h, км")
    for a in ax:
        a.axhline(v["htr"], color="gray", ls=":", lw=1)
        a.grid(True, which="both", alpha=0.3)
    ax[0].text(T.max(), v["htr"] + 0.3, f"тропопауза {v['htr']:g} км", ha="right", fontsize=8, color="gray")
    ax[0].axhline(v["T0"] / 6.5, color="tab:red", ls="--", lw=1)
    ax[0].text(T.max(), v["T0"] / 6.5 + 0.3, "0 °C", ha="right", fontsize=8, color="tab:red")
    fig.suptitle(f"Профили атмосферы, вариант {n}: T0 = {v['T0']:g} °C, p0 = {v['p0']:g} гПа, "
                 f"W = {v['W']:g}, Hвлаг = {v['Hv']:g} км")
    fig.tight_layout()
    fig.savefig(RES / "dz5_profiles.png", dpi=150)
    plt.close(fig)


def plot_budget(v, r, n):
    b = np.linspace(5, 90, 1000)
    zg, zr = r["Lgas_zenith"], r["Lrain_zenith"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(b, ltot5(b, zg, zr), label="$L_{доп} = L_{газ} + L_{дождь}$")
    ax.plot(b, ltot5(b, 0, zr), "--", lw=1, label="$L_{дождь}$")
    ax.plot(b, ltot5(b, zg, 0), ":", lw=1.2, label="$L_{газ}$")
    ax.axhline(v["margin"], color="tab:red", lw=1, label=f"запас {v['margin']:g} дБ")
    ax.axvline(r["beta_min"], color="gray", ls=":", lw=1)
    ax.plot([r["beta_min"]], [v["margin"]], "o", color="tab:red")
    ax.annotate(f"$\\beta_{{min}}$ = {r['beta_min']:.1f}°", (r["beta_min"], v["margin"]),
                xytext=(10, 15), textcoords="offset points")
    ax.plot([v["beta"]], [r["Ltot"]], "s", color="k", ms=5)
    ax.annotate(f"β = {v['beta']:g}°: {r['Ltot']:.2f} дБ", (v["beta"], r["Ltot"]),
                xytext=(-12, -22), textcoords="offset points", ha="right")
    ax.set_yscale("log")
    ax.set_xlim(5, 90)
    ax.set_xlabel("Угол места β, град")
    ax.set_ylabel("Потери, дБ")
    ax.set_title(f"Бюджет потерь на 30 ГГц, R = {v['R']:g} мм/ч (вариант {n})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(RES / "dz5_budget.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=5)
    n = ap.parse_args().variant
    RES.mkdir(exist_ok=True)
    v = get_variant("dz5", n)
    r = solve("dz5", n)
    plot_profiles(v, n)
    plot_budget(v, r, n)
    r0 = solve("dz5", 0)
    with open(RES / "dz5_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "variant_0", f"variant_{n}"])
        for k in sorted(set(r0) | set(r), key=lambda k: (list(r) + list(r0)).index(k)):
            w.writerow([k, f"{r0[k]:.6g}" if k in r0 else "", f"{r[k]:.6g}" if k in r else ""])
    print("готово:", ", ".join(p.name for p in sorted(RES.glob("dz5_*"))))


if __name__ == "__main__":
    main()
