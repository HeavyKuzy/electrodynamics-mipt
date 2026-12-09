"""ДЗ-2: графики и таблица результатов.

Запуск:  python src/dz2_plots.py --variant 5
Создаёт в results/: dz2_gamma_R.png (gamma_R(R) в логарифмах: расчёт, подгонка, P.838-3),
dz2_water_eps.png (eps', eps'' воды по P.840-9), dz2_table.csv (вариант 0 и свой вариант).
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solution import ROOT, R_LIST, get_variant, gamma_rain_num, p838_coef, solve, water_eps

RES = ROOT / "results"


def plot_gamma(v, r, n):
    f, Rv = v["f"], v["R"]
    R = np.array(R_LIST, dtype=float)
    g = np.array([r[f"gamma_R_{x}"] for x in R_LIST])
    Rf = np.logspace(0, 2, 200)
    kH, aH, kV, aV = p838_coef(f)
    plt.figure(figsize=(7, 4.6))
    plt.loglog(R, g, "o", label="Рэлей, численный интеграл")
    plt.loglog(Rf, r["a"] * Rf ** r["b"], "-",
               label=f"подгонка $\\gamma = {r['a']:.5f}\\,R^{{{r['b']:.4f}}}$")
    plt.loglog(R, kH * R**aH, "s", mfc="none", label=f"P.838-3, H: $k={kH:.5f}$, $\\alpha={aH:.4f}$")
    plt.loglog(R, kV * R**aV, "^", mfc="none", label=f"P.838-3, V: $k={kV:.5f}$, $\\alpha={aV:.4f}$")
    plt.loglog([Rv], [r["gamma_Rvar_num"]], "*", ms=12, color="k",
               label=f"свой R = {Rv:g} мм/ч: {r['gamma_Rvar_num']:.4f} дБ/км")
    plt.xlabel("Интенсивность дождя R, мм/ч")
    plt.ylabel("Удельное затухание $\\gamma_R$, дБ/км")
    plt.title(f"Дождь, f = {f:g} ГГц, вода 20 °C (вариант {n})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RES / "dz2_gamma_R.png", dpi=150)
    plt.close()


def plot_water(v, n):
    fg = np.logspace(0, np.log10(1000), 1000)
    e1, e2 = water_eps(fg)
    plt.figure(figsize=(7, 4.2))
    plt.semilogx(fg, e1, label="$\\varepsilon'$")
    plt.semilogx(fg, e2, label="$\\varepsilon''$")
    imax = np.argmax(e2)
    plt.axvline(fg[imax], color="gray", ls="--", lw=0.8,
                label=f"максимум $\\varepsilon''$ при {fg[imax]:.1f} ГГц")
    for ff, name in [(v["f"], "f"), (v["f_cloud"], "$f_{обл}$")]:
        plt.plot([ff], [water_eps(ff)[1]], "ko", ms=4)
        plt.annotate(name, (ff, water_eps(ff)[1]), textcoords="offset points", xytext=(4, 6))
    plt.xlabel("Частота, ГГц")
    plt.ylabel("Проницаемость воды")
    plt.title(f"Вода 20 °C, двойная модель Дебая P.840-9 (вариант {n})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RES / "dz2_water_eps.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=5)
    n = ap.parse_args().variant
    RES.mkdir(exist_ok=True)
    v = get_variant("dz2", n)
    r = solve("dz2", n)
    plot_gamma(v, r, n)
    plot_water(v, n)
    r0 = solve("dz2", 0)
    with open(RES / "dz2_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "variant_0", f"variant_{n}"])
        for k in r:
            w.writerow([k, f"{r0[k]:.6g}", f"{r[k]:.6g}"])
    print("готово:", ", ".join(p.name for p in sorted(RES.glob("dz2_*"))))


if __name__ == "__main__":
    main()
