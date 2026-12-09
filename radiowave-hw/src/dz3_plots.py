"""ДЗ-3: график x(D) для градин и таблица результатов.

Запуск:  python src/dz3_plots.py --variant 5
Создаёт в results/: dz3_x_hail.png (x = pi D / lambda для D = 1...50 мм на 10, 20, 30, 40 ГГц
и граница Рэлея |m| x = 0,5 для льда), dz3_table.csv (вариант 0 и свой вариант).
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solution import C_LIGHT, ROOT, get_variant, ice_eps, solve

RES = ROOT / "results"


def plot_x(v, r, n):
    D = np.linspace(1, 50, 500)
    plt.figure(figsize=(9.5, 4.6))
    for f in (10, 20, 30, 40):
        lam_mm = C_LIGHT / (f * 1e9) * 1e3
        plt.semilogy(D, np.pi * D / lam_mm, label=f"{f} ГГц")
    e1, e2 = ice_eps(v["f"])
    xlim = 0.5 / abs(np.sqrt(complex(e1, -e2)))
    plt.axhline(xlim, color="k", ls="--", lw=1,
                label=f"граница Рэлея для льда: $x = 0.5/|m|$ = {xlim:.3f}")
    plt.axhline(1, color="gray", ls=":", lw=1, label="$x = 1$")
    plt.plot([v["D_hail"]], [r["x_hail"]], "k*", ms=12,
             label=f"моя градина: {v['D_hail']:g} мм, {v['f']:g} ГГц, $x$ = {r['x_hail']:.2f}")
    plt.xlabel("Диаметр градины D, мм")
    plt.ylabel("Параметр размера $x = \\pi D/\\lambda$")
    plt.title(f"Градины: где кончается Рэлей (вариант {n})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.savefig(RES / "dz3_x_hail.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=5)
    n = ap.parse_args().variant
    RES.mkdir(exist_ok=True)
    v = get_variant("dz3", n)
    r = solve("dz3", n)
    plot_x(v, r, n)
    r0 = solve("dz3", 0)
    with open(RES / "dz3_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "variant_0", f"variant_{n}"])
        for k in r:
            w.writerow([k, f"{r0[k]:.6g}", f"{r[k]:.6g}"])
    print("готово:", ", ".join(p.name for p in sorted(RES.glob("dz3_*"))))


if __name__ == "__main__":
    main()
