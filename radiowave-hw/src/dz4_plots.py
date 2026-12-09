"""ДЗ-4: график длины пути в слое от угла места и таблица результатов.

Запуск:  python src/dz4_plots.py --variant 5
Создаёт в results/: dz4_path.png (сфера и плоскость, beta = 0,5...90°, лог. шкала по длине),
dz4_table.csv (вариант 0 и свой вариант).
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solution import ROOT, flat_path, get_variant, slant_range, solve

RES = ROOT / "results"


def plot_path(v, r, n):
    H = v["H"]
    b = np.geomspace(0.5, 90, 2000)
    fig, ax = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    ax[0].loglog(b, slant_range(H, b), label="сферическая Земля, ф. (4.12)")
    ax[0].loglog(b, flat_path(H, b), "--", label="плоская Земля, ф. (4.11)")
    ax[0].axvline(r["beta10"], color="gray", ls=":", lw=1,
                  label=f"ошибка 10 % при β = {r['beta10']:.2f}°")
    ax[0].set_ylabel("Длина пути в слое, км")
    ax[0].set_title(f"Путь в слое H = {H:g} км (вариант {n})")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].loglog(b, 100 * (flat_path(H, b) / slant_range(H, b) - 1))
    ax[1].axhline(10, color="gray", ls=":", lw=1)
    ax[1].axvline(r["beta10"], color="gray", ls=":", lw=1)
    ax[1].set_ylim(1e-3, 200)
    ax[1].set_xticks([0.5, 1, 2, 5, 10, 20, 45, 90])
    ax[1].set_xticklabels(["0,5", "1", "2", "5", "10", "20", "45", "90"])
    ax[1].set_xlabel("Угол места β, град")
    ax[1].set_ylabel("Ошибка плоской\nмодели, %")
    ax[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "dz4_path.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=5)
    n = ap.parse_args().variant
    RES.mkdir(exist_ok=True)
    v = get_variant("dz4", n)
    r = solve("dz4", n)
    plot_path(v, r, n)
    r0 = solve("dz4", 0)
    with open(RES / "dz4_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "variant_0", f"variant_{n}"])
        for k in r:
            w.writerow([k, f"{r0[k]:.6g}", f"{r[k]:.6g}"])
    print("готово:", ", ".join(p.name for p in sorted(RES.glob("dz4_*"))))


if __name__ == "__main__":
    main()
