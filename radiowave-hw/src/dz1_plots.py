"""ДЗ-1: графики, таблица результатов и сверка с источниками (п. 4).

Запуск:  python src/dz1_plots.py --variant 5
Создаёт в results/: dz1_debye.png, dz1_lorentz.png, dz1_drude.png,
dz1_table.csv (вариант 0 и свой вариант), dz1_check.txt (п. 4).
"""
import argparse
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solution import ROOT, debye_eps, drude, get_variant, lorentz_eps, solve

RES = ROOT / "results"

# P.676-13, Annex 1, Table 1: линии O2 около 60 ГГц (f0, ГГц; a3; a4) [S4]
O2_LINES = [
    (58.446588, 14.910, 0.0),
    (59.164204, 14.180, 0.0),
    (59.590983, 14.080, 0.0),
    (60.306056, 14.150, 0.0),
    (60.434778, 13.390, 0.0),
    (61.150562, 13.380, 0.0),
]


def o2_width(a3, a4, p_hpa, t_k, e_hpa=0.0):
    """Полуширина линии O2 по P.676-13, ф. (6a)-(6b), ГГц."""
    th = 300.0 / t_k
    df = a3 * 1e-4 * (p_hpa * th ** (0.8 - a4) + 1.1 * e_hpa * th)
    return np.sqrt(df**2 + 2.25e-6)


def plot_debye(v, n):
    tau = v["tau_ps"] * 1e-12
    f = np.logspace(np.log10(0.1e9), np.log10(100e9), 2000)
    e1, e2 = debye_eps(f, tau)
    fmax = 1 / (2 * np.pi * tau)
    plt.figure(figsize=(7, 4.2))
    plt.semilogx(f / 1e9, e1 - 1, label=r"$\varepsilon' - \varepsilon_{вч}$")
    plt.semilogx(f / 1e9, e2, label=r"$\varepsilon''$")
    plt.axvline(fmax / 1e9, color="gray", ls="--", lw=0.8,
                label=f"$f_{{max}} = 1/(2\\pi\\tau)$ = {fmax/1e9:.2f} ГГц")
    plt.xlabel("Частота, ГГц")
    plt.ylabel("Безразмерная величина")
    plt.title(f"Модель Дебая, τ = {v['tau_ps']:g} пс (вариант {n})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RES / "dz1_debye.png", dpi=130)
    plt.close()


def plot_lorentz(v, n, r):
    f0, dfL = v["f0"] * 1e9, v["dfL"] * 1e9
    f = f0 + np.arange(-100000, 100001) * 0.1e6
    _, e2 = lorentz_eps(f, f0, dfL, v["deps"])
    half = r["lor_eppmax"] / 2
    plt.figure(figsize=(7, 4.2))
    plt.plot(f / 1e9, e2, label=r"$\varepsilon''(f)$")
    plt.axhline(half, color="gray", ls="--", lw=0.8,
                label=f"половина максимума, FWHM = {r['lor_fwhm']:.3f} ГГц")
    plt.xlabel("Частота, ГГц")
    plt.ylabel(r"$\varepsilon''$")
    plt.title(f"Модель Лоренца, $f_0$ = {v['f0']:g} ГГц, $\\Delta f_L$ = {v['dfL']:g} ГГц (вариант {n})")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(RES / "dz1_lorentz.png", dpi=130)
    plt.close()


def plot_drude(v, n, r):
    f = np.linspace(1e6, 30e6, 3000)
    nn = np.array([drude(x, v["N_F"], v["nu_F"])["n"] for x in f])
    plt.figure(figsize=(7, 4.2))
    plt.plot(f / 1e6, nn, label="слой F, $n = \\mathrm{Re}\\sqrt{\\hat\\varepsilon}$")
    plt.axvline(r["fp_F_MHz"], color="gray", ls="--", lw=0.8,
                label=f"$f_p$ = {r['fp_F_MHz']:.3f} МГц")
    plt.xlabel("Частота, МГц")
    plt.ylabel("Показатель преломления n")
    plt.title(f"Модель Друде, слой F, $N_F$ = {v['N_F']:.3g} м⁻³ (вариант {n})")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RES / "dz1_drude.png", dpi=130)
    plt.close()


def write_table(n, r0, rn):
    with open(RES / "dz1_table.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo, delimiter=";")
        w.writerow(["key", "variant_0", f"variant_{n}"])
        for k in r0:
            w.writerow([k, r0[k], rn[k]])


def check_sources(v):
    lines = []
    # (а) IRI-2020: максимумы Ne по сохранённым профилям
    for name in ("day", "night"):
        d = np.genfromtxt(RES / f"dz1_iri2020_moscow_{name}.csv", delimiter=",", names=True)
        h, ne = d["h_km"], d["Ne_m3"]
        ne = np.where(ne > 0, ne, np.nan)
        iF = np.nanargmax(np.where(h > 150, ne, np.nan))
        mD = (h >= 60) & (h <= 85)
        iD = np.nanargmax(ne[mD])
        tec = np.nansum(ne) * 1e3   # шаг 1 км, интеграл 60-600 км
        lines.append(f"IRI {name}: NmF2 = {ne[iF]:.2e} м^-3 на {h[iF]:.0f} км; "
                     f"D (60-85 км): max {ne[mD][iD]:.2e} м^-3 на {h[mD][iD]:.0f} км; "
                     f"TEC(60-600 км) = {tec:.2e} эл/м^2")
    lines.append(f"Вариант: N_F = {v['N_F']:.2e}, N_D = {v['N_D']:.2e} м^-3")
    # (б) P.676-13: три ближайшие линии и их ширины у земли и на 20 км
    f0 = v["f0"]
    near = sorted(O2_LINES, key=lambda x: abs(x[0] - f0))[:3]
    for fi, a3, a4 in sorted(near):
        w0 = o2_width(a3, a4, 1013.25, 288.15)       # P.835, стандарт у земли
        w20 = o2_width(a3, a4, 54.75, 216.65)         # P.835, 20 км
        lines.append(f"O2 {fi:.6f} ГГц: Δf(0 км) = {w0:.3f} ГГц, 2Δf = {2*w0:.3f} ГГц, "
                     f"2Δf/ΔfL = {2*w0/v['dfL']:.1f}; 2Δf(20 км) = {2*w20:.3f} ГГц")
    txt = "\n".join(lines)
    (RES / "dz1_check.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=5)
    n = ap.parse_args().variant
    RES.mkdir(exist_ok=True)
    v = get_variant("dz1", n)
    r = solve("dz1", n)
    plot_debye(v, n)
    plot_lorentz(v, n, r)
    plot_drude(v, n, r)
    write_table(n, solve("dz1", 0), r)
    check_sources(v)
