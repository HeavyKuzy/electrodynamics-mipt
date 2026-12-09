"""Заготовка решения домашнего задания.

Что нужно сделать:
1. В SOLVERS заполните функцию для вашего задания (dz1 ... dz11). Она принимает
   словарь исходных данных варианта и возвращает словарь результатов.
   Имена ключей должны совпадать с tests/control_answers.json (поле "key").
2. В get_variant допишите формулы вариантов из текста задания, чтобы считать свой номер n.
   Вариант 0 (контрольный) уже подставлен из tests/control_answers.json.
3. Запускайте:  python src/solution.py --dz dz1 --variant 0
4. Для сдачи:  python src/solution.py --dz dz11 --variant <n> --json results/result_dz11.json
   Файл читает проверка преподавателя; в нём ключи результатов и номер варианта.
"""
import argparse
import json
import pathlib

import numpy as np

# Физические константы, CODATA 2022 (NIST), см. SOURCES.md [S1]
E_CHARGE = 1.602176634e-19      # заряд электрона, Кл (точное значение)
M_E = 9.1093837139e-31          # масса электрона, кг
EPS0 = 8.8541878188e-12         # электрическая постоянная, Ф/м
C_LIGHT = 299792458.0           # скорость света, м/с (точное значение)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTROL = json.loads((ROOT / "tests" / "control_answers.json").read_text(encoding="utf-8"))


def get_variant(dz, n):
    """Исходные данные варианта n задания dz (словарь)."""
    if n == 0:
        return dict(CONTROL[dz]["variant"])
    if dz == "dz1":
        return {
            "tau_ps": 5 + 0.2 * n,
            "f0": 55 + n % 11,
            "dfL": 0.5 + 0.25 * (n % 5),
            "deps": 1e-4,
            "N_F": (0.4 + 0.05 * n) * 1e12,
            "nu_F": 1e3,
            "N_D": (0.5 + 0.1 * (n % 10)) * 1e9,
            "nu_D": 1e7,
            "f_test_MHz": [1, 3, 5, 10, 30],
        }
    raise NotImplementedError(f"Формулы вариантов для {dz} ещё не добавлены")


def debye_eps(f_hz, tau_s, eps_inf=1.0, d_eps=1.0):
    """Модель Дебая: eps = eps_inf + d_eps / (1 + j*w*tau). Возвращает (eps', eps'')."""
    w = 2 * np.pi * f_hz
    eps = eps_inf + d_eps / (1 + 1j * w * tau_s)
    return eps.real, -eps.imag


def lorentz_eps(f_hz, f0_hz, dfL_hz, d_eps):
    """Модель Лоренца: eps = 1 + d_eps*w0^2 / (w0^2 - w^2 + j*w*nu), nu = 2*pi*dfL."""
    w = 2 * np.pi * f_hz
    w0 = 2 * np.pi * f0_hz
    nu = 2 * np.pi * dfL_hz
    eps = 1 + d_eps * w0**2 / (w0**2 - w**2 + 1j * w * nu)
    return eps.real, -eps.imag


def plasma_freq_hz(N):
    """Плазменная частота f_p = sqrt(N e^2 / (eps0 m_e)) / (2 pi), N в м^-3."""
    return np.sqrt(N * E_CHARGE**2 / (EPS0 * M_E)) / (2 * np.pi)


def drude(f_hz, N, nu):
    """Модель Друде: eps = 1 - wp^2 / (w^2 - j*w*nu).

    Возвращает словарь: eps', eps'', tan(delta), n, затухание (дБ/км), режим.
    """
    w = 2 * np.pi * f_hz
    wp2 = N * E_CHARGE**2 / (EPS0 * M_E)
    eps1 = 1 - wp2 / (w**2 + nu**2)
    eps2 = wp2 * nu / (w * (w**2 + nu**2))
    root = np.sqrt(complex(eps1, -eps2))      # sqrt(eps) = n - j*kappa
    n_refr, kappa = root.real, -root.imag
    att = 8.686 * (w / C_LIGHT) * kappa * 1000  # дБ/км
    if w < nu:
        regime = "поглощение"
    elif eps1 < 0:
        regime = "отражение"
    else:
        regime = "прозрачность"
    return {"eps1": eps1, "eps2": eps2, "tand": eps2 / abs(eps1),
            "n": n_refr, "att_dBkm": att, "regime": regime}


def solve_dz1(v):
    r = {}
    # 1. Дебай: сетка 0,1...100 ГГц с шагом 1 МГц
    tau = v["tau_ps"] * 1e-12
    f = np.arange(0.1e9, 100e9 + 1, 1e6)
    _, e2 = debye_eps(f, tau)
    i = np.argmax(e2)
    r["debye_fmax_num"] = f[i] / 1e9
    r["debye_fmax_an"] = 1 / (2 * np.pi * tau) / 1e9      # из d(eps'')/dw = 0 -> w*tau = 1
    r["debye_eppmax"] = e2[i]

    # 2. Лоренц: полоса f0 +- 10 ГГц, шаг 0,1 МГц
    f0 = v["f0"] * 1e9
    dfL = v["dfL"] * 1e9
    f = f0 + np.arange(-100000, 100001) * 0.1e6
    _, e2 = lorentz_eps(f, f0, dfL, v["deps"])
    i = np.argmax(e2)
    r["lor_fpeak"] = f[i] / 1e9
    r["lor_eppmax"] = e2[i]
    above = f[e2 >= e2[i] / 2]                 # точки выше половины максимума
    r["lor_fwhm"] = (above[-1] - above[0]) / 1e9
    r["lor_eppmax_est"] = v["deps"] * v["f0"] / v["dfL"]   # оценка d_eps * f0 / dfL

    # 3. Друде: слои F и D на пробных частотах
    r["fp_F_MHz"] = plasma_freq_hz(v["N_F"]) / 1e6
    r["fp_D_MHz"] = plasma_freq_hz(v["N_D"]) / 1e6
    for layer, N, nu in (("F", v["N_F"], v["nu_F"]), ("D", v["N_D"], v["nu_D"])):
        for fm in v["f_test_MHz"]:
            d = drude(fm * 1e6, N, nu)
            for k, val in d.items():
                r[f"{layer}_{fm}MHz_{k}"] = val
    return r


def solve_dz2(v):
    # TODO: проницаемость воды, спектр капель, удельное затухание
    raise NotImplementedError


def solve_dz3(v):
    # TODO: лёд, снег, град
    raise NotImplementedError


def solve_dz4(v):
    # TODO: геометрия трассы и рефракция
    raise NotImplementedError


def solve_dz5(v):
    # TODO: профили атмосферы и бюджет потерь
    raise NotImplementedError


def solve_dz6(v, ref_inputs=None):
    """v: city, f, el, tau, hs. ref_inputs: эталонные данные карт (R001, P0, R01, R1, hR, lat, lon).

    Если ref_inputs не None, используйте их вместо собственных найденных значений:
    так проверяется сам расчёт, а не выбор источников.
    """
    # TODO: метод P.618, подгонка, разнесённый приём
    raise NotImplementedError


def solve_dz7(v):
    # TODO: газовые линии O2 и H2O, форма линии, дисперсия
    raise NotImplementedError


def solve_dz8(v):
    # TODO: ионосфера, TEC, задержка, Фарадей, сцинтилляция, IWV
    raise NotImplementedError


def solve_dz9(v):
    # TODO: энергетический бюджет, шумы, запас на замирания, обнаружение, XPD
    raise NotImplementedError


def solve_dz10(v):
    # TODO: статистика замираний, спектр, оценка фазы
    raise NotImplementedError


def solve_dz11(v):
    # TODO: оптическая линия
    raise NotImplementedError


SOLVERS = {"dz1": solve_dz1, "dz2": solve_dz2, "dz3": solve_dz3,
           "dz4": solve_dz4, "dz5": solve_dz5, "dz6": solve_dz6,
           "dz7": solve_dz7, "dz8": solve_dz8, "dz9": solve_dz9, "dz10": solve_dz10, "dz11": solve_dz11}


def solve(dz, n, ref_inputs=None):
    v = get_variant(dz, n)
    if dz == "dz6":
        return SOLVERS[dz](v, ref_inputs)
    return SOLVERS[dz](v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dz", default="dz1")
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--json", default=None, help="записать результаты в JSON-файл (для сдачи)")
    a = ap.parse_args()
    ref = CONTROL.get(a.dz, {}).get("inputs") if a.variant == 0 else None
    res = solve(a.dz, a.variant, ref)
    for key, value in res.items():
        print(f"{key}: {value}")
    if a.json:
        out = pathlib.Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dz": a.dz, "variant": a.variant,
                   "values": {k: (float(v) if not isinstance(v, str) else v) for k, v in res.items()}}
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
