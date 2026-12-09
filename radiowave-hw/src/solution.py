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


# Запас линии ДЗ-5 по вариантам 0, 1, 2, ... (столбец margin в variants/variants_dz5.csv курса)
DZ5_MARGIN = [6, 5, 8, 10, 9, 12, 16, 19, 4, 7, 11, 15, 15, 19, 23, 27, 5, 10, 14, 19, 20, 8, 11, 14, 3, 6, 9, 12, 11, 15, 18]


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
    if dz == "dz2":
        return {
            "f": 4 + n % 9,
            "R": 5 * (1 + n % 8),
            "f_cloud": 20 + 5 * (n % 5),
            "M": 0.1 * (1 + n % 10),
        }
    if dz == "dz3":
        return {
            "f": 10 * (1 + n % 4),
            "D_hail": 5 + 5 * (n % 8),
            "S": 0.5 * (1 + n % 6),
            "h": 1 + 0.25 * (n % 5),
            "beta": 15 + 5 * (n % 10),
            "K": 0.05 + 0.05 * (n % 4),
        }
    if dz == "dz4":
        return {
            "hsat": [550.0, 20200.0, 35786.0][n % 3],
            "betas": [5, 30, 90],
            "H": 1 + 0.5 * (n % 4),
            "T0": -10 + 2 * (n % 16),
            "p0": 1000 + 5 * (n % 7),
            "W": 0.5 + 0.05 * (n % 9),
            "ha_km": 10 * (1 + n % 10) / 1000,
        }
    if dz == "dz5":
        return {
            "T0": 5.0 + n % 21,
            "p0": 1013.0,
            "W": 0.4 + 0.05 * (n % 11),
            "Hv": 1.5 + 0.25 * (n % 3),
            "htr": [9.0, 11.0, 16.0][n % 3],
            "beta": 20.0 + 5 * (n % 11),
            "gamma0": 0.1,
            "a": 0.2291,          # k_V на 30 ГГц, P.838-3, табл. 5
            "b": 0.9129,          # alpha_V на 30 ГГц, P.838-3, табл. 5
            "R": 5.0 * (1 + n % 8),
            "margin": float(DZ5_MARGIN[n]),  # запас из variants/variants_dz5.csv курса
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


T_WATER = 293.15                 # вода при 20 °C
RHO_W = 1000.0                   # плотность воды, кг/м^3
MP_N0 = 8000.0                   # Маршалл-Палмер: N0 = 0,08 см^-4 = 8000 м^-3 мм^-1 [S12]
R_LIST = [1, 2, 5, 10, 20, 50, 100]


def water_eps(f_ghz, T=T_WATER):
    """Двойная модель Дебая для воды, Rec. ITU-R P.840-9, ф. (4)-(10) [S10]. Возвращает (eps', eps'')."""
    th = 300.0 / T
    e0 = 77.66 + 103.3 * (th - 1)
    e1 = 0.0671 * e0
    e2 = 3.52
    fp = 20.20 - 146 * (th - 1) + 316 * (th - 1) ** 2
    fs = 39.8 * fp
    eps2 = f_ghz * (e0 - e1) / (fp * (1 + (f_ghz / fp) ** 2)) + f_ghz * (e1 - e2) / (fs * (1 + (f_ghz / fs) ** 2))
    eps1 = (e0 - e1) / (1 + (f_ghz / fp) ** 2) + (e1 - e2) / (1 + (f_ghz / fs) ** 2) + e2
    return eps1, eps2


def minus_im_K(eps1, eps2):
    """-Im K, K = (eps - 1) / (eps + 2), eps = eps' - j eps''."""
    eps = complex(eps1, -eps2)
    return -((eps - 1) / (eps + 2)).imag


def mp_lambda(R):
    """Маршалл-Палмер: Lambda = 4,1 R^-0,21 мм^-1 (в оригинале 41 R^-0,21 см^-1)."""
    return 4.1 * R ** -0.21


def gamma_rain_num(f_ghz, R):
    """Удельное затухание в дожде, рэлеевское поглощение, численный интеграл по D, дБ/км [S14]."""
    lam = C_LIGHT / (f_ghz * 1e9)
    imk = minus_im_K(*water_eps(f_ghz))
    D = np.arange(1, 701) * 0.01                       # мм, 0,01...7 мм
    sigma = np.pi**2 * (D * 1e-3) ** 3 / lam * imk     # м^2
    N = MP_N0 * np.exp(-mp_lambda(R) * D)              # м^-3 мм^-1
    return 4.343e3 * np.trapezoid(sigma * N, D)


def gamma_rain_an(f_ghz, R):
    """То же аналитически: int D^3 exp(-Lambda D) dD = 6 / Lambda^4."""
    lam = C_LIGHT / (f_ghz * 1e9)
    imk = minus_im_K(*water_eps(f_ghz))
    return 4.343e3 * np.pi**2 * 1e-9 / lam * imk * MP_N0 * 6 / mp_lambda(R) ** 4


def gamma_cloud(f_ghz, M_gm3):
    """Затухание в облаке, Рэлей: 4,343e3 * 6 pi M (-Im K) / (lambda rho_w), M в г/м^3 -> дБ/км."""
    lam = C_LIGHT / (f_ghz * 1e9)
    imk = minus_im_K(*water_eps(f_ghz))
    return 4.343e3 * 6 * np.pi * (M_gm3 * 1e-3) * imk / (lam * RHO_W)


def kl_p840(f_ghz):
    """K_l по Rec. ITU-R P.840-9, ф. (2)-(3), (дБ/км)/(г/м^3) [S10]."""
    e1, e2 = water_eps(f_ghz)
    eta = (2 + e1) / e2
    return 0.819 * f_ghz / (e2 * (1 + eta**2))


# Rec. ITU-R P.838-3, табл. 1-4: коэффициенты для k_H, k_V, alpha_H, alpha_V [S11]
P838 = {
    "kH": dict(a=[-5.33980, -0.35351, -0.23789, -0.94158], b=[-0.10008, 1.26970, 0.86036, 0.64552],
               c=[1.13098, 0.45400, 0.15354, 0.16817], m=-0.18961, cc=0.71147),
    "kV": dict(a=[-3.80595, -3.44965, -0.39902, 0.50167], b=[0.56934, -0.22911, 0.73042, 1.07319],
               c=[0.81061, 0.51059, 0.11899, 0.27195], m=-0.16398, cc=0.63297),
    "aH": dict(a=[-0.14318, 0.29591, 0.32177, -5.37610, 16.1721], b=[1.82442, 0.77564, 0.63773, -0.96230, -3.29980],
               c=[-0.55187, 0.19822, 0.13164, 1.47828, 3.43990], m=0.67849, cc=-1.95537),
    "aV": dict(a=[-0.07771, 0.56727, -0.20238, -48.2991, 48.5833], b=[2.33840, 0.95545, 1.14520, 0.791669, 0.791459],
               c=[-0.76284, 0.54039, 0.26809, 0.116226, 0.116479], m=-0.053739, cc=0.83433),
}


def p838_coef(f_ghz):
    """k_H, alpha_H, k_V, alpha_V по P.838-3, ф. (2)-(3)."""
    x = np.log10(f_ghz)
    out = {}
    for key, t in P838.items():
        s = sum(a * np.exp(-(((x - b) / c) ** 2)) for a, b, c in zip(t["a"], t["b"], t["c"]))
        val = s + t["m"] * x + t["cc"]
        out[key] = 10**val if key.startswith("k") else val
    return out["kH"], out["aH"], out["kV"], out["aV"]


def solve_dz2(v):
    r = {}
    f, R = v["f"], v["R"]
    lam = C_LIGHT / (f * 1e9)
    # 1. Проницаемость воды и множитель Клаузиуса-Моссотти
    e1, e2 = water_eps(f)
    r["eps1"], r["eps2"] = e1, e2
    r["ImK"] = minus_im_K(e1, e2)
    # 3. Удельное затухание для набора R и подгонка gamma = a R^b в логарифмах
    g = np.array([gamma_rain_num(f, x) for x in R_LIST])
    for x, gx in zip(R_LIST, g):
        r[f"gamma_R_{x}"] = gx
    b, lna = np.polyfit(np.log(R_LIST), np.log(g), 1)
    r["a"], r["b"] = np.exp(lna), b
    r["gamma_Rvar_num"] = gamma_rain_num(f, R)
    r["gamma_Rvar_an"] = gamma_rain_an(f, R)
    # 4. Сравнение с P.838-3 и граница приближения Рэлея
    kH, aH, kV, aV = p838_coef(f)
    r["p838_kH"], r["p838_aH"], r["p838_kV"], r["p838_aV"] = kH, aH, kV, aV
    r["gamma_p838_H"] = kH * R**aH
    r["gamma_p838_V"] = kV * R**aV
    r["ratio_p838H_to_rayleigh"] = r["gamma_p838_H"] / r["gamma_Rvar_num"]
    r["m_abs"] = abs(np.sqrt(complex(e1, -e2)))
    r["D_valid_mm"] = 0.5 * lam / (np.pi * r["m_abs"]) * 1e3
    # 5. Облако: K_l = gamma / M
    r["Kl_10"] = gamma_cloud(10, 1.0)
    r["Kl_30"] = gamma_cloud(30, 1.0)
    r["Kl_10_p840"] = kl_p840(10)
    r["Kl_30_p840"] = kl_p840(30)
    r["gamma_cloud"] = gamma_cloud(v["f_cloud"], v["M"])
    return r


T_ICE = 268.15                   # лёд при -5 °C, как в контрольных ответах
RHO_ICE = 917.0                  # плотность льда, кг/м^3 (IAPWS R10-06: 916,72 при 0 °C) [S16]
F_SNOW = 30.0                    # п. 5 считается на 30 ГГц при любом варианте


def ice_eps(f_ghz, T=T_ICE):
    """Проницаемость чистого льда по Мэтцлеру (2006), ф. (5.Q.1)-(5.Q.6) [S15]. Возвращает (eps', eps'')."""
    eps1 = 3.1884 + 9.1e-4 * (T - 273.0)
    th = 300.0 / T - 1.0
    alpha = (0.00504 + 0.0062 * th) * np.exp(-22.1 * th)
    B1, b, B2 = 0.0207, 335.0, 1.16e-11
    beta_m = B1 / T * np.exp(b / T) / (np.exp(b / T) - 1) ** 2 + B2 * f_ghz**2
    dbeta = np.exp(-9.963 + 0.0372 * (T - 273.16))
    eps2 = alpha / f_ghz + (beta_m + dbeta) * f_ghz
    return eps1, eps2


def cm_factor(eps1, eps2):
    """K = (eps - 1) / (eps + 2) для eps = eps' - j eps''."""
    eps = complex(eps1, -eps2)
    return (eps - 1) / (eps + 2)


def solve_dz3(v):
    r = {}
    f = v["f"]
    lam_mm = C_LIGHT / (f * 1e9) * 1e3
    # 1. Множитель K для воды (20 °C) и льда (-5 °C) на частоте f
    ew, ei = water_eps(f), ice_eps(f)
    Kw, Ki = cm_factor(*ew), cm_factor(*ei)
    r["eps_w1"], r["eps_w2"] = ew
    r["eps_i1"], r["eps_i2"] = ei
    r["K2_w"], r["K2_i"] = abs(Kw) ** 2, abs(Ki) ** 2
    r["ImK_w"], r["ImK_i"] = -Kw.imag, -Ki.imag
    # 2. Поглощение на единицу массы: лёд / вода
    r["abs_ratio"] = (r["ImK_i"] / RHO_ICE) / (r["ImK_w"] / RHO_W)
    # 3. Отражаемость снега относительно дождя с тем же водным эквивалентом
    r["Z_ratio"] = r["K2_i"] / r["K2_w"] * (RHO_W / RHO_ICE) ** 2
    r["Z_ratio_dB"] = 10 * np.log10(r["Z_ratio"])
    # 4. Граница Рэлея для льда |m| x = 0,5 и параметр размера градины
    r["m_abs_i"] = abs(np.sqrt(complex(ei[0], -ei[1])))
    r["Dcrit_mm"] = 0.5 * lam_mm / (np.pi * r["m_abs_i"])
    r["x_hail"] = np.pi * v["D_hail"] / lam_mm
    r["mx_hail"] = r["m_abs_i"] * r["x_hail"]
    # 5. Снегопад по методике примера 3.1, P.838-3 на 30 ГГц, вертикальная поляризация
    _, _, kV, aV = p838_coef(F_SNOW)
    r["a"], r["b"] = kV, aV
    r["gR"] = kV * v["S"] ** aV
    r["gs"] = v["K"] * r["gR"]
    path = v["h"] / np.sin(np.radians(v["beta"]))
    r["path_km"] = path
    r["L_snow"] = r["gs"] * path
    r["L_rain_same"] = r["gR"] * path
    return r


R_EARTH = 6371.0                 # средний радиус Земли, км (P.676-13, с. 11) [S4]
LAPSE = 6.5                      # градиент температуры в тропосфере, К/км (P.835-7, ф. (2a)) [S18]
P_EXP = 34.1632 / 6.5            # показатель степени в p(h) (P.835-7, ф. (3a)) [S18]
H_VAP = 2.0                      # масштаб водяного пара, км (P.835-7, ф. (6)) [S18]
H_TROP = 11.0                    # высота тропопаузы, км [S18]


def slant_range(h_km, beta_deg, R=R_EARTH):
    """Наклонная дальность до высоты h над сферической Землёй, ф. (4.12), км."""
    b = np.radians(beta_deg)
    return np.sqrt((R + h_km) ** 2 - (R * np.cos(b)) ** 2) - R * np.sin(b)


def flat_path(h_km, beta_deg):
    """Путь в слое толщиной h для плоской Земли, ф. (4.11), км."""
    return h_km / np.sin(np.radians(beta_deg))


def e_sat(t_c, p_hpa):
    """Давление насыщенного пара над водой с поправкой EF, P.453-14, ф. (9), гПа [S17]."""
    ef = 1 + 1e-4 * (7.2 + p_hpa * (0.0320 + 5.9e-6 * t_c**2))
    return ef * 6.1121 * np.exp((18.678 - t_c / 234.5) * t_c / (t_c + 257.14))


def profile(h_km, T0_c, p0, W):
    """T (К), p (гПа), e (гПа) на высоте h по структуре P.835-7 со своими T0, p0, e0."""
    T0 = T0_c + 273.15
    T = T0 - LAPSE * np.minimum(h_km, H_TROP)
    p = p0 * (T0 / (T0 - LAPSE * np.minimum(h_km, H_TROP))) ** (-P_EXP)
    if np.any(np.asarray(h_km) > H_TROP):
        Tt = T0 - LAPSE * H_TROP
        p = np.where(h_km > H_TROP, p * np.exp(-34.1632 * (h_km - H_TROP) / Tt), p)
    e0 = W * e_sat(T0_c, p0)                      # P.453-14, ф. (8): e = H e_s / 100, W = H/100
    e = e0 * np.exp(-h_km / H_VAP)
    return T, p, e


def refractivity(T, p, e):
    """N = 77,6 Pd/T + 72 e/T + 3,75e5 e/T^2, P.453-14, ф. (2); Pd = P - e. Возвращает (N, N_dry, N_wet)."""
    nd = 77.6 * (p - e) / T
    nw = 72 * e / T + 3.75e5 * e / T**2
    return nd + nw, nd, nw


def solve_dz4(v):
    from scipy.optimize import brentq
    r = {}
    # 1. Наклонная дальность до спутника
    for b in v["betas"]:
        r[f"d_{b}"] = slant_range(v["hsat"], b)
    # 2. Путь в слое: сфера и плоскость, угол 10 % ошибки
    H = v["H"]
    for b in (1, 5, 10):
        r[f"lsph_{b}"] = slant_range(H, b)
        r[f"lflat_{b}"] = flat_path(H, b)
    err = lambda b: flat_path(H, b) / slant_range(H, b) - 1 - 0.10
    r["beta10"] = brentq(err, 0.5, 90)
    # 3. Рефрактивность у земли и на 1 км
    N = {}
    for h in (0.0, 1.0):
        T, p, e = profile(h, v["T0"], v["p0"], v["W"])
        N[h] = refractivity(T, p, e)
        r[f"T_{h:g}"], r[f"p_{h:g}"], r[f"e_{h:g}"] = T, p, e
    r["N0"], r["N0_dry"], r["N0_wet"] = N[0.0]
    r["N1"], r["N1_dry"], r["N1_wet"] = N[1.0]
    r["dNdh"] = r["N1"] - r["N0"]
    r["dNdh_dry"] = r["N1_dry"] - r["N0_dry"]
    r["dNdh_wet"] = r["N1_wet"] - r["N0_wet"]
    # 4. Коэффициент k
    r["k"] = 1 / (1 + R_EARTH * r["dNdh"] * 1e-6)
    r["dNdh_k_inf"] = -1e6 / R_EARTH
    # 5. Радиогоризонт
    r["horizon_km"] = np.sqrt(2 * r["k"] * R_EARTH * v["ha_km"])
    r["horizon_geo_km"] = np.sqrt(2 * R_EARTH * v["ha_km"])
    return r


# Табл. 2 P.676-13 (с. 9-10): линии водяного пара f_i, b1..b6; последняя строка - псевдолиния 1780 ГГц [S4]
P676_H2O = np.array([
    [22.235080, .1079, 2.144, 26.38, .76, 5.087, 1.00],
    [67.803960, .0011, 8.732, 28.58, .69, 4.930, .82],
    [119.995940, .0007, 8.353, 29.48, .70, 4.780, .79],
    [183.310087, 2.273, .668, 29.06, .77, 5.022, .85],
    [321.225630, .0470, 6.179, 24.04, .67, 4.398, .54],
    [325.152888, 1.514, 1.541, 28.23, .64, 4.893, .74],
    [336.227764, .0010, 9.825, 26.93, .69, 4.740, .61],
    [380.197353, 11.67, 1.048, 28.11, .54, 5.063, .89],
    [390.134508, .0045, 7.347, 21.52, .63, 4.810, .55],
    [437.346667, .0632, 5.048, 18.45, .60, 4.230, .48],
    [439.150807, .9098, 3.595, 20.07, .63, 4.483, .52],
    [443.018343, .1920, 5.048, 15.55, .60, 5.083, .50],
    [448.001085, 10.41, 1.405, 25.64, .66, 5.028, .67],
    [470.888999, .3254, 3.597, 21.34, .66, 4.506, .65],
    [474.689092, 1.260, 2.379, 23.20, .65, 4.804, .64],
    [488.490108, .2529, 2.852, 25.86, .69, 5.201, .72],
    [503.568532, .0372, 6.731, 16.12, .61, 3.980, .43],
    [504.482692, .0124, 6.731, 16.12, .61, 4.010, .45],
    [547.676440, .9785, .158, 26.00, .70, 4.500, 1.00],
    [552.020960, .1840, .158, 26.00, .70, 4.500, 1.00],
    [556.935985, 497.0, .159, 30.86, .69, 4.552, 1.00],
    [620.700807, 5.015, 2.391, 24.38, .71, 4.856, .68],
    [645.766085, .0067, 8.633, 18.00, .60, 4.000, .50],
    [658.005280, .2732, 7.816, 32.10, .69, 4.140, 1.00],
    [752.033113, 243.4, .396, 30.86, .68, 4.352, .84],
    [841.051732, .0134, 8.177, 15.90, .33, 5.760, .45],
    [859.965698, .1325, 8.055, 30.60, .68, 4.090, .84],
    [899.303175, .0547, 7.914, 29.85, .68, 4.530, .90],
    [902.611085, .0386, 8.429, 28.65, .70, 5.100, .95],
    [906.205957, .1836, 5.110, 24.08, .70, 4.700, .53],
    [916.171582, 8.400, 1.441, 26.73, .70, 5.150, .78],
    [923.112692, .0079, 10.293, 29.00, .70, 5.000, .80],
    [970.315022, 9.009, 1.919, 25.50, .64, 4.940, .67],
    [987.926764, 134.6, .257, 29.85, .68, 4.550, .90],
    [1780.000000, 17506., .952, 196.3, 2.00, 24.15, 5.00],
])


def gamma_wv(f, T, p_dry, e):
    """Удельное затухание в водяном паре, P.676-13, ф. (1), (2b), (3), (5), (6a), (6b), дБ/км [S4]."""
    fi, b1, b2, b3, b4, b5, b6 = P676_H2O.T
    th = 300.0 / T
    S = b1 * 1e-1 * e * th**3.5 * np.exp(b2 * (1 - th))
    df = b3 * 1e-4 * (p_dry * th**b4 + b5 * e * th**b6)
    df = 0.535 * df + np.sqrt(0.217 * df**2 + 2.1316e-12 * fi**2 / th)
    F = f / fi * (df / ((fi - f) ** 2 + df**2) + df / ((fi + f) ** 2 + df**2))
    return 0.1820 * f * np.sum(S * F)


def atm5(h, v):
    """Профили ДЗ-5: T (К), p (гПа), e (гПа) с тропопаузой h_троп из варианта, ф. (4.1)-(4.7) [S17, S18]."""
    T0 = v["T0"] + 273.15
    hc = np.minimum(h, v["htr"])
    T = T0 - LAPSE * hc
    p = v["p0"] * (T0 / T) ** (-P_EXP)
    Ttr = T0 - LAPSE * v["htr"]
    p = np.where(h > v["htr"], p * np.exp(-34.1632 * (h - v["htr"]) / Ttr), p)
    e0 = v["W"] * e_sat(v["T0"], v["p0"])
    e = e0 * np.exp(-h / v["Hv"])
    return T, p, e


def ltot5(beta_deg, Lgas_zen, Lrain_zen):
    """Суммарные потери L_доп(beta) по закону косеканса, дБ."""
    return (Lgas_zen + Lrain_zen) / np.sin(np.radians(beta_deg))


def solve_dz5(v):
    from scipy.optimize import brentq
    r = {}
    Hv, beta, htop = v["Hv"], v["beta"], 20.0
    sb = np.sin(np.radians(beta))
    # 1. Профили
    r["esat"] = e_sat(v["T0"], v["p0"])
    r["e0"] = v["W"] * r["esat"]
    r["exp"] = P_EXP
    for h in (5.0, v["htr"], 15.0):
        T, p, e = atm5(np.array(h), v)
        r[f"p_{h:g}"] = float(p)
        r[f"T_{h:g}"] = float(T)
    # 2. Нулевая изотерма и влагосодержание
    r["h0"] = max(v["T0"] / LAPSE, 0.0)          # (4.10); при T0 < 0 изотерма ниже земли
    r["S"] = r["e0"] * Hv                         # интеграл e(h) от 0 до бесконечности, гПа*км
    r["S_20"] = r["e0"] * Hv * (1 - np.exp(-htop / Hv))
    # 3. Газ: gamma(h) = gamma0 e(h)/e0
    g = lambda h: v["gamma0"] * np.exp(-h / Hv)
    r["Lgas_an"] = v["gamma0"] * Hv * (1 - np.exp(-htop / Hv)) / sb
    hl = np.arange(0, 20, 1.0)
    r["Lgas_left"] = np.sum(g(hl)) * 1.0 / sb
    r["Lgas_mid"] = np.sum(g(hl + 0.5)) * 1.0 / sb
    ht = np.linspace(0, htop, 201)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    r["Lgas_trap01"] = trap(g(ht), ht) / sb
    for k in ("left", "mid", "trap01"):
        r[f"err_{k}_pct"] = 100 * (r[f"Lgas_{k}"] / r["Lgas_an"] - 1)
    # 4. Дождь: h_R = h0 + 0,36 км (P.839-4) [S20]
    r["hR"] = r["h0"] + 0.36 if v["T0"] > 0 else 0.0
    r["gR"] = v["a"] * v["R"] ** v["b"]
    r["Lrain"] = r["gR"] * r["hR"] / sb
    # 5. Бюджет и минимальный угол места
    r["Ltot"] = r["Lgas_an"] + r["Lrain"]
    zg, zr = r["Lgas_an"] * sb, r["Lrain"] * sb   # зенитные потери
    r["Lgas_zenith"], r["Lrain_zenith"] = zg, zr
    f = lambda b: ltot5(b, zg, zr) - v["margin"]
    if f(90.0) > 0:
        r["beta_min"] = float("nan")      # запаса не хватает даже в зените
    elif f(5.0) <= 0:
        r["beta_min"] = 5.0               # запаса хватает на всём диапазоне 5...90°
    else:
        r["beta_min"] = brentq(f, 5.0, 90.0)
    # 6. gamma_w на 30 ГГц по P.676-13 при T0, p = p0 - e0, e0
    T0 = v["T0"] + 273.15
    r["rho0"] = r["e0"] * 216.7 / T0
    r["gamma_w_30GHz"] = gamma_wv(30.0, T0, v["p0"] - r["e0"], r["e0"])
    r["gamma_ratio"] = r["gamma_w_30GHz"] / v["gamma0"]
    # Для сравнения: пар по P.676-13 на каждой высоте профиля, тот же закон косеканса
    hh = np.linspace(0, htop, 201)
    T, p, e = atm5(hh, v)
    gw = np.array([gamma_wv(30.0, Ti, pi - ei, ei) for Ti, pi, ei in zip(T, p, e)])
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    r["Lw_p676"] = trap(gw, hh) / sb
    r["Hw_eff_p676"] = trap(gw, hh) / r["gamma_w_30GHz"]   # эффективная высота пара по P.676, км
    return r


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
