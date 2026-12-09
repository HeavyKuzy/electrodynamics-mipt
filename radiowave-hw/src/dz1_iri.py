"""ДЗ-1, п. 4а: профили Ne(h) по модели IRI-2020 (Москва, 15.06.2023, день и ночь).

Нужен пакет iri2020 (https://github.com/space-physics/iri2020) и компилятор Fortran.
Готовые профили уже лежат в results/dz1_iri2020_moscow_*.csv, перезапуск не обязателен.
Те же параметры можно ввести вручную в форму CCMC: https://ccmc.gsfc.nasa.gov/instantrun/iri
"""
import csv

import iri2020

from solution import ROOT

LAT, LON = 55.75, 37.62                       # Москва
TIMES = {"day": "2023-06-15T09:30",           # ~12 ч местного солнечного времени
         "night": "2023-06-15T21:30"}         # ~00 ч местного солнечного времени

for name, t in TIMES.items():
    r = iri2020.IRI(t, (60, 600, 1), LAT, LON)
    h = r.alt_km.values
    ne = r.ne.values.squeeze()
    te = r.Te.values.squeeze()
    with open(ROOT / "results" / f"dz1_iri2020_moscow_{name}.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["h_km", "Ne_m3", "Te_K"])
        for a, b, c in zip(h, ne, te):
            w.writerow([int(a), f"{b:.4e}", f"{c:.0f}"])
    print(name, r.attrs)
