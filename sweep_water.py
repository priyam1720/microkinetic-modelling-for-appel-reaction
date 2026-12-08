#!/usr/bin/env python3
"""Sweep [water] through the hydrolysis stage and track directionality.

Directionality (net 360 circuits per 100 molecules) = %4m out of the water
stage minus 18.0, because the SOCl2 stage always delivers 2m:3m = 82:18
under Curtin-Hammett control, independent of water.
"""
import numpy as np, csv
from scipy.integrate import solve_ivp

R = 1.98720425864083e-3; kB = 1.380649e-23; h = 6.62607015e-34
T = 298.15
def eyring(g): return (kB * T / h) * np.exp(-g / (R * T))

BARRIER_SETS = {
    "A (3m1->3m = 0.0)": {
        '2m_to_3m': 10.4, '3m_to_2m': 9.9,
        '2m_water_to_2m1_hcl': 5.1, '2m1_hcl_to_2m_water': 0.8,
        '2m1_hcl_to_2m2': 1.7, '2m2_to_2m1_hcl': 14.4, '2m2_to_1m_hcl': 0.6,
        '3m_water_to_3m1_hcl': 2.7, '3m1_hcl_to_3m_water': 0.0,
        '3m1_hcl_to_3m2': 1.7, '3m2_to_3m1_hcl': 14.4, '3m2_to_4m_hcl': 1.6,
    },
    "B (3m1->3m = -1.5)": {
        '2m_to_3m': 10.4, '3m_to_2m': 9.9,
        '2m_water_to_2m1_hcl': 5.1, '2m1_hcl_to_2m_water': 0.8,
        '2m1_hcl_to_2m2': 1.7, '2m2_to_2m1_hcl': 14.4, '2m2_to_1m_hcl': 0.6,
        '3m_water_to_3m1_hcl': 2.7, '3m1_hcl_to_3m_water': -1.5,
        '3m1_hcl_to_3m2': 0.2, '3m2_to_3m1_hcl': 14.4, '3m2_to_4m_hcl': 1.6,
    },
}

SPECIES = ['2m', '3m', '2m1', '2m2', '3m1', '3m2', '1m', '4m', 'water', 'HCl']
A3_FROM_ACTIVATION = 18.0   # % 3m delivered by the SOCl2 stage


def run(barriers, water_M, t_end=1.0e6):
    k = {n: eyring(v) for n, v in barriers.items()}

    def rhs(t, y):
        c2m, c3m, c2m1, c2m2, c3m1, c3m2, c1m, c4m, w, hcl = y
        r1f = k['2m_to_3m'] * c2m;                r1r = k['3m_to_2m'] * c3m
        r2f = k['2m_water_to_2m1_hcl'] * c2m * w; r2r = k['2m1_hcl_to_2m_water'] * c2m1 * hcl
        r3f = k['2m1_hcl_to_2m2'] * c2m1 * hcl;   r3r = k['2m2_to_2m1_hcl'] * c2m2
        r4f = k['2m2_to_1m_hcl'] * c2m2
        r5f = k['3m_water_to_3m1_hcl'] * c3m * w; r5r = k['3m1_hcl_to_3m_water'] * c3m1 * hcl
        r6f = k['3m1_hcl_to_3m2'] * c3m1 * hcl;   r6r = k['3m2_to_3m1_hcl'] * c3m2
        r7f = k['3m2_to_4m_hcl'] * c3m2
        return [-r1f + r1r - r2f + r2r,
                +r1f - r1r - r5f + r5r,
                +r2f - r2r - r3f + r3r,
                +r3f - r3r - r4f,
                +r5f - r5r - r6f + r6r,
                +r6f - r6r - r7f,
                +r4f,
                +r7f,
                -r2f + r2r - r5f + r5r,
                (+r2f - r2r) - (r3f - r3r) + r4f + (+r5f - r5r) - (r6f - r6r) + r7f]

    y0 = np.array([3.50e-3, 1.50e-3, 0, 0, 0, 0, 0, 0, water_M, 0.0])
    sol = solve_ivp(rhs, (0, t_end), y0, method="BDF", rtol=1e-8, atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y[:, -1]
    d = dict(zip(SPECIES, y))
    # how much catalyst is still stuck in intermediates?
    unconverted = d['2m'] + d['3m'] + d['2m1'] + d['2m2'] + d['3m1'] + d['3m2']
    tot = d['1m'] + d['4m']
    pct4 = 100 * d['4m'] / tot if tot else float('nan')
    return pct4, unconverted / 5.0e-3, d['1m'], d['4m']


rows = []
waters = [round(x, 4) for x in np.arange(0.050, 0.0049, -0.001)]
for label, bars in BARRIER_SETS.items():
    for wM in waters:
        pct4, leftover, c1m, c4m = run(bars, wM)
        rows.append((label, wM, pct4, pct4 - A3_FROM_ACTIVATION, leftover,
                     c1m * 1e3, c4m * 1e3))

with open("sweep_water.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["barrier_set", "water_M", "pct_4m_after_water",
                "directionality_pct", "fraction_unconverted",
                "conc_1m_mM", "conc_4m_mM"])
    w.writerows(rows)

for label in BARRIER_SETS:
    sub = [r for r in rows if r[0] == label]
    print(f"\n{label}")
    print(f"{'[water] M':>10} {'%4m':>8} {'direction %':>12} {'unconv':>10}")
    for _, wM, p4, dr, lo, c1, c4 in sub:
        if abs(wM * 1000 - round(wM * 1000)) < 1e-9 and (round(wM * 1000) % 5 == 0):
            print(f"{wM:>10.3f} {p4:>8.2f} {dr:>12.2f} {lo:>10.2e}")
    d = [r[3] for r in sub]
    print(f"  range over full sweep: {min(d):.2f} to {max(d):.2f} %")
print("\nwrote sweep_water.csv")
