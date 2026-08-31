#!/usr/bin/env python3
"""
Microkinetic model -- hydrolysis half, full mechanism, all steps reversible

Network:
    2m <=> 3m
    2m  + water <=> 2m1 + HCl
    2m1 + HCl   <=> 2m2
    2m2         -> 1m  + HCl (irreversible)
    3m  + water <=> 3m1 + HCl
    3m1 + HCl   <=> 3m2
    3m2         -> 4m  + HCl (irreversible)

Units: concentration M, time s, barriers kcal/mol.
"""

from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import csv

Path("output").mkdir(parents=True, exist_ok=True)

# ---- constants ----
R = 1.98720425864083e-3; kB = 1.380649e-23; h = 6.62607015e-34
T = 298.15

# ---- barriers (kcal/mol) ----
BARRIERS = {
    '2m_to_3m':              10.4,
    '3m_to_2m':               9.9,
    '2m_water_to_2m1_hcl':    5.1,
    '2m1_hcl_to_2m_water':    0.8,
    '2m1_hcl_to_2m2':         1.7,
    '2m2_to_2m1_hcl':        14.4,
    '2m2_to_1m_hcl':          0.6,
    '3m_water_to_3m1_hcl':    2.7,
    '3m1_hcl_to_3m_water':   -1.5,
    '3m1_hcl_to_3m2':         0.2,
    '3m2_to_3m1_hcl':        14.4,
    '3m2_to_4m_hcl':          1.6,
}

# ---- initial concentrations (M) ----
C0 = {
    '2m': 3.50e-3, '3m': 1.50e-3, '2m1': 0.0, '2m2': 0.0,
    '3m1': 0.0, '3m2': 0.0, '1m': 0.0, '4m': 0.0,
    'water': 5e-2, 'HCl': 0.0,
}

# ---- solver ----
T_END = 1.0e6; NPTS = 600; METHOD = "BDF"; RTOL = 1e-8; ATOL = 1e-14

def eyring(g, T): return (kB * T / h) * np.exp(-g / (R * T))
k = {name: eyring(v, T) for name, v in BARRIERS.items()}

species = ['2m', '3m', '2m1', '2m2', '3m1', '3m2', '1m', '4m', 'water', 'HCl']
idx = {s: i for i, s in enumerate(species)}
y0 = np.array([C0[s] for s in species], dtype=float)

# ---- ODE system ----
def rhs(t, y):
    c2m, c3m, c2m1, c2m2, c3m1, c3m2, c1m, c4m, w, hcl = y
    r1f = k['2m_to_3m'] * c2m;  r1r = k['3m_to_2m'] * c3m
    r2f = k['2m_water_to_2m1_hcl'] * c2m * w; r2r = k['2m1_hcl_to_2m_water'] * c2m1 * hcl
    r3f = k['2m1_hcl_to_2m2'] * c2m1 * hcl;   r3r = k['2m2_to_2m1_hcl'] * c2m2
    r4f = k['2m2_to_1m_hcl'] * c2m2
    r5f = k['3m_water_to_3m1_hcl'] * c3m * w; r5r = k['3m1_hcl_to_3m_water'] * c3m1 * hcl
    r6f = k['3m1_hcl_to_3m2'] * c3m1 * hcl;   r6r = k['3m2_to_3m1_hcl'] * c3m2
    r7f = k['3m2_to_4m_hcl'] * c3m2
    dc2m  = -r1f + r1r - r2f + r2r
    dc3m  = +r1f - r1r - r5f + r5r
    dc2m1 = +r2f - r2r - r3f + r3r
    dc2m2 = +r3f - r3r - r4f
    dc3m1 = +r5f - r5r - r6f + r6r
    dc3m2 = +r6f - r6r - r7f
    dc1m  = +r4f
    dc4m  = +r7f
    dw    = -r2f + r2r - r5f + r5r
    dhcl  = (+r2f - r2r) - (r3f - r3r) + r4f + (+r5f - r5r) - (r6f - r6r) + r7f
    return [dc2m, dc3m, dc2m1, dc2m2, dc3m1, dc3m2, dc1m, dc4m, dw, dhcl]

t_eval = np.concatenate(([0.0], np.logspace(-9, np.log10(T_END), NPTS)))
sol = solve_ivp(rhs, (0, T_END), y0, method=METHOD, t_eval=t_eval, rtol=RTOL, atol=ATOL)
if not sol.success:
    raise RuntimeError(f"ODE solver failed: {sol.message}")

arrs = {s: sol.y[idx[s]] for s in species}
floor = 1e-12
for s in species:
    arrs[s][np.abs(arrs[s]) < floor] = 0.0

cat_species = ['2m', '3m', '2m1', '2m2', '3m1', '3m2', '1m', '4m']
cat_total = sum(arrs[s] for s in cat_species)
cat_total_0 = sum(C0[s] for s in cat_species)

# ---- CSV: time course ----
with open("output/hydrolysis_rev_timecourse.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s"] + [f"{s}_M" for s in species] + ["cat_total_M"])
    for i, t in enumerate(sol.t):
        w.writerow([t] + [arrs[s][i] for s in species] + [cat_total[i]])

# ---- CSV: rate constants ----
with open("output/hydrolysis_rev_rate_constants.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "barrier_kcal_per_mol", "k"])
    for name in BARRIERS:
        w.writerow([name, BARRIERS[name], k[name]])

# ---- summary ----
with open("output/hydrolysis_rev_summary.txt", "w") as f:
    f.write("Microkinetic model summary -- hydrolysis, all steps reversible\n")
    f.write("=" * 61 + "\n\n")
    f.write("Reaction network:\n")
    f.write("2m <=> 3m\n2m  + water <=> 2m1 + HCl\n2m1 + HCl   <=> 2m2\n2m2         -> 1m  + HCl\n")
    f.write("3m  + water <=> 3m1 + HCl\n3m1 + HCl   <=> 3m2\n3m2         -> 4m  + HCl\n\n")
    f.write(f"Temperature (K): {T}\n\nInitial concentrations (M):\n")
    for s in species: f.write(f"  {s:>6s} : {C0[s]:.8e}\n")
    f.write("\nRate constants:\n")
    for name in BARRIERS: f.write(f"  {name:>22s} : barrier = {BARRIERS[name]:6.2f} kcal/mol, k = {k[name]:.6e}\n")
    f.write("\nFinal concentrations (M):\n")
    for s in species: f.write(f"  {s:>6s} : {arrs[s][-1]:.8e}\n")
    if arrs['4m'][-1] > 0:
        f.write(f"\nProduct ratio 1m:4m = {arrs['1m'][-1]/arrs['4m'][-1]:.3f}\n")
    f.write(f"\nInitial total catalyst (M): {cat_total_0:.8e}\n")
    f.write(f"Final total catalyst   (M): {cat_total[-1]:.8e}\n")
    f.write(f"Catalyst mass balance error: {abs(cat_total[-1]-cat_total_0):.3e}\n")

# =========================
# Plot  (3 panels, zoomed time axis, legend outside top panel)
# =========================
tt = sol.t[1:]                      # drop t=0 so the log axis works

# auto-detect the settling time to zoom the x-axis to where things change
active = np.zeros_like(sol.t, dtype=bool)
for s in cat_species:
    active |= np.abs(arrs[s] - arrs[s][-1]) > 5e-6
t_set = sol.t[active].max() if active.any() else 1e-6
x_right = min(max(t_set * 5, 1e-6), T_END)

fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

# panel 1 -- main species
for s in ['2m', '3m', '1m', '4m']:
    axes[0].plot(tt, arrs[s][1:] * 1e3, label=s, lw=2.2)
axes[0].set_ylabel("Concentration (mM)")
axes[0].set_title("Main species")
axes[0].grid(True, alpha=0.3)
axes[0].legend(ncol=1, loc='center left', bbox_to_anchor=(1.005, 0.5), framealpha=0.9)

# panel 2 -- intermediates (their own y-scale)
for s in ['2m1', '2m2', '3m1', '3m2']:
    axes[1].plot(tt, arrs[s][1:] * 1e3, label=s, lw=2.0, ls='--')
axes[1].set_ylabel("Concentration (mM)")
axes[1].set_title("Intermediates")
axes[1].grid(True, alpha=0.3)
axes[1].legend(ncol=4)

# panel 3 -- reagents
axes[2].plot(tt, arrs['water'][1:] * 1e3, color='black',  lw=2, label='water')
axes[2].plot(tt, arrs['HCl'][1:]   * 1e3, color='tab:red', lw=2, label='HCl')
axes[2].set_ylabel("Concentration (mM)")
axes[2].set_title("Water and HCl")
axes[2].set_xlabel("Time (s)")
axes[2].grid(True, alpha=0.3)
axes[2].legend()

axes[2].set_xscale("log")
axes[2].set_xlim(1e-9, x_right)     # zoom to the active window

plt.tight_layout()
plt.savefig("output/hydrolysis_rev_model.png", dpi=200, bbox_inches="tight")
plt.show()

print("Done.  1m:4m =", round(arrs['1m'][-1]/arrs['4m'][-1], 3))
print("Files: output/hydrolysis_rev_{timecourse.csv,rate_constants.csv,summary.txt,model.png}")
