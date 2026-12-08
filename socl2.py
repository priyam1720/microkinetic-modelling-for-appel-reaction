#!/usr/bin/env python3
"""
Microkinetic model -- STEP 1: SOCl2 activation (with SO2 + HCl byproducts)

Network:
    1m <=> 4m
    1m + socl2 -> SO2 + HCl + 2m   (irreversible)
    4m + socl2 -> SO2 + HCl + 3m   (irreversible)

Fast 1m<=>4m with slow, irreversible activation => Curtin-Hammett control:
the 2m:3m ratio is set by the two activation transition states.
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
# only 1m <=> 4m is reversible; the two activations are irreversible
BARRIERS = {
    '1c_to_4c': 21.8,
    '4c_to_1c': 20.1,
    '1c_socl2_to_2c': 26.8,
    '4c_socl2_to_3c': 26.0,
}

# ---- initial concentrations (M) ----
C0 = {
    '1m': 4.73e-3, '4m': 0.27e-3, '2m': 0.0, '3m': 0.0,
    'socl2': 5e-2,   # 0.050 M
    'SO2': 0.0, 'HCl': 0.0,
}

# ---- solver ----
T_END = 1.0e19; NPTS = 300; METHOD = "BDF"; RTOL = 1e-9; ATOL = 1e-12

def eyring(g, T): return (kB * T / h) * np.exp(-g / (R * T))
k = {name: eyring(v, T) for name, v in BARRIERS.items()}

species = ['1m', '4m', '2m', '3m', 'socl2', 'SO2', 'HCl']
idx = {s: i for i, s in enumerate(species)}
y0 = np.array([C0[s] for s in species], dtype=float)

# ---- ODE system ----
def rhs(t, y):
    c1, c4, c2, c3, s, so2, hcl = y

    # 1m <=> 4m
    r1f = k['1c_to_4c'] * c1
    r1r = k['4c_to_1c'] * c4

    # 1m + socl2 -> SO2 + HCl + 2m   (irreversible)
    r2f = k['1c_socl2_to_2c'] * c1 * s

    # 4m + socl2 -> SO2 + HCl + 3m   (irreversible)
    r3f = k['4c_socl2_to_3c'] * c4 * s

    dc1  = -r1f + r1r - r2f
    dc4  = +r1f - r1r - r3f
    dc2  = +r2f
    dc3  = +r3f
    ds   = -r2f - r3f
    dso2 = +r2f + r3f
    dhcl = +r2f + r3f

    return [dc1, dc4, dc2, dc3, ds, dso2, dhcl]

t_eval = np.concatenate(([0.0], np.logspace(-8, np.log10(T_END), NPTS)))
sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), y0, method=METHOD,
                t_eval=t_eval, rtol=RTOL, atol=ATOL)
if not sol.success:
    raise RuntimeError(f"ODE solver failed: {sol.message}")

# ---- extract ----
c1 = sol.y[idx['1m']]; c4 = sol.y[idx['4m']]
c2 = sol.y[idx['2m']]; c3 = sol.y[idx['3m']]
s  = sol.y[idx['socl2']]; so2 = sol.y[idx['SO2']]; hcl = sol.y[idx['HCl']]

# zero out numerical dust
floor = 1e-12
for arr in (c1, c4, c2, c3, s, so2, hcl):
    arr[np.abs(arr) < floor] = 0.0

cat_total = c1 + c4 + c2 + c3
cat_total_0 = C0['1m'] + C0['4m'] + C0['2m'] + C0['3m']

# ---- CSV: time course ----
with open("output/socl2_bp_timecourse.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s","1c_M","4c_M","2c_M","3c_M","socl2_M","SO2_M","HCl_M","cat_total_M"])
    for i, t in enumerate(sol.t):
        w.writerow([t, c1[i], c4[i], c2[i], c3[i], s[i], so2[i], hcl[i], cat_total[i]])

# ---- CSV: rate constants ----
with open("output/socl2_bp_rate_constants.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "barrier_kcal_per_mol", "k"])
    for name in BARRIERS: w.writerow([name, BARRIERS[name], k[name]])

# ---- summary ----
with open("output/socl2_bp_summary.txt", "w") as f:
    f.write("Microkinetic model summary -- STEP 1: SOCl2 activation (SO2 + HCl byproducts)\n")
    f.write("="*76 + "\n\n")
    f.write("Reaction network:\n")
    f.write("1m <=> 4m\n1c + socl2 -> SO2 + HCl + 2m\n4c + socl2 -> SO2 + HCl + 3m\n\n")
    f.write(f"Temperature (K): {T}\n\nInitial concentrations (M):\n")
    for sp in species: f.write(f"  {sp:>6s} : {C0[sp]:.8e}\n")
    f.write("\nRate constants:\n")
    for name in BARRIERS: f.write(f"  {name:>18s} : barrier = {BARRIERS[name]:6.2f} kcal/mol, k = {k[name]:.6e}\n")
    f.write("\nFinal concentrations (M):\n")
    for nm, arr in [('1m',c1),('4m',c4),('2m',c2),('3m',c3),('socl2',s),('SO2',so2),('HCl',hcl)]:
        f.write(f"  {nm:>6s} : {arr[-1]:.8e}\n")
    denom = c3[-1] if c3[-1] != 0 else float('nan')
    f.write(f"\nProduct ratio 2m:3m = {c2[-1]/denom:.3f}\n\n")
    f.write(f"Initial total catalyst (M): {cat_total_0:.8e}\n")
    f.write(f"Final total catalyst   (M): {cat_total[-1]:.8e}\n")
    f.write(f"Catalyst mass balance error: {abs(cat_total[-1]-cat_total_0):.3e}\n")

# ---- plot ----
fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
for arr, lb in [(c1,'1m'),(c4,'4m'),(c2,'2m'),(c3,'3m')]:
    axes[0].plot(sol.t, arr*1e3, label=lb, lw=2)
axes[0].set_ylabel("Concentration (mM)"); axes[0].legend()
axes[0].set_title("Step 1: SOCl2 activation -- species vs time"); axes[0].grid(True, alpha=0.3)
for arr, lb, col in [(s,'socl2','black'),(so2,'SO2','tab:blue'),(hcl,'HCl','tab:red')]:
    axes[1].plot(sol.t, arr*1e3, label=lb, lw=2, color=col)
axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Concentration (mM)")
axes[1].set_title("SOCl2, SO2, HCl vs time"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[0].set_xscale("symlog", linthresh=1e-8); axes[1].set_xscale("symlog", linthresh=1e-8)
plt.tight_layout(); plt.savefig("output/socl2_bp_model.png", dpi=200, bbox_inches="tight"); plt.show()

print("Done. 2m:3m =", round(c2[-1]/c3[-1],3) if c3[-1] else "NA")
print("Files: output/socl2_bp_{timecourse.csv,rate_constants.csv,summary.txt,model.png}")
