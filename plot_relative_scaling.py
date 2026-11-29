"""
Generate clean relative Sionna RT scaling plot from measured timings.
Outputs: sionna_rt_relative_scaling.pdf and sionna_rt_relative_scaling.png
"""

import numpy as np
import matplotlib.pyplot as plt

user_counts = np.array([25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 50000, 100000])
means = np.array([0.131, 0.151, 0.269, 0.572, 1.138, 2.274, 5.467, 11.128, 22.847, 239.121, 510.093])
stds = np.array([0.028, 0.005, 0.030, 0.022, 0.041, 0.119, 0.226, 0.465, 1.124, 178.688, 402.341])

ref_idx = 2  # Normalize to |U| = 100 (0.269 s)
rel_means = means / means[ref_idx]
rel_stds = stds / means[ref_idx]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(6.0, 3.6))

ax.errorbar(
    user_counts,
    rel_means,
    yerr=rel_stds,
    fmt="o-",
    color="#1f77b4",
    linewidth=2,
    markersize=5.5,
    capsize=3.5,
    elinewidth=1.2,
)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"Number of Receiver Locations $|\mathcal{U}|$", fontsize=11)
ax.set_ylabel(r"Relative Ray-Tracing Time ($\times\, T_{100}$)", fontsize=11)
ax.set_title(r"Ray-Tracing Cost Scaling in Sionna RT (Étoile, 28 GHz)", fontsize=11.5, pad=10)
ax.grid(True, which="major", linestyle="--", alpha=0.35)
ax.grid(True, which="minor", linestyle=":", alpha=0.18)

plt.tight_layout()
plt.savefig("sionna_rt_relative_scaling.pdf")
plt.savefig("sionna_rt_relative_scaling.png", dpi=220)
print("Saved sionna_rt_relative_scaling.pdf and sionna_rt_relative_scaling.png")
