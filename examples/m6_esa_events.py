from conjunction_toolkit.cdm import *
from conjunction_toolkit.resources_handler import *

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

n_candidates = 10

data_path = get_resources_path()
esa_data = get_esa_file(data_path)
candidates = get_esa_candidates(
    esa_data,
    n_candidates,
    show=False,
).head(n_candidates)
candidates = clean_esa_events(candidates, 1e-2)

computed_pocs = []
reported_pocs = []
labels = []

for row_index, esa_event in candidates.iterrows():
    event, time_to_tca = esa_event_to_cdm(esa_event)

    computed_poc = float(event.poc)
    reported_poc = float(event.poc_reported)

    computed_pocs.append(computed_poc)
    reported_pocs.append(reported_poc)

    event_id = esa_event.get("event_id", row_index)
    labels.append(str(int(event_id)))

x = np.arange(len(candidates))
abs_err = np.abs(np.array(computed_pocs) - np.array(reported_pocs))
rel_err = np.abs(np.array(computed_pocs) - np.array(reported_pocs))/np.array(computed_pocs)
'''
fig, ax = plt.subplots(figsize=(12, 6))

ax.semilogy(
    x,
    computed_pocs,
    "o-",
    linewidth=1.5,
    markersize=6,
    label="Computed PoC (Foster)",
)

ax.semilogy(
    x,
    reported_pocs,
    "s--",
    linewidth=1.5,
    markersize=6,
    label="ESA reported PoC",
)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_xlabel("ESA event ID")
ax.set_ylabel("Probability of collision")
ax.set_title("Computed versus ESA-reported collision probability")
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend()

fig.tight_layout()


fig, ax = plt.subplots(figsize=(12, 6))

ax.semilogy(
    x,
    abs_err,
    "o",
    linewidth=1.5,
    markersize=6,
    label="Absolute Error",
)

ax.semilogy(
    x,
    rel_err,
    "s",
    linewidth=1.5,
    markersize=6,
    label="Relative Error",
)

ax.hlines(1e-2, x.min(), x.max(), 'black') 

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_xlabel("ESA event ID")
ax.set_ylabel("Error")
ax.set_title("Computed versus ESA-reported collision probability: Error")
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend()

fig.tight_layout()

plt.show()
'''

selected_event = 4
candidate = candidates.iloc[selected_event]
event, _ = esa_event_to_cdm(candidate)
# event.plot()
print("\n")
print("\n")
event.event_summary()
print("\n")
print("\n")


from m4_sensitivity_analysis import sensitivity_analysis_dist_vs_var
'''

analysis_mixed = sensitivity_analysis_dist_vs_var(hbr=event.hbr, 
                                 covariance=event.covariance_enc, 
                                 mu_direction=event.miss_vector/event.miss_distance, 
                                 d_max=event.miss_distance*2, 
                                 s_min=0.1, 
                                 s_max=10.0)

sigmas = event.covariance_enc.get_eig()
sigma_1 = np.sqrt(sigmas[0])
sigma_2 = np.sqrt(sigmas[1])

s_peak_approx = (analysis_mixed["mu"]/ (np.sqrt(2.0) * sigma_2))
valid = ((s_peak_approx >= analysis_mixed["s"].min()) & (s_peak_approx <= analysis_mixed["s"].max()))
true_peak_indices = np.argmax(analysis_mixed["poc"], axis=0)
s_peak_foster = analysis_mixed["s"][true_peak_indices]
interior_peak = ((true_peak_indices > 0) & (true_peak_indices < len(analysis_mixed["s"]) - 1))
poc_plot = np.ma.masked_less_equal(analysis_mixed["poc"], 0.0)
poc_plot = np.maximum(poc_plot, np.finfo(float).tiny)

fig_map = plt.figure(2, [10, 6])
ax = plt.axes()
mesh = plt.pcolormesh(analysis_mixed["mu"], analysis_mixed["s"], poc_plot, 
            norm=LogNorm(vmin=1e-16, 
                            vmax=poc_plot.max()), 
            cmap='viridis', 
            shading='auto')
colorbar = fig_map.colorbar(mesh)
colorbar.set_label(r"Probability of collision $P_c$ [-]", fontsize=18)
ax.set_yscale("log")
ax.set_xlabel("Miss distance [m]", fontsize=18)
ax.set_ylabel(r"Uncertainty scale $s$ ($P_s=s^2P_0$) [-]", fontsize=18)
ax.set_title("Foster collision-risk sensitivity", fontsize=20)
# ax.plot(analysis_mixed["mu"][valid], s_peak_approx[valid], "w--", linewidth=2, label="Dilution Ridge (Approx)")
ax.plot(analysis_mixed["mu"][interior_peak], s_peak_foster[interior_peak], 'r--', linewidth=2, label="Dilution Ridge (Foster)")

contour_levels = np.array([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1])

contours = ax.contour(analysis_mixed["mu"], analysis_mixed["s"], poc_plot,
    levels=contour_levels, colors="cyan", linewidths=1, alpha=0.9)
ax.clabel(contours, inline=True, fontsize=12, fmt=lambda value: f"{value:.0e}")

ax.plot(event.miss_distance, 1.0, "ko", markersize=6, label=f"Nominal (PoC: {event.poc:.2e})")
ax.legend(fontsize=18)
ax.tick_params(axis="both", which="major", labelsize=15)
plt.show()
'''









