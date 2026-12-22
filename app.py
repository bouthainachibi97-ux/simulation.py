import numpy as np
import streamlit as st
from simulation import (
    build_plume_flux,
    calibrate_crust_model,
    forward_crust_model,
    plot_calibration_fit,
    plot_forward_diagnostics,
    save_simulation_outputs,
)

st.set_page_config(page_title="Project B Crust Simulator", layout="wide")
st.title("Project B — Icy-Moon Crust Evolution & Calibration")

t = np.linspace(0.0, 1000.0, 400)
flux_sim = build_plume_flux(t, noise_std=0.004, seed=42)
baseline_params = np.array([0.005, 0.58, 0.14, 360.0, 420.0, 1.45])

df = save_simulation_outputs(t, flux_sim, baseline_params, "project_b_crust_simulation.csv")
plot_forward_diagnostics(t, df, "project_b_crust_simulation.png")
st.image("project_b_crust_simulation.png", use_container_width=True)

rng = np.random.default_rng(101)
flux_clean = build_plume_flux(t, noise_std=0.0, seed=42)
true_params = np.array([0.0045, 0.60, 0.15, 340.0, 450.0, 1.40])
_, _, sig_true, k_true = forward_crust_model(t, true_params, flux_clean)

idx = np.arange(0, t.size, 10)
t_obs, flux_obs = t[idx], flux_clean[idx]
sig_obs = np.clip(sig_true[idx] + rng.normal(0.0, 18.0, size=idx.size), 0.0, None)
k_obs = np.clip(k_true[idx] + rng.normal(0.0, 0.045, size=idx.size), 0.01, None)

p0 = np.array([0.006, 0.50, 0.20, 450.0, 350.0, 1.0])
cal = calibrate_crust_model(t_obs, flux_obs, sig_obs, k_obs, p0)

plot_calibration_fit(
    t, flux_clean, sig_true, k_true, t_obs, sig_obs, k_obs,
    cal["fitted_params"], cal["rmse_strength_kpa"], cal["rmse_k_eff"],
    "project_b_calibration_fit.png",
)
st.image("project_b_calibration_fit.png", use_container_width=True)
st.dataframe(df.tail(10), use_container_width=True)
