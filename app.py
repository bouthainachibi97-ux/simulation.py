"""
Project B (LTU Kiruna) - Coupled Icy-Moon Crust Evolution & Calibration Prototype.

Models pulsed volatile deposition/sublimation, porosity compaction, effective
mechanical strength (Gibson-Ashby-like scaling), and effective thermal
conductivity, then calibrates parameters against noisy observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


def build_plume_flux(t: np.ndarray, noise_std: float = 0.004, seed: int = 42) -> np.ndarray:
    """Generate a dimensionless volatile deposition/plume flux time series."""
    rng = np.random.default_rng(seed)
    base_flux = 0.018
    pulse_1 = 0.035 * np.exp(-((t - 320.0) / 70.0) ** 2)
    pulse_2 = 0.025 * np.exp(-((t - 740.0) / 90.0) ** 2)
    noise = rng.normal(0.0, noise_std, size=t.size)
    return np.clip(base_flux + pulse_1 + pulse_2 + noise, 0.0, None)


def forward_crust_model(
    t: np.ndarray,
    params: np.ndarray,
    flux: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Coupled forward model for icy-moon volatile crust evolution.

    Parameters
    ----------
    params : array-like of shape (6,)
        [sublimation_rate, phi_0, phi_inf, tau_comp, sigma_0, k_scale]

    Returns
    -------
    h : crust thickness (um)
    porosity : dimensionless porosity fraction
    strength_kpa : effective mechanical strength (kPa)
    k_eff : effective thermal conductivity (W/m*K)
    """
    sublimation_rate, phi_0, phi_inf, tau_comp, sigma_0, k_scale = params
    dt = np.diff(t, prepend=t[0])

    h = np.zeros_like(t, dtype=float)
    for i in range(1, t.size):
        h[i] = max(0.0, h[i - 1] + (flux[i] - sublimation_rate) * dt[i])

    porosity = np.clip(phi_inf + (phi_0 - phi_inf) * np.exp(-t / tau_comp), 0.05, 0.80)
    strength_kpa = sigma_0 * ((1.0 - porosity) ** 2.1) * (1.0 - np.exp(-h / 6.0))
    k_eff = 0.08 + k_scale * ((1.0 - porosity) ** 1.8) * (1.0 - np.exp(-h / 8.0))
    return h, porosity, strength_kpa, k_eff


def calibrate_crust_model(
    t_obs: np.ndarray,
    flux_obs: np.ndarray,
    sig_obs: np.ndarray,
    k_obs: np.ndarray,
    p0: np.ndarray,
) -> dict:
    """
    Jointly calibrate model parameters against mechanical strength and thermal
    conductivity observations using bounded Trust Region Reflective least squares.
    """
    sig_scale = max(float(np.std(sig_obs)), 1.0)
    k_scale_norm = max(float(np.std(k_obs)), 1e-3)

    lower_bounds = np.array([0.0, 0.25, 0.05, 50.0, 100.0, 0.2])
    upper_bounds = np.array([0.02, 0.85, 0.45, 1500.0, 1200.0, 4.0])
    p0_clipped = np.clip(p0, lower_bounds + 1e-6, upper_bounds - 1e-6)

    def residuals(params: np.ndarray) -> np.ndarray:
        _, _, sig_pred, k_pred = forward_crust_model(t_obs, params, flux_obs)
        r_sig = (sig_pred - sig_obs) / sig_scale
        r_k = (k_pred - k_obs) / k_scale_norm
        return np.concatenate([r_sig, r_k])

    res = least_squares(
        residuals,
        p0_clipped,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
    )

    _, _, sig_fit, k_fit = forward_crust_model(t_obs, res.x, flux_obs)
    rmse_sig = float(np.sqrt(np.mean((sig_fit - sig_obs) ** 2)))
    rmse_k = float(np.sqrt(np.mean((k_fit - k_obs) ** 2)))

    # Approximate 1-sigma parameter uncertainties from Jacobian
    n_obs = res.fun.size
    n_params = res.x.size
    dof = max(n_obs - n_params, 1)
    s2 = float(np.sum(res.fun ** 2)) / dof
    jtj = res.jac.T @ res.jac
    try:
        cov = np.linalg.pinv(jtj) * s2
        param_std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        param_std = np.full(n_params, np.nan)

    return {
        "fitted_params": res.x,
        "param_std": param_std,
        "rmse_strength_kpa": rmse_sig,
        "rmse_k_eff": rmse_k,
        "converged": bool(res.success),
        "result": res,
    }


def save_simulation_outputs(t: np.ndarray, flux: np.ndarray, params: np.ndarray, csv_path: str) -> pd.DataFrame:
    """Run forward simulation and save time-series CSV."""
    h, porosity, strength_kpa, k_eff = forward_crust_model(t, params, flux)
    roughness = 0.15 + 0.55 * (flux / (np.max(flux) + 1e-9)) * (porosity / max(porosity[0], 1e-9))

    df = pd.DataFrame(
        {
            "t_norm": t,
            "volatile_flux_um_per_step": flux,
            "crust_thickness_um": h,
            "porosity_frac": porosity,
            "effective_strength_kpa": strength_kpa,
            "thermal_conductivity_W_mK": k_eff,
            "roughness_index": roughness,
        }
    )
    df.to_csv(csv_path, index=False)
    return df


def plot_forward_diagnostics(t: np.ndarray, df: pd.DataFrame, out_path: str) -> None:
    """Plot 2x2 diagnostic figure for the forward simulation."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=160)
    fig.suptitle(
        "Project B (LTU Kiruna): Cryogenic Volatile Crust Evolution & Mechanics Model",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(t, df["volatile_flux_um_per_step"], color="#2b6cb0", lw=1.3, label="Deposition Flux")
    ax.set_title("Volatile Deposition / Plume Flux")
    ax.set_xlabel("Dimensionless Time")
    ax.set_ylabel("Flux (um / step)")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[0, 1]
    ax.plot(t, df["crust_thickness_um"], color="#1a365d", lw=2.0, label="Crust Thickness h(t)")
    ax2 = ax.twinx()
    ax2.plot(t, df["porosity_frac"] * 100.0, color="#c05621", lw=1.5, ls="--", label="Porosity (%)")
    ax.set_title("Thickness & Compaction Porosity")
    ax.set_xlabel("Dimensionless Time")
    ax.set_ylabel("Thickness (um)", color="#1a365d")
    ax2.set_ylabel("Porosity (%)", color="#c05621")

    ax = axes[1, 0]
    sig = df["effective_strength_kpa"].to_numpy()
    ax.plot(t, sig, color="#2f855a", lw=2.0)
    ax.fill_between(t, sig * 0.9, sig * 1.1, color="#2f855a", alpha=0.15, label="+/-10% Lab Uncertainty")
    ax.set_title("Effective Crust Mechanical Strength")
    ax.set_xlabel("Dimensionless Time")
    ax.set_ylabel("Strength (kPa)")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1, 1]
    sc = ax.scatter(
        df["porosity_frac"] * 100.0,
        df["thermal_conductivity_W_mK"],
        c=t,
        cmap="viridis",
        s=14,
        alpha=0.85,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Time")
    ax.set_title("Thermal Conductivity vs. Porosity")
    ax.set_xlabel("Porosity (%)")
    ax.set_ylabel("k_eff (W/m*K)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_calibration_fit(
    t: np.ndarray,
    flux_full: np.ndarray,
    sig_true: np.ndarray,
    k_true: np.ndarray,
    t_obs: np.ndarray,
    sig_obs: np.ndarray,
    k_obs: np.ndarray,
    fitted_params: np.ndarray,
    rmse_sig: float,
    rmse_k: float,
    out_path: str,
) -> None:
    """Plot calibration fit against synthetic/lab observations."""
    _, _, sig_fit, k_fit = forward_crust_model(t, fitted_params, flux_full)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=160)

    axes[0].plot(t, sig_true, label="True Benchmark", color="#1a365d", lw=1.8)
    axes[0].plot(t, sig_fit, label="Calibrated Fit", color="#2f855a", lw=1.8, ls="--")
    axes[0].scatter(t_obs, sig_obs, label="Noisy Lab Obs.", color="#c05621", s=18, alpha=0.85)
    axes[0].set_title(f"Strength Calibration (RMSE = {rmse_sig:.1f} kPa)")
    axes[0].set_xlabel("Dimensionless Time")
    axes[0].set_ylabel("Strength (kPa)")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, k_true, label="True Benchmark", color="#1a365d", lw=1.8)
    axes[1].plot(t, k_fit, label="Calibrated Fit", color="#2f855a", lw=1.8, ls="--")
    axes[1].scatter(t_obs, k_obs, label="Noisy Lab Obs.", color="#c05621", s=18, alpha=0.85)
    axes[1].set_title(f"Thermal Conductivity Calibration (RMSE = {rmse_k:.3f} W/m*K)")
    axes[1].set_xlabel("Dimensionless Time")
    axes[1].set_ylabel("k_eff (W/m*K)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t = np.linspace(0.0, 1000.0, 400)
    flux_sim = build_plume_flux(t, noise_std=0.004, seed=42)

    baseline_params = np.array([0.005, 0.58, 0.14, 360.0, 420.0, 1.45])
    df = save_simulation_outputs(t, flux_sim, baseline_params, "project_b_crust_simulation.csv")
    plot_forward_diagnostics(t, df, "project_b_crust_simulation.png")

    # Synthetic calibration benchmark
    rng = np.random.default_rng(101)
    flux_clean = build_plume_flux(t, noise_std=0.0, seed=42)
    true_params = np.array([0.0045, 0.60, 0.15, 340.0, 450.0, 1.40])
    _, _, sig_true, k_true = forward_crust_model(t, true_params, flux_clean)

    idx = np.arange(0, t.size, 10)
    t_obs = t[idx]
    flux_obs = flux_clean[idx]
    sig_obs = np.clip(sig_true[idx] + rng.normal(0.0, 18.0, size=idx.size), 0.0, None)
    k_obs = np.clip(k_true[idx] + rng.normal(0.0, 0.045, size=idx.size), 0.01, None)

    p0 = np.array([0.006, 0.50, 0.20, 450.0, 350.0, 1.0])
    cal = calibrate_crust_model(t_obs, flux_obs, sig_obs, k_obs, p0)

    names = ["sublimation_rate", "phi_0", "phi_inf", "tau_comp", "sigma_0", "k_scale"]
    print(f"Converged: {cal['converged']}")
    print(f"RMSE strength: {cal['rmse_strength_kpa']:.2f} kPa | RMSE k_eff: {cal['rmse_k_eff']:.4f} W/m*K")
    for name, val, std in zip(names, cal["fitted_params"], cal["param_std"]):
        print(f"  {name:18s}: {val:.5f} +/- {std:.5f}")

    plot_calibration_fit(
        t,
        flux_clean,
        sig_true,
        k_true,
        t_obs,
        sig_obs,
        k_obs,
        cal["fitted_params"],
        cal["rmse_strength_kpa"],
        cal["rmse_k_eff"],
        "project_b_calibration_fit.png",
    )


if __name__ == "__main__":
    main()
