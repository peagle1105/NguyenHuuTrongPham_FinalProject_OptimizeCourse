"""Report-aligned figure generation (Written Report Figures 2 through 6)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RAW_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import compute_combined_surrogate_coeffs, prepare_convex_surrogates
from src.elise_benchmark import eval_objective, get_valid_slotframes


def _format_quadratic_eq(A, B, E):
    """Format Omega_hat(c) = A*c^2 + B*c + E as a readable mathtext string."""
    b_sign = "+" if B >= 0 else "-"
    e_sign = "+" if E >= 0 else "-"
    return rf"$\hat{{\Omega}}(c) = {A:.2e}\,c^2 {b_sign} {abs(B):.2e}\,c {e_sign} {abs(E):.4f}$"


def plot_fig2_surrogate_fit(settings=None, surrogates=None):
    """Generate Report Fig. 2: Discrete empirical cost vs constrained LS surrogate fit."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    if surrogates is None:
        surrogates = prepare_convex_surrogates(valid, eps=float(m_cfg["surrogate_convexity_eps"]))

    c_dense = np.linspace(float(valid.min()), float(valid.max()), 300)
    scenarios = list(settings["standard_scenarios"].items())

    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), sharex=True)
    axes_flat = axes.ravel()

    for ax, (name, (alpha, beta, gamma)) in zip(axes_flat, scenarios):
        omega_vals = np.array([eval_objective(c, alpha, beta, gamma) for c in valid], dtype=float)
        A, B, E = compute_combined_surrogate_coeffs(surrogates, alpha, beta, gamma)
        q_vals = A * (c_dense ** 2) + B * c_dense + E

        ax.scatter(
            valid, omega_vals, color="#1f77b4", s=28, alpha=0.85, zorder=3,
            label=r"$\Omega(c)$ (discrete cost)",
        )
        ax.plot(
            c_dense, q_vals, color="#d62728", linewidth=2.0, zorder=4,
            label=r"$\hat{\Omega}(c)$ (combined convex surrogate)",
        )

        eq_text = _format_quadratic_eq(A, B, E)
        is_increasing = q_vals[-1] > q_vals[0]
        box_x = 0.03 if is_increasing else 0.97
        box_ha = "left" if is_increasing else "right"
        ax.text(
            box_x, 0.95, eq_text, transform=ax.transAxes, va="top", ha=box_ha, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

        pretty_name = name.replace("_", " ")
        ax.set_title(rf"{pretty_name} ($\alpha={alpha},\ \beta={beta},\ \gamma={gamma}$)")
        ax.set_ylabel(r"Cost $\Omega(c)$ / $\hat{\Omega}(c)$")
        ax.margins(y=0.15)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(
            loc="lower right" if is_increasing else "upper right",
            bbox_to_anchor=(1.0, 0.0 if is_increasing else 0.84),
            fontsize=8.5,
        )

    axes_flat[2].set_xlabel(r"Slotframe Size $c \in \mathcal{A}_{\mathrm{valid}}$")
    axes_flat[3].set_xlabel(r"Slotframe Size $c \in \mathcal{A}_{\mathrm{valid}}$")

    fig.suptitle(
        r"Discrete Cost Function $\Omega(c)$ vs. Combined Convex Surrogate $\hat{\Omega}(c)$",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path = FIGURES_DIR / "fig2_surrogate_fit.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_plots(settings=None, surrogates=None):
    """Generate all report figures (Fig. 2 through Fig. 6) in results/figures/."""
    ensure_result_dirs()
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # Fig. 2: Surrogate Fit (Section IV-A)
    plot_fig2_surrogate_fit(settings=settings, surrogates=surrogates)

    # Fig. 3: Optimality Gap (Section V-B)
    df1 = pd.read_csv(RAW_DIR / "sec5b_accuracy_grid.csv")
    std1 = df1[df1["group"] == "Standard"]
    rnd1 = df1[df1["group"] == "Random_Grid"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(std1))
    width = 0.36
    axes[0].bar(x - width / 2, std1["gap_cvxpy_pct"], width, label="CVXPY Convex Approx", color="#1f77b4")
    axes[0].bar(x + width / 2, std1["gap_static_pct"], width, label="Static (|C|=13)", color="#d62728")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Balanced", "Delay", "Power", "Reliability"], rotation=15)
    axes[0].set_ylabel("Optimality Gap (%)")
    axes[0].set_title("(a) Optimality Gap on Standard Scenarios")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].hist(rnd1["gap_cvxpy_pct"], bins=20, color="#2ca02c", edgecolor="black", alpha=0.8)
    axes[1].axvline(
        rnd1["gap_cvxpy_pct"].mean(), color="red", linestyle="--",
        label=f"Mean = {rnd1['gap_cvxpy_pct'].mean():.3f}%",
    )
    axes[1].set_xlabel("Optimality Gap (%)")
    axes[1].set_ylabel("Frequency (out of 100 random weights)")
    axes[1].set_title("(b) CVXPY Convex Approx Gap Distribution")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_optimality_gap.png")
    plt.close(fig)

    # Fig. 4: Dynamic Adaptation (Section V-C)
    df2 = pd.read_csv(RAW_DIR / "sec5c_dynamic_adaptation.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)

    axes[0].plot(df2["iteration"], df2["c_exact"], "k--", linewidth=1.8, label="Exact Optimal |C|*")
    axes[0].plot(df2["iteration"], df2["c_cvxpy"], color="#1f77b4", linewidth=2.0, label="CVXPY Approx (1-shot)")
    if "c_elise_rl" in df2.columns:
        axes[0].plot(
            df2["iteration"], df2["c_elise_rl"], color="#2ca02c", linewidth=1.6, alpha=0.85,
            label="ELISE PPO (multi-step ref)",
        )
    axes[0].plot(df2["iteration"], df2["c_stepwise"], color="#ff7f0e", linewidth=1.5, label="Stepwise Search")
    axes[0].plot(df2["iteration"], df2["c_static"], color="#7f7f7f", linestyle=":", label="Static (|C|=13)")
    for boundary in [40, 80, 120]:
        axes[0].axvline(boundary, color="red", linestyle="--", alpha=0.6)
    axes[0].set_ylabel("Slotframe Size |C|")
    axes[0].set_ylim(5, 86)
    axes[0].set_title("Dynamic Adaptation Across 4 User Requirement Zones (CVXPY vs ELISE & Baselines)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper center", ncol=3, fontsize=8.5, framealpha=0.95)

    axes[1].plot(df2["iteration"], df2["omega_exact"], "k--", linewidth=1.5, label="Exact Optimal Cost")
    axes[1].plot(df2["iteration"], df2["omega_cvxpy"], color="#1f77b4", linewidth=1.8, label="CVXPY Approx Cost")
    if "omega_elise_rl" in df2.columns:
        axes[1].plot(
            df2["iteration"], df2["omega_elise_rl"], color="#2ca02c", linewidth=1.5, alpha=0.85,
            label="ELISE PPO Cost (ref)",
        )
    axes[1].plot(df2["iteration"], df2["omega_stepwise"], color="#ff7f0e", linewidth=1.5, label="Stepwise Cost")
    axes[1].plot(df2["iteration"], df2["omega_static"], color="#7f7f7f", linestyle=":", label="Static Cost")
    for boundary in [40, 80, 120]:
        axes[1].axvline(boundary, color="red", linestyle="--", alpha=0.6)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Objective Cost Omega(|C|)")
    axes[1].set_ylim(0.20, 1.88)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper center", ncol=3, fontsize=8.5, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_dynamic_adaptation.png")
    plt.close(fig)

    # Fig. 5: Noise Robustness and 3-Cluster Scaling Probe (Section V-E)
    df4a = pd.read_csv(RAW_DIR / "sec5e_noise_robustness.csv")
    df4b = pd.read_csv(RAW_DIR / "sec5e_scaling_analysis.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    agg_noise = df4a.groupby("noise_sigma")[["std_c_cvxpy", "std_c_raw_noisy"]].mean().reset_index()
    axes[0].plot(agg_noise["noise_sigma"], agg_noise["std_c_cvxpy"], "o-", color="#1f77b4", label="CVXPY Convex Fit")
    axes[0].plot(agg_noise["noise_sigma"], agg_noise["std_c_raw_noisy"], "s--", color="#d62728", label="Raw Noisy Argmin")
    axes[0].set_xlabel("Measurement Noise Std (sigma)")
    axes[0].set_ylabel("Solution Std Dev in |C| (slots)")
    axes[0].set_title("(a) Solution Stability Under Measurement Noise")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].loglog(
        df4b["candidate_size_N"], df4b["enum_3clusters_est_ms"], "s--", color="#d62728",
        label="Enumeration O(N^3) [3 clusters]",
    )
    axes[1].loglog(
        df4b["candidate_size_N"], df4b["cvxpy_3clusters_coupled_ms"], "o-", color="#1f77b4",
        label="CVXPY Coupled QP [3 clusters]",
    )
    axes[1].set_xlabel("Candidate Grid Size N per Cluster")
    axes[1].set_ylabel("Solving Time (ms, log scale)")
    axes[1].set_title("(b) 3-Cluster Continuous QP Timing Probe")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_noise_and_scaling.png")
    plt.close(fig)

    # Fig. 6: ELISE Comparison (Section V-F)
    df5_z = pd.read_csv(RAW_DIR / "sec5f_elise_zone_comparison.csv")
    df5_lc = pd.read_csv(RAW_DIR / "sec5f_elise_learning_curves.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    z_labels = ["Balanced", "Delay", "Power", "Reliability"]
    x = np.arange(len(z_labels))
    w = 0.25
    axes[0].bar(x - w, df5_z["c_exact"], w, label="Exact Optimal |C|*", color="#222222")
    axes[0].bar(x, df5_z["c_cvxpy"], w, label="CVXPY (1-shot)", color="#1f77b4")
    axes[0].bar(x + w, df5_z["c_elise_steady"], w, label="ELISE PPO Steady |C|", color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(z_labels)
    axes[0].set_ylabel("Slotframe Size |C|")
    axes[0].set_ylim(0, 86)
    axes[0].set_title("(a) Slotframe Selection Across 4 Zones")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper center", ncol=3, fontsize=8.0, framealpha=0.95)

    axes[1].plot(df5_lc["timesteps_k"], df5_lc["PPO_reward"], "o-", color="#1f77b4", label="ELISE PPO (ref)")
    axes[1].plot(df5_lc["timesteps_k"], df5_lc["DQN_reward"], "s--", color="#2ca02c", label="ELISE DQN (ref)")
    axes[1].plot(df5_lc["timesteps_k"], df5_lc["A2C_reward"], "^:", color="#d62728", label="ELISE A2C (ref)")
    axes[1].set_xlabel("RL Training Timesteps (thousands)")
    axes[1].set_ylabel("Avg. Accumulative Reward (ELISE Fig. 9)")
    axes[1].set_title("(b) ELISE RL Training Overhead (vs 0-step CVXPY Fit)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_elise_comparison.png")
    plt.close(fig)

    print(f"Exported report figures (fig2..fig6) to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_plots()
