"""Validation and technical reliability checks (Report Section V-B & Table III)."""

import numpy as np
import pandas as pd

from src.config import TABLES_DIR


def build_validation_summary(
    surrogate_diags,
    df_sec5b,
    df_sec5c,
    three_cluster_diag,
    valid_set,
    settings=None,
    noise_osqp_diag=None,
):
    """
    Aggregate feasibility, discrete coprimality, analytical consistency, and OSQP solver
    residual checks across Stage 1, Section V-B, Section V-C, and Section V-E.
    """
    if settings is not None:
        m_cfg = settings["model"]
        c_min = float(m_cfg["c_min"])
        c_max = float(m_cfg["c_max"])
        eps = float(m_cfg["surrogate_convexity_eps"])
        c_budget = float(settings["experiments"]["sec5e_scaling"]["c_budget_min"])
    else:
        c_min = float(np.min(valid_set))
        c_max = float(np.max(valid_set))
        eps = 1e-8
        c_budget = float(three_cluster_diag.get("c_budget", 45.0))

    c_min_lbl = int(c_min) if float(c_min).is_integer() else c_min
    c_max_lbl = int(c_max) if float(c_max).is_integer() else c_max
    bud_lbl = int(c_budget) if float(c_budget).is_integer() else c_budget

    # 1. Stage 1 surrogate convexity & OSQP status
    fit_statuses = [d["cvxpy_status"] for d in surrogate_diags.values()]
    fit_prim = [d["prim_res"] for d in surrogate_diags.values()]
    fit_dual = [d["dual_res"] for d in surrogate_diags.values()]
    all_fit_convex = all(d["a_m"] >= eps - 1e-12 for d in surrogate_diags.values())

    # 2. Section V-B (104 trials: 4 standard + 100 random)
    n_5b = len(df_sec5b)
    box_ok_5b = int(((df_sec5b["c_cont"] >= c_min - 1e-7) & (df_sec5b["c_cont"] <= c_max + 1e-7)).sum())
    coprime_ok_5b = int(df_sec5b["is_coprime"].sum())
    dpp_ok_5b = int(df_sec5b["is_dpp"].sum())
    opt_ok_5b = int((df_sec5b["osqp_status"] == "optimal").sum())
    cf_err_mean = float(df_sec5b["closed_form_err"].mean())
    cf_err_max = float(df_sec5b["closed_form_err"].max())

    # 3. Section V-C (160 dynamic iterations)
    n_5c = len(df_sec5c)
    coprime_ok_5c = int(df_sec5c["is_coprime"].sum())
    nonneg_regret_5c = int((df_sec5c["regret_cvxpy"] >= -1e-12).sum())
    opt_ok_5c = int((df_sec5c["osqp_status"] == "optimal").sum())

    # 4. Overall OSQP residuals across all logged core solves
    all_prim = np.concatenate([
        np.asarray(fit_prim, dtype=float),
        df_sec5b["prim_res"].to_numpy(dtype=float),
        df_sec5c["prim_res"].to_numpy(dtype=float),
        np.asarray([three_cluster_diag["prim_res"]], dtype=float),
    ])
    all_dual = np.concatenate([
        np.asarray(fit_dual, dtype=float),
        df_sec5b["dual_res"].to_numpy(dtype=float),
        df_sec5c["dual_res"].to_numpy(dtype=float),
        np.asarray([three_cluster_diag["dual_res"]], dtype=float),
    ])

    total_solves = len(fit_statuses) + n_5b + n_5c + 1
    total_optimal = (
        sum(1 for s in fit_statuses if s == "optimal")
        + opt_ok_5b
        + opt_ok_5c
        + (1 if three_cluster_diag["cvxpy_status"] == "optimal" else 0)
    )

    coupling_state = "active" if three_cluster_diag.get("coupling_active", False) else "slack"

    rows = [
        {
            "Verification_Check": f"Stage 1 strict convexity (a_m >= {eps:.0e})",
            "Observed_Result": "3/3 metrics (100%)" if all_fit_convex else "FAILED",
            "Pass": bool(all_fit_convex),
        },
        {
            "Verification_Check": "Stage 2 DPP compliance (is_dcp(dpp=True))",
            "Observed_Result": f"{dpp_ok_5b}/{n_5b} ({dpp_ok_5b / n_5b * 100:.1f}%)",
            "Pass": dpp_ok_5b == n_5b,
        },
        {
            "Verification_Check": f"1D box bounds c_cont in [{c_min_lbl}, {c_max_lbl}] (Sec. V-B)",
            "Observed_Result": f"{box_ok_5b}/{n_5b} ({box_ok_5b / n_5b * 100:.1f}%)",
            "Pass": box_ok_5b == n_5b,
        },
        {
            "Verification_Check": "1D coprimality c_cvxpy in A_valid (Sec. V-B)",
            "Observed_Result": f"{coprime_ok_5b}/{n_5b} ({coprime_ok_5b / n_5b * 100:.1f}%)",
            "Pass": coprime_ok_5b == n_5b,
        },
        {
            "Verification_Check": "Dynamic coprimality c_cvxpy in A_valid (Sec. V-C)",
            "Observed_Result": f"{coprime_ok_5c}/{n_5c} ({coprime_ok_5c / n_5c * 100:.1f}%)",
            "Pass": coprime_ok_5c == n_5c,
        },
        {
            "Verification_Check": "Nonnegative regret per step (Sec. V-C)",
            "Observed_Result": f"{nonneg_regret_5c}/{n_5c} ({nonneg_regret_5c / n_5c * 100:.1f}%)",
            "Pass": nonneg_regret_5c == n_5c,
        },
        {
            "Verification_Check": f"|c_cont - clip(-B/(2A), {c_min_lbl}, {c_max_lbl})| (Sec. V-B)",
            "Observed_Result": f"Mean {cf_err_mean:.2e}, Max {cf_err_max:.2e}",
            "Pass": cf_err_max < 0.05,
        },
        {
            "Verification_Check": "OSQP optimal status (core logged solves)",
            "Observed_Result": f"{total_optimal}/{total_solves} ({total_optimal / total_solves * 100:.1f}%)",
            "Pass": total_optimal == total_solves,
        },
    ]

    if noise_osqp_diag is not None and noise_osqp_diag.get("total_solves", 0) > 0:
        n_opt = int(noise_osqp_diag["optimal_solves"])
        n_tot = int(noise_osqp_diag["total_solves"])
        rows.append({
            "Verification_Check": "OSQP optimal status (noisy MC solves, Sec. V-E)",
            "Observed_Result": f"{n_opt}/{n_tot} ({n_opt / n_tot * 100:.1f}%)",
            "Pass": n_opt == n_tot,
        })

    rows.extend([
        {
            "Verification_Check": "OSQP max primal / dual residuals (core solves)",
            "Observed_Result": f"Max prim_res={np.nanmax(all_prim):.2e}, Max dual_res={np.nanmax(all_dual):.2e}",
            "Pass": bool(np.nanmax(all_prim) < 1e-3 and np.nanmax(all_dual) < 1e-3),
        },
        {
            "Verification_Check": f"3-cluster QP bounds & sum >= {bud_lbl} (Sec. V-E)",
            "Observed_Result": (
                f"Feasible={three_cluster_diag['feasible']}, "
                f"sum={three_cluster_diag['sum_c']:.2f} ({coupling_state}), "
                f"cf err={three_cluster_diag['closed_form_max_err']:.2e}"
            ),
            "Pass": bool(three_cluster_diag["feasible"] and three_cluster_diag["closed_form_max_err"] < 1e-2),
        },
    ])

    df_val = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df_val.to_csv(TABLES_DIR / "table3_validation_summary.csv", index=False)
    return df_val
