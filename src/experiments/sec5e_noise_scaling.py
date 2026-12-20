"""Report Section V-E: Noise Robustness and Continuous Three-Cluster Timing Probe."""

import time
import cvxpy as cp
import numpy as np
import pandas as pd

from src.baselines import solve_exact_enumeration
from src.config import RAW_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import (
    CVXPYSolverWrapper,
    ConvexQuadraticSurrogateFitter,
    build_three_cluster_qp,
    compute_combined_surrogate_coeffs,
    extract_osqp_diagnostics,
    prepare_convex_surrogates,
    three_cluster_closed_form,
)
from src.elise_benchmark import eval_metrics, eval_objective, get_model_coeffs, get_valid_slotframes


def run_noise_robustness(settings=None):
    """Evaluate selection spread and optimality gap under synthetic Gaussian metric noise."""
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    model_coeffs = get_model_coeffs(settings)
    p_c, d_c, r_c = model_coeffs
    exp_cfg = settings["experiments"]["sec5e_noise"]
    n_trials = int(exp_cfg["n_trials"])
    seed = int(exp_cfg["seed"])
    noise_levels = [float(s) for s in exp_cfg["noise_levels"]]
    scales = exp_cfg["noise_scales"]
    eps = float(m_cfg["surrogate_convexity_eps"])

    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    p_vals, d_vals, r_vals = eval_metrics(valid, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)
    rng = np.random.default_rng(seed)

    fitter = ConvexQuadraticSurrogateFitter(valid, eps=eps)
    surr_clean = {
        "P": fitter.fit(p_vals),
        "D": fitter.fit(d_vals),
        "R": fitter.fit(r_vals),
    }
    solver_inst = CVXPYSolverWrapper(
        valid, surr_clean, c_min=m_cfg["c_min"], c_max=m_cfg["c_max"], model_coeffs=model_coeffs
    )

    scale_p = float(scales["P"])
    scale_d = float(scales["D"])
    scale_r = float(scales["R"])
    n_valid = len(valid)
    noisy_total_solves = 0
    noisy_optimal_solves = 0

    records = []
    for sigma in noise_levels:
        t_sigma = time.perf_counter()
        for name, (a, b, g) in settings["standard_scenarios"].items():
            c_true, om_true = solve_exact_enumeration(a, b, g, valid, model_coeffs=model_coeffs)

            if sigma == 0.0:
                omega_clean = a * p_vals + b * d_vals + (1.0 - g) * r_vals
                c_raw = int(valid[int(np.argmin(omega_clean))])
                om_raw_true = eval_objective(c_raw, a, b, g, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)

                solver_inst.surrogates = surr_clean
                c_cvx, om_cvx_true, _ = solver_inst.solve(a, b, g)

                gap_cvx = (om_cvx_true - om_true) / om_true * 100.0
                gap_raw = (om_raw_true - om_true) / om_true * 100.0
                c_cvx_list = [c_cvx] * n_trials
                c_raw_list = [c_raw] * n_trials
                gap_cvx_list = [gap_cvx] * n_trials
                gap_raw_list = [gap_raw] * n_trials
            else:
                c_cvx_list = []
                c_raw_list = []
                gap_cvx_list = []
                gap_raw_list = []

                for _ in range(n_trials):
                    p_noisy = p_vals + rng.normal(0.0, sigma * scale_p, size=n_valid)
                    d_noisy = d_vals + rng.normal(0.0, sigma * scale_d, size=n_valid)
                    r_noisy = r_vals + rng.normal(0.0, sigma * scale_r, size=n_valid)

                    omega_noisy = a * p_noisy + b * d_noisy + (1.0 - g) * r_noisy
                    omega_noisy_map = {int(c): float(val) for c, val in zip(valid, omega_noisy)}
                    c_raw = int(valid[int(np.argmin(omega_noisy))])
                    om_raw_true = eval_objective(c_raw, a, b, g, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)

                    p_fit, p_st = fitter.fit(p_noisy, return_status=True)
                    d_fit, d_st = fitter.fit(d_noisy, return_status=True)
                    r_fit, r_st = fitter.fit(r_noisy, return_status=True)
                    surr = {"P": p_fit, "D": d_fit, "R": r_fit}
                    solver_inst.surrogates = surr
                    # Use ONLY noisy observations for the 3-point local projection (no clean oracle leakage).
                    c_cvx, om_cvx_true, _ = solver_inst.solve(
                        a,
                        b,
                        g,
                        warm_start=False,
                        projection_objective_fn=lambda c, _m=omega_noisy_map: _m[int(c)],
                    )
                    online_st = str(solver_inst.problem.status)
                    for st in (p_st, d_st, r_st, online_st):
                        noisy_total_solves += 1
                        if st == "optimal":
                            noisy_optimal_solves += 1

                    c_cvx_list.append(c_cvx)
                    c_raw_list.append(c_raw)
                    gap_cvx_list.append((om_cvx_true - om_true) / om_true * 100.0)
                    gap_raw_list.append((om_raw_true - om_true) / om_true * 100.0)

            records.append({
                "noise_sigma": sigma,
                "scenario": name,
                "std_c_cvxpy": float(np.std(c_cvx_list)),
                "std_c_raw_noisy": float(np.std(c_raw_list)),
                "mean_gap_cvxpy_pct": float(np.mean(gap_cvx_list)),
                "mean_gap_raw_noisy_pct": float(np.mean(gap_raw_list)),
            })

        print(f"  [sec5e] noise sigma={sigma:.3f} done ({time.perf_counter() - t_sigma:.2f}s)", flush=True)

    df_noise = pd.DataFrame(records)
    df_noise.to_csv(RAW_DIR / "sec5e_noise_robustness.csv", index=False)
    noise_osqp_diag = {
        "total_solves": noisy_total_solves,
        "optimal_solves": noisy_optimal_solves,
    }
    return df_noise, noise_osqp_diag


def run_scaling_analysis(settings=None, surrogates=None):
    """Evaluate continuous 3-cluster coupled QP runtime vs extrapolated O(N^3) search."""
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    model_coeffs = get_model_coeffs(settings)
    p_c, d_c, r_c = model_coeffs
    exp_cfg = settings["experiments"]["sec5e_scaling"]
    a, b, g = [float(x) for x in exp_cfg["weights"]]
    K = int(exp_cfg["num_clusters"])
    c_budget = float(exp_cfg["c_budget_min"])
    grid_sizes = [int(n) for n in exp_cfg["grid_sizes"]]
    cvx_warmup = int(exp_cfg["cvx_warmup"])
    cvx_runs = int(exp_cfg["cvx_runs"])
    enum_1d_runs = int(exp_cfg["enum_1d_runs"])

    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    if surrogates is None:
        surrogates = prepare_convex_surrogates(
            valid, eps=float(m_cfg["surrogate_convexity_eps"]), model_coeffs=model_coeffs
        )

    A_val, B_val, _ = compute_combined_surrogate_coeffs(surrogates, a, b, g)
    prob_multi, c_vec = build_three_cluster_qp(
        A_val, B_val, c_min=float(m_cfg["c_min"]), c_max=float(m_cfg["c_max"]), c_budget=c_budget, K=K
    )

    for _ in range(cvx_warmup):
        prob_multi.solve(solver=cp.OSQP, warm_start=True)

    t0 = time.perf_counter()
    for _ in range(cvx_runs):
        prob_multi.solve(solver=cp.OSQP, warm_start=True)
    t_cvx_multi_ms = (time.perf_counter() - t0) / cvx_runs * 1000.0

    c_sol = np.asarray(c_vec.value, dtype=float)
    c_cf = three_cluster_closed_form(
        A_val, B_val, c_min=float(m_cfg["c_min"]), c_max=float(m_cfg["c_max"]), c_budget=c_budget, K=K
    )
    osqp_diag = extract_osqp_diagnostics(prob_multi)
    sum_c = float(np.sum(c_sol))
    feasible = bool(
        np.all(c_sol >= float(m_cfg["c_min"]) - 1e-6)
        and np.all(c_sol <= float(m_cfg["c_max"]) + 1e-6)
        and sum_c >= c_budget - 1e-6
    )
    three_cluster_diag = {
        "c_sol": c_sol.tolist(),
        "sum_c": sum_c,
        "c_budget": c_budget,
        "coupling_active": bool(abs(sum_c - c_budget) <= 1e-4),
        "feasible": feasible,
        "closed_form_max_err": float(np.max(np.abs(c_sol - c_cf))),
        "cvxpy_3clusters_coupled_ms": float(t_cvx_multi_ms),
        **osqp_diag,
    }

    records = []
    for n_cand in grid_sizes:
        cand_set = np.linspace(float(m_cfg["c_min"]), float(m_cfg["c_max"]), n_cand)
        t0 = time.perf_counter()
        for _ in range(enum_1d_runs):
            costs = (
                a * np.polyval(p_c, cand_set)
                + b * np.polyval(d_c, cand_set)
                + (1.0 - g) * np.polyval(r_c, cand_set)
            )
            _ = cand_set[int(np.argmin(costs))]
        t_enum_1d_us = (time.perf_counter() - t0) / enum_1d_runs * 1e6
        t_enum_3d_est_ms = (t_enum_1d_us * (n_cand ** 2)) / 1000.0

        records.append({
            "candidate_size_N": n_cand,
            "enum_1d_us": float(t_enum_1d_us),
            "enum_3clusters_est_ms": float(t_enum_3d_est_ms),
            "cvxpy_3clusters_coupled_ms": float(t_cvx_multi_ms),
        })

    df_scale = pd.DataFrame(records)
    df_scale.to_csv(RAW_DIR / "sec5e_scaling_analysis.csv", index=False)
    return df_scale, three_cluster_diag


def run_sec5e_noise_scaling(settings=None, surrogates=None, skip_noise=False):
    """Run Section V-E noise robustness and continuous 3-cluster timing probe."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    noise_osqp_diag = None
    if skip_noise and (RAW_DIR / "sec5e_noise_robustness.csv").exists():
        df_noise = pd.read_csv(RAW_DIR / "sec5e_noise_robustness.csv")
    else:
        df_noise, noise_osqp_diag = run_noise_robustness(settings=settings)

    df_scale, three_cluster_diag = run_scaling_analysis(settings=settings, surrogates=surrogates)

    print("=== SECTION V-E: NOISE ROBUSTNESS (MEAN ACROSS SCENARIOS) ===")
    agg = df_noise.groupby("noise_sigma")[
        ["std_c_cvxpy", "std_c_raw_noisy", "mean_gap_cvxpy_pct", "mean_gap_raw_noisy_pct"]
    ].mean()
    print(agg.to_string())

    if noise_osqp_diag is not None:
        print(
            f"\nNoisy-trial OSQP optimal status: "
            f"{noise_osqp_diag['optimal_solves']}/{noise_osqp_diag['total_solves']}"
        )

    print("\n=== SECTION V-E: 3-CLUSTER CONTINUOUS QP TIMING PROBE ===")
    print(df_scale.to_string(index=False))
    return df_noise, df_scale, three_cluster_diag, noise_osqp_diag


if __name__ == "__main__":
    run_sec5e_noise_scaling()
