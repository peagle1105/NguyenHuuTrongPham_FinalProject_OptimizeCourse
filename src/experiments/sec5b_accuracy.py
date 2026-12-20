"""Report Section V-B: Accuracy and Optimality Gap Analysis (Table II)."""

import numpy as np
import pandas as pd

from src.baselines import solve_exact_enumeration, solve_static_baseline
from src.config import RAW_DIR, TABLES_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import CVXPYSolverWrapper, prepare_convex_surrogates
from src.elise_benchmark import (
    ELISE_PUBLISHED_BENCHMARKS,
    eval_objective,
    get_model_coeffs,
    get_valid_slotframes,
    is_coprime_slotframe,
)


def run_sec5b_accuracy(settings=None, surrogates=None):
    """Run Section V-B accuracy and optimality gap benchmark over 4 standard + 100 random weights."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    exp_cfg = settings["experiments"]["sec5b_accuracy"]
    n_random = int(exp_cfg["n_random"])
    seed = int(exp_cfg["seed"])
    static_c = int(m_cfg["static_baseline_c"])

    model_coeffs = get_model_coeffs(settings)
    p_c, d_c, r_c = model_coeffs
    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    if surrogates is None:
        surrogates = prepare_convex_surrogates(
            valid, eps=float(m_cfg["surrogate_convexity_eps"]), model_coeffs=model_coeffs
        )
    cvx_solver = CVXPYSolverWrapper(
        valid, surrogates, c_min=m_cfg["c_min"], c_max=m_cfg["c_max"], model_coeffs=model_coeffs
    )

    zone_lookup = {
        "Balanced": ELISE_PUBLISHED_BENCHMARKS["zones"]["Zone 1: Balanced"],
        "Prioritized_Delay": ELISE_PUBLISHED_BENCHMARKS["zones"]["Zone 2: Delay"],
        "Prioritized_Power": ELISE_PUBLISHED_BENCHMARKS["zones"]["Zone 3: Power"],
        "Prioritized_Reliability": ELISE_PUBLISHED_BENCHMARKS["zones"]["Zone 4: Reliability"],
    }

    scenarios = []
    for name, (a, b, g) in settings["standard_scenarios"].items():
        scenarios.append((name, "Standard", float(a), float(b), float(g)))

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(3), size=n_random)
    for i, (a, b, g) in enumerate(weights, start=1):
        scenarios.append((f"Random_{i:03d}", "Random_Grid", float(a), float(b), float(g)))

    records = []
    for name, group, a, b, g in scenarios:
        c_exact, om_exact = solve_exact_enumeration(a, b, g, valid, model_coeffs=model_coeffs)
        c_cvx, om_cvx, c_cont, diag = cvx_solver.solve_with_diagnostics(a, b, g)
        c_stat, om_stat = solve_static_baseline(a, b, g, static_c=static_c, model_coeffs=model_coeffs)

        gap_cvx = (om_cvx - om_exact) / om_exact * 100.0
        gap_stat = (om_stat - om_exact) / om_exact * 100.0
        delta_c = abs(c_cvx - c_exact)

        all_costs = np.sort([eval_objective(c, a, b, g, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c) for c in valid])
        top1_hit = int(c_cvx == c_exact)
        top2_hit = int(om_cvx <= all_costs[1] + 1e-12)

        z_info = zone_lookup.get(name)
        c_elise = z_info["elise_steady_c"] if z_info else np.nan
        om_elise = (
            eval_objective(c_elise, a, b, g, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c) if z_info else np.nan
        )
        gap_elise = ((om_elise - om_exact) / om_exact * 100.0) if z_info else np.nan
        delta_c_elise = abs(c_cvx - c_elise) if z_info else np.nan

        records.append({
            "scenario": name,
            "group": group,
            "alpha": a,
            "beta": b,
            "gamma": g,
            "c_exact": c_exact,
            "c_cvxpy": c_cvx,
            "c_elise_ref": c_elise,
            "c_cont": c_cont,
            "c_closed_form": diag["c_closed_form"],
            "closed_form_err": diag["closed_form_err"],
            "c_static": c_stat,
            "omega_exact": om_exact,
            "omega_cvxpy": om_cvx,
            "omega_elise_ref": om_elise,
            "omega_static": om_stat,
            "gap_cvxpy_pct": gap_cvx,
            "gap_elise_ref_pct": gap_elise,
            "gap_static_pct": gap_stat,
            "delta_c": delta_c,
            "delta_c_vs_elise": delta_c_elise,
            "top1_hit": top1_hit,
            "top2_hit": top2_hit,
            "is_coprime": bool(is_coprime_slotframe(c_cvx, tuple(m_cfg["other_slotframes"]), m_cfg["c_min"], m_cfg["c_max"])),
            "is_dpp": diag["is_dpp"],
            "osqp_status": diag["cvxpy_status"],
            "prim_res": diag["prim_res"],
            "dual_res": diag["dual_res"],
        })

    df = pd.DataFrame(records)
    df.to_csv(RAW_DIR / "sec5b_accuracy_grid.csv", index=False)

    std_df = df[df["group"] == "Standard"].copy()
    table2 = pd.DataFrame({
        "Scenario": std_df["scenario"],
        "alpha": std_df["alpha"],
        "beta": std_df["beta"],
        "gamma": std_df["gamma"],
        "c_exact": std_df["c_exact"],
        "c_cont": std_df["c_cont"],
        "c_cvxpy": std_df["c_cvxpy"],
        "omega_exact": std_df["omega_exact"],
        "omega_cvxpy": std_df["omega_cvxpy"],
        "gap_pct": std_df["gap_cvxpy_pct"],
        "abs_c_error": std_df["delta_c"],
    })
    table2.to_csv(TABLES_DIR / "table2_standard_scenarios.csv", index=False)

    rand_df = df[df["group"] == "Random_Grid"]
    summary = {
        "rand_mean_gap_pct": float(rand_df["gap_cvxpy_pct"].mean()),
        "rand_max_gap_pct": float(rand_df["gap_cvxpy_pct"].max()),
        "rand_static_mean_gap_pct": float(rand_df["gap_static_pct"].mean()),
        "rand_mean_delta_c": float(rand_df["delta_c"].mean()),
        "rand_top1_pct": float(rand_df["top1_hit"].mean() * 100.0),
        "rand_top2_pct": float(rand_df["top2_hit"].mean() * 100.0),
    }

    print("=== SECTION V-B: ACCURACY & OPTIMALITY GAP (TABLE II) ===")
    print(table2.to_string(index=False))
    print("\n--- Summary over 100 random weight vectors ---")
    print(f"Mean Optimality Gap (CVXPY) : {summary['rand_mean_gap_pct']:.4f}%")
    print(f"Max  Optimality Gap (CVXPY) : {summary['rand_max_gap_pct']:.4f}%")
    print(f"Mean Optimality Gap (Static): {summary['rand_static_mean_gap_pct']:.4f}%")
    print(f"Mean |Delta C| (CVXPY vs Exact): {summary['rand_mean_delta_c']:.2f} slots")
    print(f"Top-1 Hit Rate: {summary['rand_top1_pct']:.1f}%")
    print(f"Top-2 Hit Rate: {summary['rand_top2_pct']:.1f}%")

    return df, table2, summary


if __name__ == "__main__":
    run_sec5b_accuracy()
