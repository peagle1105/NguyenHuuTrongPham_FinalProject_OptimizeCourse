"""Report Section V-C: Dynamic Adaptation Analysis."""

import numpy as np
import pandas as pd

from src.baselines import (
    simulate_elise_rl_zone_steps,
    solve_exact_enumeration,
    solve_static_baseline,
    step_local_search,
)
from src.config import RAW_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import CVXPYSolverWrapper, prepare_convex_surrogates
from src.elise_benchmark import (
    ELISE_PUBLISHED_BENCHMARKS,
    eval_metrics,
    eval_objective,
    get_model_coeffs,
    get_valid_slotframes,
    is_coprime_slotframe,
)


def run_sec5c_dynamic(settings=None, surrogates=None):
    """Run 160-iteration 4-zone dynamic adaptation experiment and compute cumulative regret."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    exp_cfg = settings["experiments"]["sec5c_dynamic"]
    steps_per_zone = int(exp_cfg["steps_per_zone"])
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
    rng = np.random.default_rng(seed)

    zone_order = [
        "Zone 1: Balanced",
        "Zone 2: Delay",
        "Zone 3: Power",
        "Zone 4: Reliability",
    ]
    zone_to_scenario = {
        "Zone 1: Balanced": "Balanced",
        "Zone 2: Delay": "Prioritized_Delay",
        "Zone 3: Power": "Prioritized_Power",
        "Zone 4: Reliability": "Prioritized_Reliability",
    }
    zones_cfg = ELISE_PUBLISHED_BENCHMARKS["zones"]
    std_scenarios = settings.get("standard_scenarios", {})

    init_step_cfg = int(exp_cfg.get("initial_stepwise_c", int(valid[0])))
    c_step = init_step_cfg if init_step_cfg in set(map(int, valid)) else int(valid[0])
    c_elise_prev = int(exp_cfg["initial_elise_c"])

    records = []
    step = 0
    for zone_name in zone_order:
        z_data = zones_cfg[zone_name]
        sc_key = zone_to_scenario[zone_name]
        a, b, g = [float(x) for x in std_scenarios.get(sc_key, z_data["weights"])]
        elise_traj = simulate_elise_rl_zone_steps(
            start_c=c_elise_prev,
            target_c=z_data["elise_steady_c"],
            n_steps=steps_per_zone,
            conv_steps=z_data["elise_convergence_steps"],
            rng=rng,
        )
        c_elise_prev = elise_traj[-1]

        for idx_in_zone in range(steps_per_zone):
            c_ex, om_ex = solve_exact_enumeration(a, b, g, valid, model_coeffs=model_coeffs)
            c_cvx, om_cvx, _, diag = cvx_solver.solve_with_diagnostics(a, b, g)
            c_step, om_step = step_local_search(c_step, a, b, g, valid, model_coeffs=model_coeffs)
            _, om_stat = solve_static_baseline(a, b, g, static_c=static_c, model_coeffs=model_coeffs)

            c_elise = int(elise_traj[idx_in_zone])
            om_elise = float(eval_objective(c_elise, a, b, g, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c))
            p_cvx, d_cvx, r_cvx = eval_metrics(c_cvx, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)

            records.append({
                "iteration": step,
                "zone": zone_name,
                "alpha": a,
                "beta": b,
                "gamma": g,
                "c_exact": c_ex,
                "c_cvxpy": c_cvx,
                "c_elise_rl": c_elise,
                "c_stepwise": c_step,
                "c_static": static_c,
                "omega_exact": om_ex,
                "omega_cvxpy": om_cvx,
                "omega_elise_rl": om_elise,
                "omega_stepwise": om_step,
                "omega_static": om_stat,
                "regret_cvxpy": om_cvx - om_ex,
                "regret_elise_rl": om_elise - om_ex,
                "regret_stepwise": om_step - om_ex,
                "regret_static": om_stat - om_ex,
                "elise_pub_power_uw": z_data["elise_power_uw"],
                "elise_pub_delay_ms": z_data["elise_delay_ms"],
                "elise_pub_reliability": z_data["elise_reliability"],
                "orchestra_pub_power_uw": z_data["orchestra_power_uw"],
                "orchestra_pub_delay_ms": z_data["orchestra_delay_ms"],
                "orchestra_pub_reliability": z_data["orchestra_reliability"],
                "P_cvxpy": float(p_cvx),
                "D_cvxpy": float(d_cvx),
                "R_cvxpy": float(r_cvx),
                "is_coprime": bool(is_coprime_slotframe(c_cvx, tuple(m_cfg["other_slotframes"]), m_cfg["c_min"], m_cfg["c_max"])),
                "osqp_status": diag["cvxpy_status"],
                "prim_res": diag["prim_res"],
                "dual_res": diag["dual_res"],
            })
            step += 1

    df = pd.DataFrame(records)
    df.to_csv(RAW_DIR / "sec5c_dynamic_adaptation.csv", index=False)

    summary = {
        "cum_cost_exact": float(df["omega_exact"].sum()),
        "cum_cost_cvxpy": float(df["omega_cvxpy"].sum()),
        "cum_cost_elise_rl": float(df["omega_elise_rl"].sum()),
        "cum_cost_stepwise": float(df["omega_stepwise"].sum()),
        "cum_cost_static": float(df["omega_static"].sum()),
        "regret_cvxpy": float(df["regret_cvxpy"].sum()),
        "regret_elise_rl": float(df["regret_elise_rl"].sum()),
        "regret_stepwise": float(df["regret_stepwise"].sum()),
        "regret_static": float(df["regret_static"].sum()),
    }

    print("=== SECTION V-C: DYNAMIC ADAPTATION OVER 160 ITERATIONS ===")
    print(f"Cumulative Regret - CVXPY Approx      : {summary['regret_cvxpy']:.5f}")
    print(f"Cumulative Regret - ELISE RL (sim)    : {summary['regret_elise_rl']:.5f}")
    print(f"Cumulative Regret - Stepwise Search   : {summary['regret_stepwise']:.5f}")
    print(f"Cumulative Regret - Static (|C|=13)   : {summary['regret_static']:.5f}")

    return df, summary


if __name__ == "__main__":
    run_sec5c_dynamic()
