"""Report Section V-F: Qualitative Comparison with ELISE Reinforcement Learning."""

import numpy as np
import pandas as pd

from src.baselines import solve_exact_enumeration, solve_static_baseline
from src.config import RAW_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import CVXPYSolverWrapper, prepare_convex_surrogates
from src.elise_benchmark import ELISE_PUBLISHED_BENCHMARKS, eval_objective, get_model_coeffs, get_valid_slotframes


def run_sec5f_elise_compare(settings=None, surrogates=None):
    """Compare CVXPY surrogate selections against published ELISE RL benchmarks."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    model_coeffs = get_model_coeffs(settings)
    p_c, d_c, r_c = model_coeffs
    static_c = int(m_cfg["static_baseline_c"])
    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    if surrogates is None:
        surrogates = prepare_convex_surrogates(
            valid, eps=float(m_cfg["surrogate_convexity_eps"]), model_coeffs=model_coeffs
        )
    cvx_solver = CVXPYSolverWrapper(
        valid, surrogates, c_min=m_cfg["c_min"], c_max=m_cfg["c_max"], model_coeffs=model_coeffs
    )

    ref = ELISE_PUBLISHED_BENCHMARKS
    zones_cfg = ref["zones"]

    zone_rows = []
    for zone_name, z in zones_cfg.items():
        a, b, g = z["weights"]
        c_exact, om_exact = solve_exact_enumeration(a, b, g, valid, model_coeffs=model_coeffs)
        c_cvx, om_cvx, c_cont = cvx_solver.solve(a, b, g)
        c_elise = z["elise_steady_c"]
        om_elise = eval_objective(c_elise, a, b, g, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)
        _, om_orch = solve_static_baseline(a, b, g, static_c=static_c, model_coeffs=model_coeffs)

        zone_rows.append({
            "zone": zone_name,
            "alpha": a,
            "beta": b,
            "gamma": g,
            "c_exact": c_exact,
            "c_cvxpy": c_cvx,
            "c_cont": c_cont,
            "c_elise_steady": c_elise,
            "omega_exact": om_exact,
            "omega_cvxpy": om_cvx,
            "omega_elise_steady": om_elise,
            "omega_orchestra_13": om_orch,
            "cvxpy_gap_vs_exact_pct": (om_cvx - om_exact) / om_exact * 100.0,
            "elise_steady_gap_vs_exact_pct": (om_elise - om_exact) / om_exact * 100.0,
            "cvxpy_conv_steps": 1,
            "elise_conv_steps": z["elise_convergence_steps"],
            "elise_pub_power_uw": z["elise_power_uw"],
            "orchestra_pub_power_uw": z["orchestra_power_uw"],
            "elise_power_savings_vs_orch_pct": (
                (z["orchestra_power_uw"] - z["elise_power_uw"]) / z["orchestra_power_uw"] * 100.0
            ),
            "elise_pub_delay_ms": z["elise_delay_ms"],
            "orchestra_pub_delay_ms": z["orchestra_delay_ms"],
            "elise_pub_reliability": z["elise_reliability"],
            "orchestra_pub_reliability": z["orchestra_reliability"],
        })

    df_zones = pd.DataFrame(zone_rows)
    df_zones.to_csv(RAW_DIR / "sec5f_elise_zone_comparison.csv", index=False)

    rl_rows = []
    for alg, (mean_rew, std_rew) in ref["eval_100_ep_reward"].items():
        rl_rows.append({
            "algorithm": alg,
            "elise_100ep_mean_reward": mean_rew,
            "elise_100ep_std_reward": std_rew,
            "requires_offline_rl_training": True,
            "requires_reward_shaping_gmax_upsilon": True,
        })
    rl_rows.append({
        "algorithm": "CVXPY_Convex_QP (Proposed)",
        "elise_100ep_mean_reward": np.nan,
        "elise_100ep_std_reward": np.nan,
        "requires_offline_rl_training": False,
        "requires_reward_shaping_gmax_upsilon": False,
    })
    df_rl = pd.DataFrame(rl_rows)
    df_rl.to_csv(RAW_DIR / "sec5f_elise_rl_algorithms.csv", index=False)

    lc_df = pd.DataFrame({
        "timesteps_k": ref["training_timesteps_k"],
        "PPO_reward": ref["ppo_learning_reward"],
        "DQN_reward": ref["dqn_learning_reward"],
        "A2C_reward": ref["a2c_learning_reward"],
    })
    lc_df.to_csv(RAW_DIR / "sec5f_elise_learning_curves.csv", index=False)

    print("=== SECTION V-F: COMPARISON AGAINST PUBLISHED ELISE BENCHMARKS ===")
    print(df_zones[[
        "zone", "c_exact", "c_cvxpy", "c_elise_steady",
        "cvxpy_gap_vs_exact_pct", "elise_steady_gap_vs_exact_pct",
        "cvxpy_conv_steps", "elise_conv_steps",
    ]].to_string(index=False))
    return df_zones, df_rl, lc_df


if __name__ == "__main__":
    run_sec5f_elise_compare()
