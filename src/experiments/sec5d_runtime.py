"""Report Section V-D: Computational Runtime and Workflow Efficiency (Table IV)."""

import time
import numpy as np
import pandas as pd

from src.baselines import solve_exact_enumeration, step_local_search
from src.config import RAW_DIR, TABLES_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import CVXPYSolverWrapper, prepare_convex_surrogates
from src.elise_benchmark import ELISE_PUBLISHED_BENCHMARKS, get_model_coeffs, get_valid_slotframes


def benchmark_func(fn, n_warmup=20, n_runs=500):
    """Benchmark callable execution time in milliseconds after warmup iterations."""
    for _ in range(n_warmup):
        fn()
    times_ms = np.empty(n_runs, dtype=float)
    for i in range(n_runs):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times_ms[i] = (t1 - t0) * 1e3
    return times_ms


def run_sec5d_runtime(settings=None):
    """Benchmark offline fitting, DPP initialization, online CVXPY solve, exact enum, and stepwise search."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    exp_cfg = settings["experiments"]["sec5d_runtime"]
    a, b, g = [float(x) for x in exp_cfg["weights"]]
    eps = float(m_cfg["surrogate_convexity_eps"])

    model_coeffs = get_model_coeffs(settings)
    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))

    offline_fit_ms = benchmark_func(
        lambda: prepare_convex_surrogates(valid, eps=eps, model_coeffs=model_coeffs),
        n_warmup=int(exp_cfg["offline_warmup"]),
        n_runs=int(exp_cfg["offline_runs"]),
    )
    surrogates = prepare_convex_surrogates(valid, eps=eps, model_coeffs=model_coeffs)

    compile_ms = benchmark_func(
        lambda: CVXPYSolverWrapper(
            valid, surrogates, c_min=m_cfg["c_min"], c_max=m_cfg["c_max"], model_coeffs=model_coeffs
        ),
        n_warmup=int(exp_cfg["dpp_init_warmup"]),
        n_runs=int(exp_cfg["dpp_init_runs"]),
    )
    cvx_solver = CVXPYSolverWrapper(
        valid, surrogates, c_min=m_cfg["c_min"], c_max=m_cfg["c_max"], model_coeffs=model_coeffs
    )

    n_runs = int(exp_cfg["online_runs"])
    online_cvx_ms = benchmark_func(
        lambda: cvx_solver.solve(a, b, g),
        n_warmup=int(exp_cfg["online_cvx_warmup"]),
        n_runs=n_runs,
    )
    online_exact_ms = benchmark_func(
        lambda: solve_exact_enumeration(a, b, g, valid, model_coeffs=model_coeffs),
        n_warmup=int(exp_cfg["online_exact_warmup"]),
        n_runs=n_runs,
    )
    step_c = int(exp_cfg["stepwise_bench_c"])
    online_step_ms = benchmark_func(
        lambda: step_local_search(step_c, a, b, g, valid, model_coeffs=model_coeffs),
        n_warmup=int(exp_cfg["online_step_warmup"]),
        n_runs=n_runs,
    )

    rows = [
        {
            "Operation": "Offline fitting",
            "phase": "Offline (1-time)",
            "Mean_ms": float(np.mean(offline_fit_ms)),
            "Std_ms": float(np.std(offline_fit_ms)),
            "P95_ms": float(np.percentile(offline_fit_ms, 95)),
            "P99_ms": float(np.percentile(offline_fit_ms, 99)),
        },
        {
            "Operation": "DPP initialization",
            "phase": "Startup (1-time)",
            "Mean_ms": float(np.mean(compile_ms)),
            "Std_ms": float(np.std(compile_ms)),
            "P95_ms": float(np.percentile(compile_ms, 95)),
            "P99_ms": float(np.percentile(compile_ms, 99)),
        },
        {
            "Operation": "CVXPY online solve",
            "phase": "Online (1-step)",
            "Mean_ms": float(np.mean(online_cvx_ms)),
            "Std_ms": float(np.std(online_cvx_ms)),
            "P95_ms": float(np.percentile(online_cvx_ms, 95)),
            "P99_ms": float(np.percentile(online_cvx_ms, 99)),
        },
        {
            "Operation": "Exact enumeration",
            "phase": "Online (1-step)",
            "Mean_ms": float(np.mean(online_exact_ms)),
            "Std_ms": float(np.std(online_exact_ms)),
            "P95_ms": float(np.percentile(online_exact_ms, 95)),
            "P99_ms": float(np.percentile(online_exact_ms, 99)),
        },
        {
            "Operation": "Stepwise search (per step)",
            "phase": "Online (per-step)",
            "Mean_ms": float(np.mean(online_step_ms)),
            "Std_ms": float(np.std(online_step_ms)),
            "P95_ms": float(np.percentile(online_step_ms, 95)),
            "P99_ms": float(np.percentile(online_step_ms, 99)),
        },
    ]

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(RAW_DIR / "sec5d_runtime_benchmark.csv", index=False)

    table4 = df_raw[["Operation", "Mean_ms", "Std_ms", "P95_ms", "P99_ms"]].copy()
    table4.to_csv(TABLES_DIR / "table4_runtime_comparison.csv", index=False)

    ref = ELISE_PUBLISHED_BENCHMARKS
    n_train_steps = ref["training_timesteps_ref"]
    elise_testbed_train_hours = (n_train_steps * ref["testbed_iteration_sec"]) / 3600.0
    elise_cooja_train_hours = (n_train_steps * ref["cooja_iteration_sec"]) / 3600.0
    elise_160iter_testbed_hours = (160 * ref["testbed_iteration_sec"]) / 3600.0
    mean_cvx_ms = float(np.mean(online_cvx_ms))

    elise_comp_df = pd.DataFrame([
        {
            "metric": "Training_Time_50k_Steps_Hours",
            "cvxpy_surrogate_approach": float(np.mean(offline_fit_ms)) / 3.6e6,
            "elise_rl_paper_ref": elise_testbed_train_hours,
            "notes": (
                f"ELISE testbed ~{ref['testbed_iteration_sec']:.0f}s/iter ({elise_testbed_train_hours:.1f}h); "
                f"Cooja ~{ref['cooja_iteration_sec']:.0f}s/iter ({elise_cooja_train_hours:.1f}h)"
            ),
        },
        {
            "metric": "160_Iteration_Evaluation_Hours",
            "cvxpy_surrogate_approach": (160.0 * mean_cvx_ms) / 3.6e6,
            "elise_rl_paper_ref": elise_160iter_testbed_hours,
            "notes": "ELISE paper Sec. V-D reports ~10.67h per 160-iteration testbed episode (~4 min/iter)",
        },
        {
            "metric": "Online_Decision_Time_Per_Step_ms",
            "cvxpy_surrogate_approach": mean_cvx_ms,
            "elise_rl_paper_ref": ref["testbed_iteration_sec"] * 1e3,
            "notes": (
                f"CVXPY solves in ~{mean_cvx_ms:.2f} ms (numerical solve only); "
                "ELISE window spans ~240 s in physical testbed"
            ),
        },
    ])
    elise_comp_df.to_csv(RAW_DIR / "sec5d_elise_workflow_comparison.csv", index=False)

    print("=== SECTION V-D: RUNTIME BENCHMARK (TABLE IV, MILLISECONDS) ===")
    print(table4.to_string(index=False))
    return table4, elise_comp_df


if __name__ == "__main__":
    run_sec5d_runtime()
