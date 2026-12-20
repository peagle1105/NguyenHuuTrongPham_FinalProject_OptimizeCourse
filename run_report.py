"""Single entry point to run all experiments, validation checks, figures, and live summary."""

import argparse
import contextlib
import json
import math
import sys
import time

import numpy as np

from src.baselines import solve_exact_enumeration, solve_static_baseline
from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
    TABLES_DIR,
    collect_environment_metadata,
    ensure_result_dirs,
    load_settings,
)
from src.convex_surrogate import CVXPYSolverWrapper, prepare_convex_surrogates
from src.elise_benchmark import get_model_coeffs, get_valid_slotframes, is_coprime_slotframe
from src.experiments.sec4_surrogate_fit import run_sec4_surrogate_fit
from src.experiments.sec5b_accuracy import run_sec5b_accuracy
from src.experiments.sec5c_dynamic import run_sec5c_dynamic
from src.experiments.sec5d_runtime import run_sec5d_runtime
from src.experiments.sec5e_noise_scaling import run_sec5e_noise_scaling
from src.experiments.sec5f_elise_compare import run_sec5f_elise_compare
from src.plotting import generate_all_plots
from src.validation import build_validation_summary


class _FilterPolishStdout:
    """Suppress OSQP's repetitive 'Polishing not needed' notice while keeping polishing enabled."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        if "Polishing not needed" in text:
            return len(text)
        return self._stream.write(text)

    def flush(self):
        return self._stream.flush()


def _banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _df_to_markdown(df):
    """Format a pandas DataFrame as a GitHub-flavored Markdown table without extra deps."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                if abs(val) > 0 and (abs(val) < 1e-3 or abs(val) >= 1e4):
                    cells.append(f"{val:.3e}")
                else:
                    cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report_summary(
    settings,
    metadata,
    valid_set,
    df_table1,
    df_table2,
    sec5b_summary,
    sec5c_summary,
    df_table3,
    df_table4,
    df_noise,
    df_scale,
    df_zones,
):
    """Generate results/report_summary.md mirroring the written report structure."""
    noise_agg = (
        df_noise.groupby("noise_sigma")[
            ["std_c_cvxpy", "std_c_raw_noisy", "mean_gap_cvxpy_pct", "mean_gap_raw_noisy_pct"]
        ]
        .mean()
        .reset_index()
    )

    lines = [
        "# Reproduction Summary: Convex Quadratic Surrogate Optimization for IEEE 802.15.4 TSCH",
        "",
        f"- **Generated (UTC)**: `{metadata['timestamp_utc']}`",
        f"- **Python / Packages**: Python `{metadata['python_version']}`, "
        f"NumPy `{metadata['packages']['numpy']}`, pandas `{metadata['packages']['pandas']}`, "
        f"Matplotlib `{metadata['packages']['matplotlib']}`, CVXPY `{metadata['packages']['cvxpy']}`, "
        f"OSQP `{metadata['packages']['osqp']}`",
        f"- **Platform**: `{metadata['platform']}` (`{metadata['processor']}`)",
        "",
        "## Section III: System Model & Feasible Set",
        f"- Range: `[{settings['model']['c_min']}, {settings['model']['c_max']}]`, "
        f"coprime with `{settings['model']['other_slotframes']}` -> **{len(valid_set)} valid slotframes**.",
        "",
        "## Section IV-A: Offline Surrogate Fitting (Table I)",
        _df_to_markdown(df_table1),
        "",
        "## Section V-B: Accuracy and Optimality Gap (Table II)",
        _df_to_markdown(df_table2),
        "",
        "### 100 Random Dirichlet(1,1,1) Weight Vectors (seed=42)",
        f"- Mean Optimality Gap (CVXPY): **{sec5b_summary['rand_mean_gap_pct']:.4f}%**",
        f"- Max Optimality Gap (CVXPY): **{sec5b_summary['rand_max_gap_pct']:.4f}%**",
        f"- Mean Optimality Gap (Static |C|=13): **{sec5b_summary['rand_static_mean_gap_pct']:.4f}%**",
        f"- Mean |Delta C| (CVXPY vs Exact): **{sec5b_summary['rand_mean_delta_c']:.2f} timeslots**",
        f"- Top-1 Exact Recovery Rate: **{sec5b_summary['rand_top1_pct']:.1f}%**",
        f"- Top-2 Hit Rate: **{sec5b_summary['rand_top2_pct']:.1f}%**",
        "",
        "## Section V-B / V-E: Solver Feasibility and Numerical Consistency (Table III)",
        _df_to_markdown(df_table3),
        "",
        "## Section V-C: Dynamic Adaptation Across 4 Zones (160 Iterations)",
        f"- Cumulative Regret (CVXPY Approx): **{sec5c_summary['regret_cvxpy']:.5f}**",
        f"- Cumulative Regret (ELISE RL sim ref): **{sec5c_summary['regret_elise_rl']:.5f}**",
        f"- Cumulative Regret (Stepwise Local Search): **{sec5c_summary['regret_stepwise']:.5f}**",
        f"- Cumulative Regret (Static |C|=13): **{sec5c_summary['regret_static']:.5f}**",
        "",
        "## Section V-D: Computational Runtime Comparison (Table IV)",
        _df_to_markdown(df_table4),
        "",
        "## Section V-E: Noise Robustness & 3-Cluster Continuous Timing Probe",
        "### Noise Robustness (Averaged Across 4 Standard Scenarios, 80 Trials Each)",
        _df_to_markdown(noise_agg),
        "",
        "### 3-Cluster Continuous QP vs. Extrapolated O(N^3) Search",
        _df_to_markdown(df_scale),
        "",
        "## Section V-F: Qualitative Comparison with ELISE Benchmarks",
        _df_to_markdown(
            df_zones[
                [
                    "zone",
                    "c_exact",
                    "c_cvxpy",
                    "c_elise_steady",
                    "cvxpy_gap_vs_exact_pct",
                    "elise_steady_gap_vs_exact_pct",
                    "cvxpy_conv_steps",
                    "elise_conv_steps",
                ]
            ]
        ),
        "",
        "## Generated Figures (`results/figures/`)",
        "- `fig2_surrogate_fit.png` (Report Fig. 2)",
        "- `fig3_optimality_gap.png` (Report Fig. 3)",
        "- `fig4_dynamic_adaptation.png` (Report Fig. 4)",
        "- `fig5_noise_and_scaling.png` (Report Fig. 5)",
        "- `fig6_elise_comparison.png` (Report Fig. 6)",
        "",
    ]
    (RESULTS_DIR / "report_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_custom_weights(weights, settings):
    """Solve for a custom preference weight triple (alpha, beta, gamma) without modifying results/."""
    a, b, g = [float(x) for x in weights]
    if any(w < 0.0 for w in (a, b, g)):
        raise ValueError("Weights must be nonnegative: alpha, beta, gamma >= 0.")
    if not np.isclose(a + b + g, 1.0, atol=1e-4):
        raise ValueError(f"Weights must sum to 1.0 (got {a + b + g:.6f}).")
    if g >= 1.0:
        raise ValueError("Reliability weight gamma must satisfy gamma < 1 for strict convexity.")

    m_cfg = settings["model"]
    model_coeffs = get_model_coeffs(settings)
    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    surrogates = prepare_convex_surrogates(
        valid, eps=float(m_cfg["surrogate_convexity_eps"]), model_coeffs=model_coeffs
    )
    solver = CVXPYSolverWrapper(
        valid, surrogates, c_min=m_cfg["c_min"], c_max=m_cfg["c_max"], model_coeffs=model_coeffs
    )

    t0 = time.perf_counter()
    c_exact, om_exact = solve_exact_enumeration(a, b, g, valid, model_coeffs=model_coeffs)
    t_exact_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    c_cvx, om_cvx, c_cont, diag = solver.solve_with_diagnostics(a, b, g)
    t_cvx_ms = (time.perf_counter() - t0) * 1e3

    c_stat, om_stat = solve_static_baseline(
        a, b, g, static_c=int(m_cfg["static_baseline_c"]), model_coeffs=model_coeffs
    )
    gap_cvx = (om_cvx - om_exact) / om_exact * 100.0
    gap_stat = (om_stat - om_exact) / om_exact * 100.0

    _banner(f"CUSTOM WEIGHTS SOLVE (alpha={a:.3f}, beta={b:.3f}, gamma={g:.3f})")
    print(f"Combined surrogate Omega_hat(c) = {diag['A']:.3e}*c^2 + {diag['B']:.3e}*c + {diag['E']:.4f}")
    print(f"DPP compliant          : {diag['is_dpp']}")
    print(f"Continuous QP optimum  : c_cont = {c_cont:.4f} (closed-form err = {diag['closed_form_err']:.2e})")
    print(f"Exact Enumeration      : c*     = {c_exact:2d} | Omega = {om_exact:.6f} | time = {t_exact_ms:.3f} ms")
    print(f"CVXPY Surrogate + Proj : c_cvx  = {c_cvx:2d} | Omega = {om_cvx:.6f} | gap = {gap_cvx:.4f}% | |dc| = {abs(c_cvx - c_exact)} | time = {t_cvx_ms:.3f} ms")
    print(f"Static Baseline        : c_stat = {c_stat:2d} | Omega = {om_stat:.6f} | gap = {gap_stat:.4f}% (coprime={is_coprime_slotframe(c_stat)})")
    print(
        f"Validation             : coprime={is_coprime_slotframe(c_cvx)}, "
        f"OSQP status={diag['cvxpy_status']}, prim_res={diag['prim_res']:.2e}, dual_res={diag['dual_res']:.2e}"
    )


def run_full_report(settings):
    """Run all experiments, export all tables/figures/summary, and print the live overview."""
    t_start = time.perf_counter()
    ensure_result_dirs()
    metadata = collect_environment_metadata()

    m_cfg = settings["model"]
    ref_planes = tuple(m_cfg["other_slotframes"])
    valid_set = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], ref_planes)

    _banner("1. SYSTEM MODEL & COPRIME FEASIBLE DOMAIN (SECTION III)")
    print(f"Slotframe range      : [{m_cfg['c_min']}, {m_cfg['c_max']}]")
    print(f"Reference planes     : {list(ref_planes)} (product = {math.prod(ref_planes)})")
    print(f"|A_valid|            : {len(valid_set)} coprime slotframes")
    print(f"First/Last candidates: {valid_set[:6].tolist()} ... {valid_set[-6:].tolist()}")

    _banner("2. STAGE 1: OFFLINE CONVEX SURROGATE FIT (SECTION IV-A / TABLE I)")
    surrogates, surrogate_diags, df_table1 = run_sec4_surrogate_fit(settings=settings)

    _banner("3. STAGE 2: ACCURACY & OPTIMALITY GAP (SECTION V-B / TABLE II)")
    df_sec5b, df_table2, sec5b_summary = run_sec5b_accuracy(settings=settings, surrogates=surrogates)

    _banner("4. DYNAMIC ADAPTATION REPLAY (SECTION V-C)")
    df_sec5c, sec5c_summary = run_sec5c_dynamic(settings=settings, surrogates=surrogates)

    _banner("5. RUNTIME COMPARISON (SECTION V-D / TABLE IV)")
    df_table4, _ = run_sec5d_runtime(settings=settings)

    _banner("6. NOISE ROBUSTNESS & 3-CLUSTER QP PROBE (SECTION V-E)")
    df_noise, df_scale, three_cluster_diag, noise_osqp_diag = run_sec5e_noise_scaling(
        settings=settings, surrogates=surrogates, skip_noise=False
    )

    _banner("7. QUALITATIVE ELISE COMPARISON (SECTION V-F)")
    df_zones, _, _ = run_sec5f_elise_compare(settings=settings, surrogates=surrogates)

    _banner("8. VALIDATION & TECHNICAL RELIABILITY SUMMARY (TABLE III)")
    df_table3 = build_validation_summary(
        surrogate_diags=surrogate_diags,
        df_sec5b=df_sec5b,
        df_sec5c=df_sec5c,
        three_cluster_diag=three_cluster_diag,
        valid_set=valid_set,
        settings=settings,
        noise_osqp_diag=noise_osqp_diag,
    )
    print(df_table3.to_string(index=False))

    _banner("9. GENERATING FIGURES & REPORT SUMMARY")
    generate_all_plots(settings=settings, surrogates=surrogates)
    write_report_summary(
        settings=settings,
        metadata=metadata,
        valid_set=valid_set,
        df_table1=df_table1,
        df_table2=df_table2,
        sec5b_summary=sec5b_summary,
        sec5c_summary=sec5c_summary,
        df_table3=df_table3,
        df_table4=df_table4,
        df_noise=df_noise,
        df_scale=df_scale,
        df_zones=df_zones,
    )

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    run_meta = {
        **metadata,
        "elapsed_sec": elapsed_sec,
        "settings": settings,
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    _banner(f"DONE in {elapsed_sec:.2f}s — ALL RESULTS GENERATED BY run_report.py")
    print(f"3-Cluster sol  : {[round(float(x), 3) for x in three_cluster_diag['c_sol']]} "
          f"(sum={three_cluster_diag['sum_c']:.2f}, err={three_cluster_diag['closed_form_max_err']:.2e}, "
          f"time={three_cluster_diag['cvxpy_3clusters_coupled_ms']:.3f} ms)")
    print(f"Tables         : {TABLES_DIR}")
    print(f"Figures        : {FIGURES_DIR}")
    print(f"Summary        : {RESULTS_DIR / 'report_summary.md'}")
    print(f"Metadata       : {RESULTS_DIR / 'run_metadata.json'}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete TSCH Convex Surrogate experiment, validation, plots, and summary."
    )
    parser.add_argument(
        "--weights",
        nargs=3,
        type=float,
        metavar=("ALPHA", "BETA", "GAMMA"),
        help="Optional: solve for a single custom weight triple (alpha, beta, gamma).",
    )
    args = parser.parse_args()
    settings = load_settings()

    with contextlib.redirect_stdout(_FilterPolishStdout(sys.stdout)):
        if args.weights is not None:
            run_custom_weights(args.weights, settings)
        else:
            run_full_report(settings)


if __name__ == "__main__":
    main()
