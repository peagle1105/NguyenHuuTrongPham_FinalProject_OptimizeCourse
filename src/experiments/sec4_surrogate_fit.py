"""Report Section IV-A: Offline Convex Quadratic Surrogate Fitting (Table I)."""

import pandas as pd

from src.config import TABLES_DIR, ensure_result_dirs, load_settings
from src.convex_surrogate import prepare_convex_surrogates
from src.elise_benchmark import get_model_coeffs, get_valid_slotframes


def run_sec4_surrogate_fit(settings=None):
    """Fit offline strictly convex quadratic surrogates and export Table I."""
    ensure_result_dirs()
    if settings is None:
        settings = load_settings()

    m_cfg = settings["model"]
    model_coeffs = get_model_coeffs(settings)
    valid = get_valid_slotframes(m_cfg["c_min"], m_cfg["c_max"], tuple(m_cfg["other_slotframes"]))
    eps = float(m_cfg["surrogate_convexity_eps"])

    surrogates, diags = prepare_convex_surrogates(
        valid, eps=eps, return_diagnostics=True, model_coeffs=model_coeffs
    )

    metric_labels = {
        "P": "Power P_tilde(c)",
        "D": "Delay D_tilde(c)",
        "R": "Reliability R_tilde(c)",
    }

    rows = []
    for key in ("P", "D", "R"):
        d = diags[key]
        rows.append({
            "Metric": metric_labels[key],
            "a_m": d["a_m"],
            "b_m": d["b_m"],
            "d_m": d["d_m"],
            "a_m_ge_1e-8": d["constraint_status"],
            "R2": d["r2"],
            "RMSE": d["rmse"],
            "Max_Residual": d["max_residual"],
            "osqp_status": d["cvxpy_status"],
            "prim_res": d["prim_res"],
            "dual_res": d["dual_res"],
        })

    df_table1 = pd.DataFrame(rows)
    df_table1.to_csv(TABLES_DIR / "table1_surrogate_fit.csv", index=False)

    print("=== SECTION IV-A: OFFLINE SURROGATE FITTING (TABLE I) ===")
    print(df_table1.to_string(index=False))
    return surrogates, diags, df_table1


if __name__ == "__main__":
    run_sec4_surrogate_fit()
