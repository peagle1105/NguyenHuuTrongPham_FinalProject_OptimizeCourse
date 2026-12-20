"""Original two-stage convex quadratic surrogate method (Report Section IV).

Stage 1: Offline strictly convex quadratic surrogate fitting via constrained least squares in CVXPY.
Stage 2: Online DPP-compliant quadratic program solved with warm-started OSQP and 3-point discrete projection.
Also includes the continuous 3-cluster coupled QP timing probe (Eqs. 19-21).
"""

from typing import Any, Literal, cast, overload

import cvxpy as cp
from cvxpy.constraints.constraint import Constraint
import numpy as np

from src.elise_benchmark import eval_metrics, eval_objective


def extract_osqp_diagnostics(problem):
    """Extract CVXPY termination status and OSQP solver residuals safely."""
    stats = getattr(problem, "solver_stats", None)
    extra = getattr(stats, "extra_stats", None) if stats is not None else None
    info = getattr(extra, "info", None) if extra is not None else None

    def _get_field(obj: Any, name: str, default: Any = np.nan) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    prim_res = _get_field(info, "prim_res")
    dual_res = _get_field(info, "dual_res")
    duality_gap = _get_field(info, "duality_gap")
    rel_kkt_error = _get_field(info, "rel_kkt_error")
    osqp_status = _get_field(info, "status", None)

    solve_time = getattr(stats, "solve_time", None) if stats is not None else None
    num_iters = getattr(stats, "num_iters", None) if stats is not None else None

    return {
        "cvxpy_status": str(getattr(problem, "status", "unknown")),
        "osqp_status": str(osqp_status) if osqp_status is not None else "unknown",
        "solver_name": str(getattr(stats, "solver_name", "unknown")) if stats is not None else "unknown",
        "num_iters": int(num_iters) if num_iters is not None else -1,
        "solve_time_ms": float(solve_time * 1e3) if solve_time is not None else np.nan,
        "prim_res": float(prim_res) if prim_res is not None else np.nan,
        "dual_res": float(dual_res) if dual_res is not None else np.nan,
        "duality_gap": float(duality_gap) if duality_gap is not None else np.nan,
        "rel_kkt_error": float(rel_kkt_error) if rel_kkt_error is not None else np.nan,
    }


def _extract_scalar(var: cp.Variable, label: str, status: Any) -> float:
    """Extract a scalar float from a solved CVXPY Variable, raising if unsolved."""
    val = var.value
    if val is None:
        raise RuntimeError(f"{label} failed with status {status}.")
    return float(np.asarray(val, dtype=float).item())


@overload
def fit_convex_quadratic_surrogate_cvxpy(
    c_samples: Any,
    y_samples: Any,
    eps: float = 1e-8,
    return_diagnostics: Literal[False] = False,
) -> tuple[float, float, float]: ...


@overload
def fit_convex_quadratic_surrogate_cvxpy(
    c_samples: Any,
    y_samples: Any,
    eps: float = 1e-8,
    *,
    return_diagnostics: Literal[True],
) -> tuple[tuple[float, float, float], dict[str, Any]]: ...


def fit_convex_quadratic_surrogate_cvxpy(c_samples, y_samples, eps=1e-8, return_diagnostics=False):
    """
    Fit a strictly convex quadratic surrogate q(c) = a*c^2 + b*c + d via CVXPY/OSQP (Eqs. 8-9).
    """
    c_arr = np.asarray(c_samples, dtype=float)
    y_arr = np.asarray(y_samples, dtype=float)

    a_var = cp.Variable()
    b_var = cp.Variable()
    d_var = cp.Variable()

    pred = a_var * (c_arr ** 2) + b_var * c_arr + d_var
    objective = cp.Minimize(cp.sum_squares(pred - y_arr))
    constraints: list[Constraint] = [a_var >= eps]

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP)

    a_val = _extract_scalar(a_var, "Convex surrogate fit", prob.status)
    b_val = _extract_scalar(b_var, "Convex surrogate fit", prob.status)
    d_val = _extract_scalar(d_var, "Convex surrogate fit", prob.status)

    if not return_diagnostics:
        return a_val, b_val, d_val

    y_hat = a_val * (c_arr ** 2) + b_val * c_arr + d_val
    residuals = y_hat - y_arr
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    max_residual = float(np.max(np.abs(residuals)))
    constraint_status = "Active" if abs(a_val - eps) <= 1e-10 else "Interior"

    diag = {
        "a_m": a_val,
        "b_m": b_val,
        "d_m": d_val,
        "constraint_status": constraint_status,
        "r2": r2,
        "rmse": rmse,
        "max_residual": max_residual,
        **extract_osqp_diagnostics(prob),
    }
    return (a_val, b_val, d_val), diag


class ConvexQuadraticSurrogateFitter:
    """
    Reusable DPP-compliant CVXPY/OSQP fitter for q(c) = a*c^2 + b*c + d with a >= eps.
    Avoids rebuilding the CVXPY problem and calling OSQP setup() repeatedly on the same c_samples.
    """

    def __init__(self, c_samples: Any, eps: float = 1e-8):
        self.c_arr = np.asarray(c_samples, dtype=float)
        if self.c_arr.size == 0:
            raise ValueError("c_samples must be non-empty.")
        self.eps = float(eps)

        self.a_var = cp.Variable()
        self.b_var = cp.Variable()
        self.d_var = cp.Variable()
        self.y_param = cp.Parameter(self.c_arr.size, name="y_samples")

        pred = self.a_var * (self.c_arr ** 2) + self.b_var * self.c_arr + self.d_var
        objective = cp.Minimize(cp.sum_squares(pred - self.y_param))
        constraints: list[Constraint] = [self.a_var >= self.eps]
        self.problem = cp.Problem(objective, constraints)

    def fit(self, y_samples: Any, solver: Any = cp.OSQP, warm_start: bool = False, return_status: bool = False) -> Any:
        """Fit surrogate coefficients for a new observation vector y_samples."""
        y_arr = np.asarray(y_samples, dtype=float)
        if y_arr.shape != self.c_arr.shape:
            raise ValueError(f"Expected y_samples shape {self.c_arr.shape}, got {y_arr.shape}.")
        self.y_param.value = y_arr
        self.problem.solve(solver=solver, warm_start=warm_start)

        a_val = _extract_scalar(self.a_var, "Convex surrogate fit", self.problem.status)
        b_val = _extract_scalar(self.b_var, "Convex surrogate fit", self.problem.status)
        d_val = _extract_scalar(self.d_var, "Convex surrogate fit", self.problem.status)
        if return_status:
            return (a_val, b_val, d_val), str(self.problem.status)
        return a_val, b_val, d_val


@overload
def prepare_convex_surrogates(
    valid_set: Any,
    noise_std: float = 0.0,
    rng: Any = None,
    eps: float = 1e-8,
    return_diagnostics: Literal[False] = False,
    noise_scales: dict[str, float] | None = None,
    model_coeffs: tuple[Any, Any, Any] | None = None,
) -> dict[str, tuple[float, float, float]]: ...


@overload
def prepare_convex_surrogates(
    valid_set: Any,
    noise_std: float = 0.0,
    rng: Any = None,
    eps: float = 1e-8,
    *,
    return_diagnostics: Literal[True],
    noise_scales: dict[str, float] | None = None,
    model_coeffs: tuple[Any, Any, Any] | None = None,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, dict[str, Any]]]: ...


def prepare_convex_surrogates(
    valid_set,
    noise_std=0.0,
    rng=None,
    eps=1e-8,
    return_diagnostics=False,
    noise_scales=None,
    model_coeffs=None,
):
    """Offline Stage 1: Fit convex quadratic surrogates for P_tilde, D_tilde, and R_tilde."""
    if rng is None:
        rng = np.random.default_rng(42)

    p_c, d_c, r_c = model_coeffs if model_coeffs is not None else (None, None, None)
    p_vals, d_vals, r_vals = eval_metrics(valid_set, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)
    if noise_std > 0.0:
        scales = noise_scales or {"P": 0.1, "D": 0.2, "R": 1.0}
        p_vals = p_vals + rng.normal(0.0, noise_std * float(scales["P"]), size=len(valid_set))
        d_vals = d_vals + rng.normal(0.0, noise_std * float(scales["D"]), size=len(valid_set))
        r_vals = r_vals + rng.normal(0.0, noise_std * float(scales["R"]), size=len(valid_set))

    if not return_diagnostics:
        p_quad = fit_convex_quadratic_surrogate_cvxpy(valid_set, p_vals, eps=eps)
        d_quad = fit_convex_quadratic_surrogate_cvxpy(valid_set, d_vals, eps=eps)
        r_quad = fit_convex_quadratic_surrogate_cvxpy(valid_set, r_vals, eps=eps)
        return {"P": p_quad, "D": d_quad, "R": r_quad}

    p_quad, p_diag = fit_convex_quadratic_surrogate_cvxpy(valid_set, p_vals, eps=eps, return_diagnostics=True)
    d_quad, d_diag = fit_convex_quadratic_surrogate_cvxpy(valid_set, d_vals, eps=eps, return_diagnostics=True)
    r_quad, r_diag = fit_convex_quadratic_surrogate_cvxpy(valid_set, r_vals, eps=eps, return_diagnostics=True)
    return {"P": p_quad, "D": d_quad, "R": r_quad}, {"P": p_diag, "D": d_diag, "R": r_diag}


def compute_combined_surrogate_coeffs(surrogates, alpha, beta, gamma):
    """Combine per-metric surrogates into Omega_hat(c) = A*c^2 + B*c + E (Eqs. 11-13)."""
    a_p, b_p, d_p = surrogates["P"]
    a_d, b_d, d_d = surrogates["D"]
    a_r, b_r, d_r = surrogates["R"]

    w_r = 1.0 - gamma
    A = float(alpha * a_p + beta * a_d + w_r * a_r)
    B = float(alpha * b_p + beta * b_d + w_r * b_r)
    E = float(alpha * d_p + beta * d_d + w_r * d_r)
    return A, B, E


def project_to_valid_set(c_cont, valid_set, alpha=None, beta=None, gamma=None, objective_fn=None):
    """
    Project continuous optimum c_cont onto A_valid via 3-point local neighborhood N(c_cont)
    evaluated on objective_fn if provided, or the exact empirical objective (Eqs. 17-18).
    """
    valid_arr = np.sort(np.asarray(valid_set, dtype=int))
    if valid_arr.size == 0:
        raise ValueError("valid_set must be non-empty.")
    idx_closest = int(np.argmin(np.abs(valid_arr - c_cont)))

    if objective_fn is None and (alpha is None or beta is None or gamma is None):
        return int(valid_arr[idx_closest])

    candidates = {int(valid_arr[idx_closest])}
    if idx_closest > 0:
        candidates.add(int(valid_arr[idx_closest - 1]))
    if idx_closest < len(valid_arr) - 1:
        candidates.add(int(valid_arr[idx_closest + 1]))

    if objective_fn is not None:
        best_c = min(candidates, key=objective_fn)
    else:
        best_c = min(candidates, key=lambda c: eval_objective(c, alpha, beta, gamma))
    return int(best_c)


class CVXPYSolverWrapper:
    """
    Stage 2 Online DPP-OSQP wrapper for the 1D box-constrained QP (Eqs. 15-16):
        minimize_{c}   A * c^2 + B * c + E
        subject to     c_min <= c <= c_max
    """

    def __init__(self, valid_set, surrogates, c_min=None, c_max=None, model_coeffs=None):
        self.valid_set = np.asarray(valid_set, dtype=int)
        if self.valid_set.size == 0:
            raise ValueError("valid_set must be non-empty.")
        self.surrogates = surrogates
        self.c_min = float(c_min) if c_min is not None else float(np.min(self.valid_set))
        self.c_max = float(c_max) if c_max is not None else float(np.max(self.valid_set))
        self.model_coeffs = model_coeffs

        self.c_var = cp.Variable(name="slotframe_size")
        self.A_param = cp.Parameter(nonneg=True, name="A_quad")
        self.B_param = cp.Parameter(name="B_lin")
        self.D_param = cp.Parameter(name="D_const")

        objective = cp.Minimize(
            self.A_param * cp.square(self.c_var) + self.B_param * self.c_var + self.D_param
        )
        constraints: list[Constraint] = [
            self.c_var >= self.c_min,
            self.c_var <= self.c_max,
        ]
        self.problem = cp.Problem(objective, constraints)

    def _eval_obj(self, c, alpha, beta, gamma):
        if self.model_coeffs is not None:
            p_c, d_c, r_c = self.model_coeffs
            return eval_objective(c, alpha, beta, gamma, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)
        return eval_objective(c, alpha, beta, gamma)

    def is_dpp(self):
        """Return whether the CVXPY problem satisfies Disciplined Parametrized Programming."""
        return bool(cast(Any, self.problem).is_dcp(dpp=True))

    def _set_parameters(self, alpha, beta, gamma):
        A_raw, B_val, E_val = compute_combined_surrogate_coeffs(self.surrogates, alpha, beta, gamma)
        A_val = max(0.0, float(A_raw))
        self.A_param.value = A_val
        self.B_param.value = B_val
        self.D_param.value = E_val
        return A_val, B_val, E_val

    def solve(self, alpha, beta, gamma, solver=cp.OSQP, warm_start=True, projection_objective_fn=None):
        """Fast online solve path used for runtime benchmarking and noisy trials."""
        self._set_parameters(alpha, beta, gamma)
        self.problem.solve(solver=solver, warm_start=warm_start)
        c_cont = _extract_scalar(self.c_var, "Online QP solve", self.problem.status)

        proj_fn = projection_objective_fn
        if proj_fn is None:
            proj_fn = lambda c: self._eval_obj(c, alpha, beta, gamma)
        c_discrete = project_to_valid_set(c_cont, self.valid_set, alpha, beta, gamma, objective_fn=proj_fn)
        omega_val = self._eval_obj(c_discrete, alpha, beta, gamma)
        return c_discrete, float(omega_val), c_cont

    def solve_with_diagnostics(self, alpha, beta, gamma, solver=cp.OSQP, projection_objective_fn=None):
        """Online solve returning full OSQP diagnostics and analytical closed-form verification."""
        A_val, B_val, E_val = self._set_parameters(alpha, beta, gamma)
        self.problem.solve(solver=solver, warm_start=True)
        c_cont = _extract_scalar(self.c_var, "Online QP solve", self.problem.status)

        proj_fn = projection_objective_fn
        if proj_fn is None:
            proj_fn = lambda c: self._eval_obj(c, alpha, beta, gamma)
        c_discrete = project_to_valid_set(c_cont, self.valid_set, alpha, beta, gamma, objective_fn=proj_fn)
        omega_val = float(self._eval_obj(c_discrete, alpha, beta, gamma))

        if A_val > 0.0:
            c_closed_form = float(np.clip(-B_val / (2.0 * A_val), self.c_min, self.c_max))
        else:
            c_closed_form = float(self.c_max) if B_val < 0.0 else float(self.c_min)
        diag = {
            "A": A_val,
            "B": B_val,
            "E": E_val,
            "c_closed_form": c_closed_form,
            "closed_form_err": abs(c_cont - c_closed_form),
            "is_dpp": self.is_dpp(),
            **extract_osqp_diagnostics(self.problem),
        }
        return c_discrete, omega_val, c_cont, diag


def build_three_cluster_qp(A_val, B_val, c_min=10.0, c_max=70.0, c_budget=45.0, K=3):
    """Build continuous K-cluster coupled QP probe (Eqs. 19-21)."""
    c_vec = cp.Variable(K)
    obj_multi = cp.Minimize(cp.sum(A_val * cp.square(c_vec) + B_val * c_vec))
    cons_multi: list[Constraint] = [
        c_vec >= c_min,
        c_vec <= c_max,
        cast(Constraint, cp.sum(c_vec) >= c_budget),
    ]
    prob_multi = cp.Problem(obj_multi, cons_multi)
    return prob_multi, c_vec


def three_cluster_closed_form(A_val, B_val, c_min=10.0, c_max=70.0, c_budget=45.0, K=3):
    """Analytical symmetric closed-form optimum for the homogeneous K-cluster QP."""
    if A_val <= 0.0:
        c_k = c_max if B_val < 0.0 else min(max(c_min, c_budget / K), c_max)
        return np.full(K, float(c_k), dtype=float)
    unconstrained = -B_val / (2.0 * A_val)
    c_k = min(max(unconstrained, c_budget / K, c_min), c_max)
    return np.full(K, float(c_k), dtype=float)
