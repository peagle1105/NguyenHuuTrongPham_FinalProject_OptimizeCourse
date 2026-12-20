"""Comparison baselines and ELISE reference trajectory generator (Report Section V-A)."""

import numpy as np

from src.elise_benchmark import C_MAX, C_MIN, eval_objective


def _eval_obj(c, alpha, beta, gamma, model_coeffs=None):
    if model_coeffs is not None:
        p_c, d_c, r_c = model_coeffs
        return eval_objective(c, alpha, beta, gamma, p_coeffs=p_c, d_coeffs=d_c, r_coeffs=r_c)
    return eval_objective(c, alpha, beta, gamma)


def solve_exact_enumeration(alpha, beta, gamma, valid_set, model_coeffs=None):
    """Exact exhaustive enumeration over A_valid (ground-truth discrete global optimum)."""
    costs = np.array([_eval_obj(c, alpha, beta, gamma, model_coeffs) for c in valid_set])
    best_idx = int(np.argmin(costs))
    return int(valid_set[best_idx]), float(costs[best_idx])


def step_local_search(current_c, alpha, beta, gamma, valid_set, model_coeffs=None):
    """Stepwise local search moving at most one neighbor along A_valid per iteration."""
    valid_list = list(map(int, valid_set))
    idx = valid_list.index(int(current_c))
    candidates = [valid_list[idx]]
    if idx > 0:
        candidates.append(valid_list[idx - 1])
    if idx < len(valid_list) - 1:
        candidates.append(valid_list[idx + 1])

    best_c = min(candidates, key=lambda c: _eval_obj(c, alpha, beta, gamma, model_coeffs))
    return int(best_c), float(_eval_obj(best_c, alpha, beta, gamma, model_coeffs))


def solve_static_baseline(alpha, beta, gamma, static_c=13, model_coeffs=None):
    """Static reference schedule (|C|=13, external to A_valid since gcd(13, 1547)=13)."""
    return int(static_c), float(_eval_obj(static_c, alpha, beta, gamma, model_coeffs))


def simulate_elise_rl_zone_steps(start_c, target_c, n_steps=40, conv_steps=3, rng=None):
    """
    Construct qualitative ELISE PPO reference trajectory from published steady-state
    slotframes and convergence step counts with +/-1 discrete jitter.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    traj = []
    curr = int(start_c)
    for s in range(n_steps):
        if s < conv_steps:
            frac = (s + 1) / max(1, conv_steps)
            nxt = int(round(start_c + frac * (target_c - start_c)))
            if s < conv_steps - 1 and nxt == target_c and start_c != target_c:
                nxt = int(round(start_c + 0.5 * (target_c - start_c)))
            curr = nxt
        else:
            jitter = int(rng.choice([-1, 0, 0, 0, 1]))
            curr = int(np.clip(target_c + jitter, C_MIN, C_MAX))
        traj.append(curr)
    return traj
