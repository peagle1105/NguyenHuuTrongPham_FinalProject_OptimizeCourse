"""Reproduced ELISE [3] empirical performance models, coprime domain, and published benchmarks.

Attribution:
- Empirical polynomials P_tilde(c), D_tilde(c), R_tilde(c), scalarization Omega(c; alpha, beta, gamma),
  and published RL/testbed reference numbers in ELISE_PUBLISHED_BENCHMARKS are reproduced from
  Jurado-Lasso et al., "ELISE: A Reinforcement Learning Framework to Optimize the Slotframe Size of
  the TSCH Protocol in IoT Networks" (IEEE Systems Journal, 2024).
- Reference active slotframe lengths {7, 13, 17} are simulation choices used to instantiate Eq. (1).
"""

import math
import numpy as np


C_MIN = 10
C_MAX = 70
OTHER_SLOTFRAMES = (7, 13, 17)

P_COEFFS = np.array([1.14e-08, -2.22e-06, 1.60e-04, -5.27e-03, 9.35e-01])
D_COEFFS = np.array([-2.99e-08, 4.52e-06, 5.81e-04, 1.03e-04])
R_COEFFS = np.array([-2.76e-04, 9.65e-01])

STANDARD_SCENARIOS = {
    "Balanced": (0.4, 0.3, 0.3),
    "Prioritized_Delay": (0.1, 0.8, 0.1),
    "Prioritized_Power": (0.8, 0.1, 0.1),
    "Prioritized_Reliability": (0.1, 0.1, 0.8),
}

# Published ELISE testbed / RL benchmark reference values (Section V-C & V-D, Table III, Fig. 10 & 11)
ELISE_PUBLISHED_BENCHMARKS = {
    "training_timesteps_k": [0, 20, 40, 50, 60, 80, 100],
    "ppo_learning_reward": [49.0, 55.8, 56.3, 56.3, 56.3, 56.3, 56.2],
    "dqn_learning_reward": [49.0, 54.8, 55.8, 56.2, 55.5, 55.0, 55.0],
    "a2c_learning_reward": [45.5, 52.0, 53.5, 53.0, 55.2, 54.5, 53.8],
    "eval_100_ep_reward": {
        "PPO": (56.44, 0.11),
        "A2C": (56.37, 0.14),
        "DQN": (56.34, 0.15),
    },
    "zones": {
        "Zone 1: Balanced": {
            "weights": (0.4, 0.3, 0.3),
            "elise_steady_c": 18,
            "elise_convergence_steps": 3,
            "elise_power_uw": 4443.0,
            "elise_delay_ms": 220.0,
            "elise_reliability": 0.95,
            "elise_immediate_reward": 1.13,
            "orchestra_power_uw": 4560.0,
            "orchestra_delay_ms": 140.0,
            "orchestra_reliability": 0.96,
        },
        "Zone 2: Delay": {
            "weights": (0.1, 0.8, 0.1),
            "elise_steady_c": 11,
            "elise_convergence_steps": 3,
            "elise_power_uw": 4540.0,
            "elise_delay_ms": 125.0,
            "elise_reliability": 0.95,
            "elise_immediate_reward": 1.13,
            "orchestra_power_uw": 4560.0,
            "orchestra_delay_ms": 140.0,
            "orchestra_reliability": 0.96,
        },
        "Zone 3: Power": {
            "weights": (0.8, 0.1, 0.1),
            "elise_steady_c": 34,
            "elise_convergence_steps": 13,
            "elise_power_uw": 4367.0,
            "elise_delay_ms": 470.0,
            "elise_reliability": 0.95,
            "elise_immediate_reward": 1.14,
            "orchestra_power_uw": 4560.0,
            "orchestra_delay_ms": 140.0,
            "orchestra_reliability": 0.96,
        },
        "Zone 4: Reliability": {
            "weights": (0.1, 0.1, 0.8),
            "elise_steady_c": 12,
            "elise_convergence_steps": 13,
            "elise_power_uw": 4510.0,
            "elise_delay_ms": 145.0,
            "elise_reliability": 0.95,
            "elise_immediate_reward": 1.13,
            "orchestra_power_uw": 4560.0,
            "orchestra_delay_ms": 140.0,
            "orchestra_reliability": 0.96,
        },
    },
    "testbed_iteration_sec": 240.0,
    "cooja_iteration_sec": 30.0,
    "training_timesteps_ref": 50000,
}


def get_valid_slotframes(c_min=C_MIN, c_max=C_MAX, other_slotframes=OTHER_SLOTFRAMES):
    """Return feasible discrete slotframe set A_valid satisfying coprimality (Eq. 1)."""
    valid = []
    for c in range(c_min, c_max + 1):
        if all(math.gcd(c, sf) == 1 for sf in other_slotframes):
            valid.append(c)
    return np.array(valid, dtype=int)


def is_coprime_slotframe(c, other_slotframes=OTHER_SLOTFRAMES, c_min=C_MIN, c_max=C_MAX):
    """Check whether integer slotframe c lies in A_valid."""
    c_int = int(c)
    if c_int != c or c_int < c_min or c_int > c_max:
        return False
    return all(math.gcd(c_int, sf) == 1 for sf in other_slotframes)


def get_model_coeffs(settings=None):
    """Return (p_coeffs, d_coeffs, r_coeffs) from settings JSON, falling back to module defaults."""
    if settings is None or "model" not in settings:
        return P_COEFFS.copy(), D_COEFFS.copy(), R_COEFFS.copy()
    m = settings["model"]
    return (
        np.asarray(m.get("p_coeffs", P_COEFFS), dtype=float),
        np.asarray(m.get("d_coeffs", D_COEFFS), dtype=float),
        np.asarray(m.get("r_coeffs", R_COEFFS), dtype=float),
    )


def eval_metrics(c, p_coeffs=None, d_coeffs=None, r_coeffs=None):
    """Evaluate normalized empirical metrics P_tilde(c), D_tilde(c), R_tilde(c) (Eqs. 2-4)."""
    pc = P_COEFFS if p_coeffs is None else p_coeffs
    dc = D_COEFFS if d_coeffs is None else d_coeffs
    rc = R_COEFFS if r_coeffs is None else r_coeffs
    p_tilde = np.polyval(pc, c)
    d_tilde = np.polyval(dc, c)
    r_tilde = np.polyval(rc, c)
    return p_tilde, d_tilde, r_tilde


def eval_objective(c, alpha, beta, gamma, w2=1.0, p_coeffs=None, d_coeffs=None, r_coeffs=None):
    """Evaluate static multi-objective cost Omega(c; alpha, beta, gamma) (Eq. 5)."""
    p_tilde, d_tilde, r_tilde = eval_metrics(c, p_coeffs=p_coeffs, d_coeffs=d_coeffs, r_coeffs=r_coeffs)
    w1 = alpha * p_tilde + beta * d_tilde + (1.0 - gamma) * r_tilde
    return w1 * w2
