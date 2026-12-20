# Reproduction Summary: Convex Quadratic Surrogate Optimization for IEEE 802.15.4 TSCH

- **Generated (UTC)**: `2026-12-20T06:22:55.367500+00:00`
- **Python / Packages**: Python `3.13.5`, NumPy `2.5.5`, pandas `3.1.2`, Matplotlib `3.11.2`, CVXPY `1.9.4`, OSQP `1.1.3`
- **Platform**: `Windows-11-10.0.26340-SP0` (`Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`)

## Section III: System Model & Feasible Set
- Range: `[10, 70]`, coprime with `[7, 13, 17]` -> **43 valid slotframes**.

## Section IV-A: Offline Surrogate Fitting (Table I)
| Metric | a_m | b_m | d_m | a_m_ge_1e-8 | R2 | RMSE | Max_Residual | osqp_status | prim_res | dual_res |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Power P_tilde(c) | 1.290e-05 | -0.0015 | 0.9040 | Interior | 0.9493 | 0.0019 | 0.0055 | optimal | 7.278e-12 | 1.149e-14 |
| Delay D_tilde(c) | 1.003e-06 | 7.028e-04 | -0.0011 | Interior | 0.9999 | 1.242e-04 | 3.112e-04 | optimal | 1.233e-12 | 5.183e-16 |
| Reliability R_tilde(c) | 1.000e-08 | -2.768e-04 | 0.9650 | Active | 1.0000 | 2.673e-06 | 5.827e-06 | optimal | 3.304e-14 | 5.229e-15 |

## Section V-B: Accuracy and Optimality Gap (Table II)
| Scenario | alpha | beta | gamma | c_exact | c_cont | c_cvxpy | omega_exact | omega_cvxpy | gap_pct | abs_c_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Balanced | 0.4000 | 0.3000 | 0.3000 | 64 | 51.7476 | 54 | 1.0225 | 1.0228 | 0.0307 | 10 |
| Prioritized_Delay | 0.1000 | 0.8000 | 0.1000 | 10 | 10.0000 | 10 | 0.9607 | 0.9607 | 0.0000 | 0 |
| Prioritized_Power | 0.8000 | 0.1000 | 0.1000 | 69 | 64.4702 | 66 | 1.5463 | 1.5468 | 0.0312 | 3 |
| Prioritized_Reliability | 0.1000 | 0.1000 | 0.8000 | 37 | 46.9824 | 46 | 0.2804 | 0.2804 | 0.0133 | 9 |

### 100 Random Dirichlet(1,1,1) Weight Vectors (seed=42)
- Mean Optimality Gap (CVXPY): **0.0341%**
- Max Optimality Gap (CVXPY): **0.0948%**
- Mean Optimality Gap (Static |C|=13): **0.9265%**
- Mean |Delta C| (CVXPY vs Exact): **5.73 timeslots**
- Top-1 Exact Recovery Rate: **12.0%**
- Top-2 Hit Rate: **22.0%**

## Section V-B / V-E: Solver Feasibility and Numerical Consistency (Table III)
| Verification_Check | Observed_Result | Pass |
| --- | --- | --- |
| Stage 1 strict convexity (a_m >= 1e-08) | 3/3 metrics (100%) | True |
| Stage 2 DPP compliance (is_dcp(dpp=True)) | 104/104 (100.0%) | True |
| 1D box bounds c_cont in [10, 70] (Sec. V-B) | 104/104 (100.0%) | True |
| 1D coprimality c_cvxpy in A_valid (Sec. V-B) | 104/104 (100.0%) | True |
| Dynamic coprimality c_cvxpy in A_valid (Sec. V-C) | 160/160 (100.0%) | True |
| Nonnegative regret per step (Sec. V-C) | 160/160 (100.0%) | True |
| |c_cont - clip(-B/(2A), 10, 70)| (Sec. V-B) | Mean 1.93e-04, Max 1.78e-02 | True |
| OSQP optimal status (core logged solves) | 268/268 (100.0%) | True |
| OSQP optimal status (noisy MC solves, Sec. V-E) | 5120/5120 (100.0%) | True |
| OSQP max primal / dual residuals (core solves) | Max prim_res=3.23e-04, Max dual_res=2.96e-08 | True |
| 3-cluster QP bounds & sum >= 45 (Sec. V-E) | Feasible=True, sum=155.24 (slack), cf err=1.42e-14 | True |

## Section V-C: Dynamic Adaptation Across 4 Zones (160 Iterations)
- Cumulative Regret (CVXPY Approx): **0.03335**
- Cumulative Regret (ELISE RL sim ref): **0.82406**
- Cumulative Regret (Stepwise Local Search): **0.80419**
- Cumulative Regret (Static |C|=13): **1.65343**

## Section V-D: Computational Runtime Comparison (Table IV)
| Operation | Mean_ms | Std_ms | P95_ms | P99_ms |
| --- | --- | --- | --- | --- |
| Offline fitting | 19.0463 | 3.4260 | 25.9088 | 27.7670 |
| DPP initialization | 0.2735 | 0.0981 | 0.4564 | 0.6503 |
| CVXPY online solve | 1.7224 | 0.7587 | 3.1612 | 5.1488 |
| Exact enumeration | 1.0678 | 0.1869 | 1.4791 | 1.7250 |
| Stepwise search (per step) | 0.0978 | 0.0130 | 0.1187 | 0.1361 |

## Section V-E: Noise Robustness & 3-Cluster Continuous Timing Probe
### Noise Robustness (Averaged Across 4 Standard Scenarios, 80 Trials Each)
| noise_sigma | std_c_cvxpy | std_c_raw_noisy | mean_gap_cvxpy_pct | mean_gap_raw_noisy_pct |
| --- | --- | --- | --- | --- |
| 0.0000 | 0.0000 | 0.0000 | 0.0188 | 0.0000 |
| 0.0100 | 5.4300 | 12.1200 | 0.0536 | 0.1506 |
| 0.0200 | 8.6434 | 15.2254 | 0.0951 | 0.2636 |
| 0.0300 | 12.2089 | 15.4611 | 0.1465 | 0.2950 |
| 0.0500 | 14.8835 | 16.1497 | 0.2275 | 0.3237 |

### 3-Cluster Continuous QP vs. Extrapolated O(N^3) Search
| candidate_size_N | enum_1d_us | enum_3clusters_est_ms | cvxpy_3clusters_coupled_ms |
| --- | --- | --- | --- |
| 10.0000 | 31.7350 | 3.1735 | 1.2141 |
| 25.0000 | 32.4393 | 20.2746 | 1.2141 |
| 50.0000 | 31.4097 | 78.5242 | 1.2141 |
| 100.0000 | 30.1753 | 301.7533 | 1.2141 |
| 250.0000 | 30.9067 | 1931.6667 | 1.2141 |
| 500.0000 | 35.7997 | 8949.9167 | 1.2141 |
| 1000.0000 | 44.9623 | 4.496e+04 | 1.2141 |

## Section V-F: Qualitative Comparison with ELISE Benchmarks
| zone | c_exact | c_cvxpy | c_elise_steady | cvxpy_gap_vs_exact_pct | elise_steady_gap_vs_exact_pct | cvxpy_conv_steps | elise_conv_steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zone 1: Balanced | 64 | 54 | 18 | 0.0307 | 0.5079 | 1 | 3 |
| Zone 2: Delay | 10 | 10 | 11 | 0.0000 | 0.0026 | 1 | 3 |
| Zone 3: Power | 69 | 66 | 34 | 0.0312 | 0.7183 | 1 | 13 |
| Zone 4: Reliability | 37 | 46 | 12 | 0.0133 | 0.6575 | 1 | 13 |

## Generated Figures (`results/figures/`)
- `fig2_surrogate_fit.png` (Report Fig. 2)
- `fig3_optimality_gap.png` (Report Fig. 3)
- `fig4_dynamic_adaptation.png` (Report Fig. 4)
- `fig5_noise_and_scaling.png` (Report Fig. 5)
- `fig6_elise_comparison.png` (Report Fig. 6)
