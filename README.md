# Convex Quadratic Surrogate Optimization for IEEE 802.15.4 TSCH Slotframe Selection: An Empirical Evaluation Under Dynamic Priorities and Noise

Run `run_report.py` to execute all experiments, validation checks, tables, figures, and summary output in one step.

## Step-by-Step Setup and Run

### 1. Clone the repository and open the project folder

```bash
git clone https://github.com/peagle1105/NguyenHuuTrongPham_FinalProject_OptimizeCourse.git
cd NguyenHuuTrongPham_FinalProject_OptimizeCourse
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install required packages

```bash
pip install -r requirements.txt
```

### 4. Run `run_report.py` to generate all results

```bash
python run_report.py
```

_(Optional)_ To test a single custom weight triple $(\alpha, \beta, \gamma)$ without overwriting `results/`:

```bash
python run_report.py --weights 0.5 0.3 0.2
```

Expected runtime for `python run_report.py` is roughly **20 seconds** on a modern laptop CPU (Python 3.13 + CVXPY/OSQP).

## Repository Structure & Attribution

- `config/experiment_settings.json` — Centralized model coefficients, standard scenarios, seeds, and runtime parameters
- `src/elise_benchmark.py` — **Reproduced** ELISE empirical polynomials, coprime domain, scalarization, and published RL/testbed reference numbers
- `src/convex_surrogate.py` — **Original** Stage 1 offline convex quadratic fitting, Stage 2 DPP-OSQP solver + 3-point local discrete projection, and 3-cluster continuous QP timing probe
- `src/baselines.py` — Exact enumeration, stepwise local search, static reference schedule, and ELISE reference trajectory helper
- `src/validation.py` — Feasibility, coprimality, closed-form consistency, and OSQP status/residual verification (core + noisy MC solves)
- `src/experiments/` — Modular experiment runners (`sec4`, `sec5b`–`sec5f`)
- `src/plotting.py` — Report-aligned figure generation (`fig2`–`fig6`)

## Output Files

Running `python run_report.py` prints the full summary in the terminal and writes all outputs to `results/`:

- `results/tables/table1_surrogate_fit.csv` — Table I (offline surrogate fit)
- `results/tables/table2_standard_scenarios.csv` — Table II (standard scenarios)
- `results/tables/table3_validation_summary.csv` — Table III (validation and solver residuals)
- `results/tables/table4_runtime_comparison.csv` — Table IV (runtime comparison)
- `results/figures/fig2_surrogate_fit.png` through `fig6_elise_comparison.png` — Figures 2–6
- `results/raw/` — Per-trial CSV logs
- `results/report_summary.md` — Markdown summary of all results
- `results/run_metadata.json` — Environment and configuration snapshot
