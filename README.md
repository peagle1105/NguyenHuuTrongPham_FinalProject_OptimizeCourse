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
.\.venv\Scripts\Activate.ps1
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
