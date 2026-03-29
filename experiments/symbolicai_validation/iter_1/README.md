# SymbolicAI Validation Simulation (iter_1)

## Goal
Execute the validation_simulation phase for the selected constrained-router + metric-bridge path using reproducible synthetic benchmark slices tied to experiment_design claims, plus theorem-obligation SymPy audits.

## Setup
- Python 3.11+
- Install dependencies in a venv (see run commands in phase output).

## Run
```bash
PYTHONPATH=src python run_experiments.py \
  --workspace-root /app/outputs/runs/eb525a43-d47d-4336-b1b0-edbf8f644773/workspace \
  --output-dir /app/outputs/runs/eb525a43-d47d-4336-b1b0-edbf8f644773/workspace/experiments/symbolicai_validation/iter_1 \
  --config /app/outputs/runs/eb525a43-d47d-4336-b1b0-edbf8f644773/workspace/experiments/symbolicai_validation/iter_1/configs/experiment_config.json
```

## Outputs
- Experiment artifacts: `experiments/symbolicai_validation/iter_1/artifacts/`
- Figures (PDF): `paper/figures/iter_1/`
- Tables: `paper/tables/iter_1/`
- Datasets: `paper/data/iter_1/`
- Results summary: `experiments/symbolicai_validation/iter_1/results_summary.json`

## Reproducibility Notes
- Seeds: 11, 23, 37, 73, 101
- All experiment runs append metadata to `experiments/experiment_log.jsonl`.
- Negative results are logged to `experiments/negative_results/*.jsonl`.
