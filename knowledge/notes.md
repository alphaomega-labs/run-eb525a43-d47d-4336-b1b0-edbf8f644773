# Knowledge Notes

## Corpus Snapshot (2026-03-29)

- Total canonical sources: 60
- Primary (paper/article/report): 58
- Recent (2023+): 58
- Seed links processed:
  - `https://arxiv.org/abs/2402.00854v4`
  - `https://github.com/ExtensityAI/benchmark`
  - `https://github.com/ExtensityAI/symbolicai`

## Core SymbolicAI Grounding

- `src_1f4bb2948d7a` captures the seed SymbolicAI framing: logic-based flow management, semantic parsing interfaces, and VERTEX trajectory scoring.
- `src_182ca0e3292b` and `src_2d30e7648342` provide implementation/benchmark scaffolding for reproducible workflows, including benchmark CLI/task flags and package install/setup traces.

## Added Recovery Sources (Direct Fetch)

- `src_8699cfaf2f17` AgentBench (2308.03688): multi-environment benchmark for LLM agents and failure-mode analysis.
- `src_90fa37f5f094` Language Agent Tree Search (2310.04406): search-based agent control for long-horizon decision making.
- `src_e451969ac801` Gorilla (2305.15334): API/tool grounding and retrieval-enhanced call generation.
- `src_08de91f48f84` LLM+P (2304.11477): planner-coupled symbolic decomposition for complex tasks.
- `src_53d17282c760` SWE-bench (2310.06770): repository-grounded software-agent benchmark with objective issue-resolution metrics.
- `src_ebf4e20f8273` AutoCodeRover (2402.18679): autonomous code-repair workflow using retrieval, patching, and validation loops.

## Cross-Paper Synthesis

- Objective/optimization: strong comparator papers converge on trajectory-level task success under environment/tool constraints.
- Baseline/ablation: benchmark papers stress comparator diversity and granular error taxonomies.
- Generalization/robustness/uncertainty: performance variance across environments remains a dominant risk, motivating explicit robustness reporting.
- Algorithm/pseudocode reuse: search- and planner-based control loops are reusable templates for SymbolicAI downstream methodology.
- Reproducibility signals: seed repos include explicit installation/configuration instructions and license files, enabling downstream artifact-backed method replication.

## Remaining Gaps

- Equation/theorem extraction remains sparse for survey-heavy sources and should be deepened in later phases.
- CPU-only execution constraints should be carried into experiment design feasibility.
