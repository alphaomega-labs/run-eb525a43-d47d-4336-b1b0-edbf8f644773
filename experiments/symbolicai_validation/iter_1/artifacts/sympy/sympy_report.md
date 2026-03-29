# SymPy Validation Report (iter_1)

## C1: Constrained Router Optimality
- C1-O1: simplex/subgradient symbolic form check.
- C1-O2: regret non-negativity decomposition.
- C1-O3: static comparator boundary with V_T=0.

## C2: VERTEX-Native Bridge
- C2-O1: class inclusion F0 subset F1.
- C2-O2: Gamma derivation consistency.
- C2-O3: regularization monotonicity check.

## C3: Uncertainty Acceptance
- C3-O1: predicate rearrangement.
- C3-O2: monotonicity in n and delta.
- C3-O3: boundary handling with small n / large delta.

## Boundary and Failure Cases
- Counterexamples generated for A1, A3, and A6 assumption failures.

## Machine-readable Artifacts
- experiments/symbolicai_validation/iter_1/artifacts/sympy/theorem_obligation_matrix.csv
- experiments/symbolicai_validation/iter_1/artifacts/sympy/acceptance_boundary_table.csv
- experiments/symbolicai_validation/iter_1/artifacts/sympy/theorem_counterexamples.csv