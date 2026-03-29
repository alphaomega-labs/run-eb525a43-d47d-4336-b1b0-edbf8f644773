from pathlib import Path

from symbolicai_validation.sympy_audit import run_sympy_audit


def test_sympy_outputs(tmp_path: Path) -> None:
    out = run_sympy_audit(tmp_path)
    assert Path(out["report_md"]).exists()
    assert Path(out["obligation_csv"]).exists()
    assert Path(out["counterexample_csv"]).exists()
