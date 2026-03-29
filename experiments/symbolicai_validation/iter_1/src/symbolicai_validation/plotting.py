from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def configure_theme() -> None:
    sns.set_theme(style="whitegrid", context="talk", palette="colorblind")


def save_router_figure(router_summary: pd.DataFrame, frontier: pd.DataFrame, regrets: pd.DataFrame, path: Path) -> None:
    configure_theme()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    ax0 = axes[0]
    for baseline in ["Proposed_Router", "OR_Toolformer", "SymbolicAI_fixed_route"]:
        sub = router_summary[router_summary["baseline"] == baseline]
        ax0.plot(sub["B_cpu"], sub["joint_objective_J_mean"], marker="o", label=baseline)
    ax0.set_xlabel("CPU Budget per Episode (seconds)")
    ax0.set_ylabel("Joint Objective J")
    ax0.set_title("Objective vs Budget")
    ax0.legend(fontsize=8)

    ax1 = axes[1]
    f = frontier.groupby(["B_cpu", "tau_valid"], as_index=False)["feasible"].mean()
    for tau in sorted(f["tau_valid"].unique()):
        sub = f[f["tau_valid"] == tau]
        ax1.plot(sub["B_cpu"], sub["feasible"], marker="s", label=f"tau={tau:.2f}")
    ax1.set_xlabel("CPU Budget per Episode (seconds)")
    ax1.set_ylabel("Feasible Policy Rate")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Feasibility Frontier")
    ax1.legend(fontsize=8)

    ax2 = axes[2]
    for baseline in ["Proposed_Router", "OR_Toolformer", "SymbolicAI_fixed_route"]:
        sub = regrets[regrets["baseline"] == baseline].groupby("drift", as_index=False)["dynamic_regret_proxy"].mean()
        ax2.plot(sub["drift"], sub["dynamic_regret_proxy"], marker="^", label=baseline)
    ax2.set_xlabel("Drift Magnitude")
    ax2.set_ylabel("Dynamic Regret Proxy")
    ax2.set_title("Regret vs Drift")
    ax2.legend(fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def save_bridge_figure(bridge_df: pd.DataFrame, disagreements: pd.DataFrame, path: Path) -> None:
    configure_theme()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    ax0 = axes[0]
    model_summary = bridge_df.groupby("model", as_index=False)["bridge_gain_Gamma"].mean()
    sns.barplot(data=model_summary, x="model", y="bridge_gain_Gamma", ax=ax0)
    ax0.set_xlabel("Model")
    ax0.set_ylabel("Bridge Gain Gamma")
    ax0.set_title("Bridge Gain by Model")
    ax0.tick_params(axis="x", rotation=45, labelsize=8)

    ax1 = axes[1]
    ece_summary = bridge_df.groupby("model", as_index=False)["expected_calibration_error"].mean()
    sns.barplot(data=ece_summary, x="model", y="expected_calibration_error", ax=ax1)
    ax1.set_xlabel("Model")
    ax1.set_ylabel("Expected Calibration Error")
    ax1.set_title("Calibration Reliability")
    ax1.tick_params(axis="x", rotation=45, labelsize=8)

    ax2 = axes[2]
    top_div = disagreements.sort_values("divergence_score", ascending=False).head(80)
    heat = top_div.pivot_table(index="benchmark", columns="error_tag", values="divergence_score", aggfunc="mean")
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax2)
    ax2.set_xlabel("Error Tag")
    ax2.set_ylabel("Benchmark")
    ax2.set_title("Disagreement Atlas")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def save_uncertainty_figure(drift_df: pd.DataFrame, path: Path) -> None:
    configure_theme()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    ax0 = axes[0]
    s = drift_df.groupby(["delta_api_tier", "baseline"], as_index=False)["drift_robust_success"].mean()
    for baseline in ["Symbolic_fallback", "No_fallback", "OR_Toolformer"]:
        sub = s[s["baseline"] == baseline]
        ax0.plot(sub["delta_api_tier"], sub["drift_robust_success"], marker="o", label=baseline)
    ax0.set_xlabel("API Drift Tier")
    ax0.set_ylabel("Drift-Robust Success")
    ax0.set_title("Robust Success under Drift")
    ax0.legend(fontsize=8)

    ax1 = axes[1]
    h = drift_df.groupby(["delta_api_tier", "delta_confidence"], as_index=False)["acceptance_rate_A_delta"].mean()
    pivot = h.pivot(index="delta_api_tier", columns="delta_confidence", values="acceptance_rate_A_delta")
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="mako", ax=ax1)
    ax1.set_xlabel("Confidence Delta")
    ax1.set_ylabel("API Drift Tier")
    ax1.set_title("Acceptance Heatmap")

    ax2 = axes[2]
    c = drift_df.groupby(["delta_api_tier", "baseline"], as_index=False)["critical_error_rate"].mean()
    for baseline in ["Symbolic_fallback", "No_fallback", "Toolformer_static"]:
        sub = c[c["baseline"] == baseline]
        ax2.plot(sub["delta_api_tier"], sub["critical_error_rate"], marker="d", label=baseline)
    ax2.set_xlabel("API Drift Tier")
    ax2.set_ylabel("Critical Error Rate")
    ax2.set_title("Critical Errors under Drift")
    ax2.legend(fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def save_theorem_figure(boundary_df: pd.DataFrame, path: Path) -> None:
    configure_theme()
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), constrained_layout=True)
    ax.plot(boundary_df["n"], boundary_df["radius"], marker="o", label="Hoeffding Radius")
    ax.set_xlabel("Sample Size n")
    ax.set_ylabel("Confidence Radius")
    ax.set_title("Bound Tightness vs Sample Size")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def verify_pdf_readability(pdf_paths: list[Path], output_dir: Path) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    for pdf in pdf_paths:
        doc = fitz.open(pdf.as_posix())
        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8), alpha=False)
        png_path = output_dir / f"{pdf.stem}_preview.png"
        pix.save(png_path.as_posix())
        checks.append(
            {
                "pdf": pdf.as_posix(),
                "preview_png": png_path.as_posix(),
                "width": pix.width,
                "height": pix.height,
                "status": "pass" if pix.width >= 900 and pix.height >= 600 else "warn",
            }
        )
        doc.close()
    return checks
