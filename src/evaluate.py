"""
Benchmark runner comparing Single-Shot vs. Iterative Compiler-Feedback formalization.

Why this module exists:
    To evaluate whether compiler-in-the-loop agentic repair meaningfully improves
    autoformalization throughput over structured mathematical knowledge database
    (MathDB) entries, we need quantitative telemetry rather than isolated anecdotes.

    This script runs two strategies across `data/sample_theorems.json`:
      1. Single-Shot Baseline (`max_iters=1`, zero compiler feedback).
      2. Iterative Self-Repair (`max_iters=5`, feeding Lean 4 compiler errors and
         remaining tactic goals back to Gemini after each failed check).

    Outputs produced:
      - `results/benchmark_summary.csv`: Per-theorem verification outcomes, iteration
        counts, error categories, and wall-clock latency.
      - `results/pass_at_k_comparison.png`: Two-panel figure showing cumulative
        verification rate across repair iterations (k = 1..K) and domain breakdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless rendering so plots save cleanly on servers and CI
import matplotlib.pyplot as plt
import pandas as pd

# Allow running via `python src/evaluate.py` without an empty `__init__.py`
_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agent import LeanAutoformalizerAgent
from lean_verifier import LeanVerifier
from schema import BenchmarkSummaryRow, FormalizationRunResult, MathDBTheorem


def load_theorems(dataset_path: Path, limit: int | None = None) -> list[MathDBTheorem]:
    """Load and validate MathDB theorem entries from JSON."""
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    theorems = [MathDBTheorem.model_validate(item) for item in raw_items]
    return theorems[:limit] if limit is not None else theorems


class OfflineMockGenerator:
    """
    Deterministic multi-turn mock generator for `--offline-mock` smoke testing.

    Why this exists:
        Allows developers without an active `GEMINI_API_KEY` (e.g., in offline CI) to test
        the entire compiler-feedback pipeline, diagnostic parser, CSV telemetry, and
        Matplotlib visualization end-to-end. Simulates realistic LLM failure modes on
        early attempts (missing `import Mathlib`, Lean 3 `begin..end` blocks, leaked
        LaTeX macros, and `sorry` placeholders) that get repaired once the prompt
        includes `LeanVerifier` diagnostics.
    """

    def __init__(self) -> None:
        self._call_counts: dict[str, int] = {}

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
        # Identify theorem ID from prompt header
        thm_id = "UNKNOWN"
        for token in prompt.split():
            cleaned = token.strip("`(),.:")
            if cleaned.startswith("MATHDB-"):
                thm_id = cleaned
                break

        is_repair = "failed verification on attempt" in prompt
        key = f"{thm_id}_{'iter' if is_repair else 'init'}"
        self._call_counts[thm_id] = self._call_counts.get(thm_id, 0) + 1
        idx = int(thm_id.split("-")[-1]) if thm_id.split("-")[-1].isdigit() else 1
        safe_name = thm_id.lower().replace("-", "_")

        # Valid target formalization template
        valid_lean = (
            "```lean\n"
            "import Mathlib\n\n"
            f"theorem {safe_name} (x y : ℝ) (h : x = y) : x + 0 = y := by\n"
            "  simp [h]\n"
            "```"
        )

        if not is_repair:
            # Roughly 40% pass single-shot; remaining 60% exhibit realistic initial bugs
            if idx % 5 in (1, 2):
                return valid_lean, 310, 95
            if idx % 5 == 3:
                # Missing `import Mathlib` when referencing `ℝ`
                return (
                    "```lean\n"
                    f"theorem {safe_name} (x : ℝ) : x = x := by\n"
                    "  rfl\n"
                    "```",
                    305,
                    70,
                )
            if idx % 5 == 4:
                # Legacy Lean 3 `begin ... end` syntax
                return (
                    "```lean\n"
                    "import Mathlib\n\n"
                    f"theorem {safe_name} (x : ℝ) : x = x :=\n"
                    "begin\n"
                    "  rfl\n"
                    "end\n"
                    "```",
                    315,
                    82,
                )
            # Incomplete `sorry` placeholder
            return (
                "```lean\n"
                "import Mathlib\n\n"
                f"theorem {safe_name} (x : ℝ) : x = x := by\n"
                "  sorry\n"
                "```",
                320,
                65,
            )

        # During iterative repair, simulate progressive convergence across attempts 2..4
        if "attempt 1 of" in prompt and idx == 4 and "LINALG" in thm_id:
            # Hard advanced_undergrad theorem remains unsolved on attempt 2, fixed or fails later
            return (
                "```lean\n"
                "import Mathlib\n\n"
                f"theorem {safe_name} (x : ℝ) : x = x := by\n"
                "  exact _\n"
                "```",
                520,
                88,
            )
        if idx == 4 and "LINALG" in thm_id and "attempt 4 of" not in prompt:
            return (
                "```lean\n"
                "import Mathlib\n\n"
                f"theorem {safe_name} (x : ℝ) : x \\le x := by\n"
                "  rfl\n"
                "```",
                540,
                90,
            )

        _ = key
        return valid_lean, 490, 105


def first_error_category(run: FormalizationRunResult, attempt_index: int) -> str:
    """Return the primary diagnostic category for a specific attempt, or 'none' if passed."""
    if not run.attempts:
        return "none"
    attempt = run.attempts[attempt_index]
    if attempt.verification.passed:
        return "none"
    if attempt.verification.diagnostics:
        return attempt.verification.diagnostics[0].category
    return "other"


def compute_cumulative_pass_rates(
    iterative_runs: list[FormalizationRunResult], max_iters: int
) -> list[float]:
    """
    Compute cumulative verification percentage at each iteration budget k in 1..max_iters.
    A theorem counts as solved by step k iff `solved_at_iteration <= k`.
    """
    total = len(iterative_runs)
    if total == 0:
        return [0.0] * max_iters

    rates: list[float] = []
    for k in range(1, max_iters + 1):
        solved_by_k = sum(
            1
            for r in iterative_runs
            if r.succeeded and r.solved_at_iteration is not None and r.solved_at_iteration <= k
        )
        rates.append(round(100.0 * solved_by_k / total, 2))
    return rates


def plot_benchmark_comparison(
    summary_df: pd.DataFrame,
    iterative_runs: list[FormalizationRunResult],
    max_iters: int,
    output_png: Path,
) -> None:
    """
    Generate a clean two-panel diagnostic plot comparing Single-Shot vs. Iterative Repair:
      - Panel A: Cumulative Verification Rate across repair iterations (k = 1..max_iters)
      - Panel B: Verification Rate by MathDB Domain (Calculus, Real Analysis, Linear Algebra)
    """
    single_shot_rate = 100.0 * float(summary_df["single_shot_passed"].mean())
    cumulative_rates = compute_cumulative_pass_rates(iterative_runs, max_iters)
    ks = list(range(1, max_iters + 1))

    fig, (ax_curve, ax_domain) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Pass@k trajectory across compiler feedback iterations
    ax_curve.plot(
        ks,
        cumulative_rates,
        marker="o",
        linewidth=2.5,
        markersize=7.5,
        color="#1b5e20",
        label="Iterative Compiler-Feedback Agent",
    )
    ax_curve.axhline(
        single_shot_rate,
        linestyle="--",
        linewidth=2.0,
        color="#b71c1c",
        label=f"Single-Shot Baseline ({single_shot_rate:.1f}%)",
    )
    for k_val, rate_val in zip(ks, cumulative_rates):
        ax_curve.annotate(
            f"{rate_val:.1f}%",
            (k_val, rate_val),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#1b5e20",
        )

    ax_curve.set_title("Cumulative Verification Rate vs. Repair Budget (k)", fontsize=11.5, fontweight="bold")
    ax_curve.set_xlabel("Maximum Compiler-Feedback Iterations (k)", fontsize=10.5)
    ax_curve.set_ylabel("Verified Theorems (%)", fontsize=10.5)
    ax_curve.set_xticks(ks)
    ax_curve.set_ylim(0, 112)
    ax_curve.grid(True, linestyle=":", alpha=0.6)
    ax_curve.legend(loc="lower right", frameon=True, fontsize=9.5)

    # Panel B: Domain-level pass rate comparison
    domain_order = ["calculus", "real_analysis", "linear_algebra"]
    domain_labels = ["Calculus", "Real Analysis", "Linear Algebra"]
    present_domains = [d for d in domain_order if d in set(summary_df["domain"])]
    present_labels = [domain_labels[domain_order.index(d)] for d in present_domains]

    ss_by_dom = [
        100.0 * float(summary_df.loc[summary_df["domain"] == d, "single_shot_passed"].mean())
        for d in present_domains
    ]
    it_by_dom = [
        100.0 * float(summary_df.loc[summary_df["domain"] == d, "iterative_passed"].mean())
        for d in present_domains
    ]

    x_positions = list(range(len(present_domains)))
    bar_width = 0.35

    bars_ss = ax_domain.bar(
        [x - bar_width / 2 for x in x_positions],
        ss_by_dom,
        width=bar_width,
        color="#ef9a9a",
        edgecolor="#b71c1c",
        linewidth=1.1,
        label="Single-Shot (k=1)",
    )
    bars_it = ax_domain.bar(
        [x + bar_width / 2 for x in x_positions],
        it_by_dom,
        width=bar_width,
        color="#a5d6a7",
        edgecolor="#1b5e20",
        linewidth=1.1,
        label=f"Iterative Repair (k≤{max_iters})",
    )

    for bar_group in (bars_ss, bars_it):
        for bar in bar_group:
            height = bar.get_height()
            ax_domain.annotate(
                f"{height:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax_domain.set_title("Verification Rate by MathDB Domain", fontsize=11.5, fontweight="bold")
    ax_domain.set_xticks(x_positions)
    ax_domain.set_xticklabels(present_labels, fontsize=10)
    ax_domain.set_ylabel("Verified Theorems (%)", fontsize=10.5)
    ax_domain.set_ylim(0, 112)
    ax_domain.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_domain.legend(loc="lower right", frameon=True, fontsize=9.5)

    verifier_mode = str(summary_df["verifier_mode"].iloc[0]) if not summary_df.empty else "unknown"
    fig.suptitle(
        f"MathDB -> Lean 4 Autoformalization Benchmark (n={len(summary_df)}, verifier={verifier_mode})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)


def _print_attempt_trace(label: str, run: FormalizationRunResult) -> None:
    """Print detailed per-iteration Lean 4 code and verifier feedback when --verbose is active."""
    for att in run.attempts:
        print(
            f"\n    --- [{label} | Iteration {att.iteration}/{run.max_iters} "
            f"| LLM {att.llm_latency_ms:.0f} ms] ---",
            flush=True,
        )
        for code_line in att.lean_code.splitlines():
            print(f"    | {code_line}", flush=True)
        print(f"    Verifier -> {att.verification.format_feedback_for_llm()}", flush=True)


def run_benchmark(
    dataset_path: Path,
    output_dir: Path,
    max_iters: int = 5,
    limit: int | None = None,
    model_name: str | None = None,
    offline_mock: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    """Execute Single-Shot vs. Iterative Repair evaluation and save CSV + PNG artifacts."""
    theorems = load_theorems(dataset_path, limit=limit)
    verifier = LeanVerifier()

    print("=" * 74, flush=True)
    print("Lean 4 Graph Autoformalizer Benchmark", flush=True)
    print(f"Dataset        : {dataset_path} ({len(theorems)} theorems)", flush=True)
    print(f"Verifier Mode  : {verifier.mode}" + (f" ({verifier.lean_path})" if verifier.lean_path else ""), flush=True)
    print(f"Repair Budget  : max_iters={max_iters}", flush=True)
    print(f"LLM Backend    : {'OfflineMockGenerator (--offline-mock)' if offline_mock else (model_name or 'GEMINI_MODEL / gemini-3.8-flash')}", flush=True)
    print("=" * 74, flush=True)

    if offline_mock:
        ss_agent = LeanAutoformalizerAgent(verifier=verifier, generator=OfflineMockGenerator())
        it_agent = LeanAutoformalizerAgent(verifier=verifier, generator=OfflineMockGenerator())
    else:
        shared_agent = LeanAutoformalizerAgent(verifier=verifier, model_name=model_name)
        ss_agent = shared_agent
        it_agent = shared_agent

    rows: list[BenchmarkSummaryRow] = []
    iterative_runs: list[FormalizationRunResult] = []

    for idx, thm in enumerate(theorems, start=1):
        print(f"\n[{idx:02d}/{len(theorems):02d}] {thm.id} — {thm.title} ({thm.domain})", flush=True)
        if verbose:
            print(f"  LaTeX: {thm.latex_statement}", flush=True)

        # 1. Single-Shot baseline (1 attempt, zero compiler feedback)
        ss_run = ss_agent.formalize(thm, max_iters=1)
        ss_status = "PASS" if ss_run.succeeded else f"FAIL ({first_error_category(ss_run, 0)})"
        print(f"  Single-Shot (k=1)      : {ss_status}", flush=True)
        if verbose:
            _print_attempt_trace("Single-Shot", ss_run)

        # 2. Iterative Compiler-Feedback agent (up to max_iters attempts)
        it_run = it_agent.formalize(thm, max_iters=max_iters)
        iterative_runs.append(it_run)
        if it_run.succeeded:
            it_status = f"PASS at iter {it_run.solved_at_iteration}/{max_iters}"
        else:
            it_status = f"FAIL after {it_run.iterations_used} iters ({first_error_category(it_run, -1)})"
        print(f"  Iterative   (k<={max_iters})     : {it_status}", flush=True)
        if verbose:
            _print_attempt_trace("Iterative", it_run)

        rows.append(
            BenchmarkSummaryRow(
                theorem_id=thm.id,
                title=thm.title,
                domain=thm.domain,
                difficulty=thm.difficulty,
                verifier_mode=verifier.mode,
                single_shot_passed=ss_run.succeeded,
                iterative_passed=it_run.succeeded,
                solved_at_iteration=it_run.solved_at_iteration,
                iterations_used=it_run.iterations_used,
                initial_error_category=first_error_category(it_run, 0),
                final_error_category=first_error_category(it_run, -1),
                total_elapsed_ms=round(ss_run.total_elapsed_ms + it_run.total_elapsed_ms, 2),
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_summary.csv"
    png_path = output_dir / "pass_at_k_comparison.png"

    summary_df = pd.DataFrame([row.model_dump() for row in rows])
    summary_df.to_csv(csv_path, index=False)
    plot_benchmark_comparison(summary_df, iterative_runs, max_iters=max_iters, output_png=png_path)

    ss_pct = 100.0 * float(summary_df["single_shot_passed"].mean())
    it_pct = 100.0 * float(summary_df["iterative_passed"].mean())
    gain_pct = it_pct - ss_pct

    print("\n" + "=" * 74)
    print("Benchmark Complete")
    print(f"  Single-Shot Pass Rate          : {ss_pct:5.1f}% ({int(summary_df['single_shot_passed'].sum())}/{len(summary_df)})")
    print(f"  Iterative Feedback Pass Rate   : {it_pct:5.1f}% ({int(summary_df['iterative_passed'].sum())}/{len(summary_df)})")
    print(f"  Compiler-Feedback Absolute Gain: {gain_pct:+5.1f} percentage points")
    print(f"  Saved CSV Telemetry            : {csv_path}")
    print(f"  Saved Pass@k Plot              : {png_path}")
    print("=" * 74)

    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Single-Shot vs. Iterative Lean 4 Autoformalization on MathDB samples."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_REPO_ROOT / "data" / "sample_theorems.json",
        help="Path to MathDB sample theorems JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "results",
        help="Directory where benchmark_summary.csv and pass_at_k_comparison.png are saved.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=5,
        help="Maximum compiler-in-the-loop self-repair iterations (default: 5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional subset size for quick testing (e.g., --limit 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override GEMINI_MODEL from .env (default: gemini-3.8-flash).",
    )
    parser.add_argument(
        "--offline-mock",
        action="store_true",
        help="Run end-to-end pipeline verification using deterministic mock LLM responses (no API key needed).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print the LaTeX input, generated Lean 4 code, and verifier diagnostics for every attempt.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_benchmark(
        dataset_path=cli_args.dataset,
        output_dir=cli_args.output_dir,
        max_iters=cli_args.max_iters,
        limit=cli_args.limit,
        model_name=cli_args.model,
        offline_mock=cli_args.offline_mock,
        verbose=cli_args.verbose,
    )
