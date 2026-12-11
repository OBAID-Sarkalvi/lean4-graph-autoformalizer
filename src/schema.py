"""
Pydantic data schemas for the MathDB -> Lean 4 Autoformalizer Agent.

Why this module exists:
    In an agentic formalization pipeline, informal theorem metadata, compiler
    diagnostics, and per-iteration repair telemetry pass across multiple system
    boundaries (JSON knowledge base -> LLM prompt builder -> Lean 4 subprocess
    -> evaluation benchmark). Defining strict Pydantic models guarantees data
    integrity at every boundary and makes benchmark logs self-documenting.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


DomainType = Literal["calculus", "real_analysis", "linear_algebra"]
DifficultyType = Literal["introductory", "intermediate", "advanced_undergrad"]
DiagnosticSeverity = Literal["error", "warning", "info"]
DiagnosticCategory = Literal[
    "syntax_error",
    "type_mismatch",
    "unknown_identifier",
    "unsolved_goals",
    "sorry_detected",
    "other",
]
VerifierMode = Literal["lean4_compiler", "heuristic_fallback"]


class MathDBTheorem(BaseModel):
    """
    Represents a single theorem node exported from a MathDB-style knowledge graph.

    Why dependencies and mathlib_hints are included:
        Mathematical theorems rarely exist in isolation. In MathDB, theorems link
        to upstream definitions and lemmas. Passing those graph neighbors into the
        autoformalizer prompt prevents the LLM from re-inventing incompatible local
        definitions and guides it toward canonical Mathlib4 abstractions.
    """

    id: str = Field(..., description="Unique MathDB graph node identifier")
    title: str = Field(..., description="Human-readable name of the theorem")
    domain: DomainType = Field(..., description="Mathematical subfield")
    difficulty: DifficultyType = Field(..., description="Curriculum difficulty tier")
    latex_statement: str = Field(..., description="Rigorous informal statement in LaTeX")
    informal_proof_sketch: str = Field(
        default="",
        description="Short mathematical proof sketch guiding tactic selection",
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="Upstream MathDB node IDs (definitions, axioms, lemmas)",
    )
    mathlib_hints: list[str] = Field(
        default_factory=list,
        description="Suggested Lean 4 / Mathlib4 declarations relevant to the node",
    )


class CompilerDiagnostic(BaseModel):
    """
    A single structured diagnostic parsed from Lean 4 (or the syntax-check fallback).

    Why we categorize diagnostics:
        Raw compiler stderr can be noisy. Categorizing errors into buckets such as
        `unknown_identifier`, `type_mismatch`, or `unsolved_goals` lets the repair
        prompt give targeted tactical advice (e.g., fixing imports/names vs. fixing
        proof tactics) and enables fine-grained failure-mode analysis in benchmarks.
    """

    line: int | None = Field(default=None, description="1-indexed line number in the Lean file")
    column: int | None = Field(default=None, description="1-indexed column number in the Lean file")
    severity: DiagnosticSeverity = Field(default="error")
    category: DiagnosticCategory = Field(default="other")
    message: str = Field(..., description="Core diagnostic explanation")
    goal_state: str | None = Field(
        default=None,
        description="Extracted Lean 4 tactic goal state (`⊢ ...`), if available",
    )


class VerificationResult(BaseModel):
    """
    Outcome of checking a candidate Lean 4 formalization.

    Note on `has_sorry`:
        By default, the Lean 4 compiler exits with return code 0 when a proof contains
        `sorry`, emitting only a warning (`declaration uses 'sorry'`). For genuine
        automated theorem verification, any proof relying on `sorry`, `admit`, or
        user-injected `axiom` declarations must be treated as unverified (`passed=False`).
    """

    passed: bool = Field(..., description="True iff code compiles with zero errors and no sorry/axioms")
    mode: VerifierMode = Field(..., description="Whether checked by native `lean` or fallback analyzer")
    has_sorry: bool = Field(default=False, description="True if incomplete proof placeholders were found")
    diagnostics: list[CompilerDiagnostic] = Field(default_factory=list)
    raw_output: str = Field(default="", description="Unmodified stdout/stderr trace from verification")
    elapsed_ms: float = Field(..., description="Wall-clock verification latency in milliseconds")

    def format_feedback_for_llm(self) -> str:
        """
        Render diagnostics into a compact, high-signal feedback block for self-repair.

        Why we format instead of dumping raw stderr:
            Highlighting the exact line/column, error category, and remaining tactic
            goal state (`⊢ ...`) focuses the model's attention on the broken sub-term
            rather than causing it to rewrite already-valid parts of the file.
        """
        if self.passed:
            return "Verification succeeded with zero errors and no unsolved goals."

        lines: list[str] = [f"Verification FAILED (verifier_mode={self.mode}):"]
        for idx, diag in enumerate(self.diagnostics, start=1):
            loc = ""
            if diag.line is not None:
                loc = f" at line {diag.line}" + (f", col {diag.column}" if diag.column is not None else "")
            lines.append(f"  [{idx}] ({diag.category.upper()}){loc}: {diag.message}")
            if diag.goal_state:
                indented_goal = "\n      ".join(diag.goal_state.strip().splitlines())
                lines.append(f"      Remaining Tactic Goal:\n      {indented_goal}")

        if not self.diagnostics and self.raw_output.strip():
            lines.append(f"  Raw compiler output:\n{self.raw_output.strip()}")

        return "\n".join(lines)


class AttemptRecord(BaseModel):
    """Telemetry captured for one generation-and-verification iteration."""

    iteration: int = Field(..., ge=1, description="1-indexed attempt number")
    lean_code: str = Field(..., description="Extracted Lean 4 source code tested in this attempt")
    verification: VerificationResult
    llm_latency_ms: float = Field(..., description="Time spent waiting for Gemini generation")
    prompt_tokens: int | None = Field(default=None)
    completion_tokens: int | None = Field(default=None)


class FormalizationRunResult(BaseModel):
    """
    Complete trace of attempting to formalize one MathDB theorem under a given budget.

    Why we track `solved_at_iteration`:
        Recording the exact iteration `k` where verification first succeeds allows
        us to compute the cumulative Pass@k trajectory (k = 1..max_iters) from a
        single iterative run without redundant API calls.
    """

    theorem_id: str
    theorem_title: str
    domain: DomainType
    difficulty: DifficultyType
    strategy: Literal["single_shot", "iterative_repair"]
    max_iters: int
    succeeded: bool
    iterations_used: int
    solved_at_iteration: int | None = None
    final_lean_code: str = ""
    attempts: list[AttemptRecord] = Field(default_factory=list)
    total_elapsed_ms: float = 0.0


class BenchmarkSummaryRow(BaseModel):
    """Flat tabular record exported to `results/benchmark_summary.csv`."""

    theorem_id: str
    title: str
    domain: str
    difficulty: str
    verifier_mode: str
    single_shot_passed: bool
    iterative_passed: bool
    solved_at_iteration: int | None
    iterations_used: int
    initial_error_category: str
    final_error_category: str
    total_elapsed_ms: float
