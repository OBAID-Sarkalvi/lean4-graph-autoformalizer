"""
Iterative compiler-in-the-loop Lean 4 autoformalization agent powered by Gemini.

Why this module exists:
    Single-shot LLM translation from informal LaTeX to formal Lean 4 breaks down
    frequently on exact Mathlib4 identifier names, implicit typeclass binders, and
    multi-step tactic obligations. Rather than treating the LLM as a one-pass
    translator, `LeanAutoformalizerAgent` closes a feedback loop with `LeanVerifier`:

        Informal MathDB Entry -> Candidate Lean 4 -> Lean 4 Compiler Check
                    ^                                        |
                    +--- Targeted Tactic/Type Repair <-------+ (if diagnostics exist)

    Each repair prompt injects the exact compiler error coordinates, categorized
    diagnostic hints, and remaining tactic goal states (`⊢ ...`) for up to
    `max_iters` iterations (default 5).
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Ensure sibling modules resolve cleanly without requiring an empty `__init__.py`
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lean_verifier import LeanVerifier
from schema import (
    AttemptRecord,
    DiagnosticCategory,
    FormalizationRunResult,
    MathDBTheorem,
    VerificationResult,
)


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"

# Extracts fenced ```lean ... ``` or ```lean4 ... ``` blocks from LLM responses
CODE_FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Targeted repair guidance indexed by diagnostic category so the model fixes the
# root cause instead of rewriting unrelated lines.
REPAIR_GUIDANCE_BY_CATEGORY: dict[DiagnosticCategory, str] = {
    "unknown_identifier": (
        "- Fix `unknown_identifier`: Verify `import Mathlib` is present at line 1 (if using Mathlib types) "
        "and replace any Lean 3 snake_case lemma names with Lean 4 / Mathlib4 names or explicit tactic proofs."
    ),
    "type_mismatch": (
        "- Fix `type_mismatch`: Check implicit `{...}` vs explicit `(...)` binder kinds, type coercions "
        "(e.g., `ℕ` to `ℝ`), and the exact hypothesis argument order expected by applied lemmas."
    ),
    "unsolved_goals": (
        "- Fix `unsolved_goals`: Inspect the remaining `⊢` goal state carefully and discharge all open "
        "branches using complete Lean 4 tactics (`intro`, `have`, `calc`, `linarith`, `ring`, `simp`, `exact`)."
    ),
    "syntax_error": (
        "- Fix `syntax_error`: Remove any raw LaTeX macros or legacy Lean 3 `begin ... end` blocks. "
        "Use Lean 4 `:= by` tactic blocks and ensure all `()`, `{}`, `[]`, and `⟨⟩` delimiters balance."
    ),
    "sorry_detected": (
        "- Fix `sorry_detected`: `sorry`, `admit`, and custom `axiom` declarations are strictly rejected. "
        "Provide a complete, kernel-verifiable proof."
    ),
    "other": (
        "- Simplify overly brittle one-liner proof terms into clear, step-by-step `have` intermediate claims."
    ),
}

SYSTEM_INSTRUCTION = """You are an expert Lean 4 and Mathlib4 formalization mathematician working on the MathDB knowledge graph.
Your task is to translate informal LaTeX theorems into self-contained, syntactically valid, kernel-verifiable Lean 4 code.

Strict Formalization Rules:
1. Output ONLY Lean 4 source code enclosed in a single ```lean ... ``` block.
2. NEVER use `sorry`, `admit`, or custom `axiom` declarations. Every proof must be complete.
3. NEVER use deprecated Lean 3 syntax (`begin ... end`, `by_cases h : P` with Lean 3 commas, lowercase `nat`/`real`). Use idiomatic Lean 4 (`:= by`, structured indentation, `ℕ`, `ℝ`).
4. Preserve full mathematical fidelity to the informal LaTeX hypotheses and conclusion—do not weaken or trivialize the theorem statement to make the proof easier.
"""


class CodeGenerator(Protocol):
    """Protocol decoupling LLM generation so offline tests can swap in deterministic stubs."""

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
        ...


class GeminiCodeGenerator:
    """
    Thin wrapper around the official `google-genai` SDK (`from google import genai`).

    Why we use `genai.Client(api_key=...)` directly:
        The official `google-genai` client natively supports Google AI Studio keys
        (including `AQ.` and `AIza` key formats) without third-party OpenAI-compat
        proxy endpoints, preserving native token usage metadata and system instructions.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        # Load `.env` from repository root first, falling back to current working directory
        repo_env = Path(__file__).resolve().parent.parent / ".env"
        if repo_env.is_file():
            load_dotenv(repo_env)
        else:
            load_dotenv()
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not resolved_key or resolved_key == "your_google_ai_studio_api_key_here":
            raise ValueError(
                "Missing valid GEMINI_API_KEY. Copy `.env.example` to `.env` and set your "
                "Google AI Studio key (supports native `AQ.` and `AIza` keys)."
            )

        self.model_name = (model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        self.temperature = temperature
        self.client = genai.Client(api_key=resolved_key)

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
        """
        Call Gemini with exponential backoff on transient rate/network errors.
        Returns `(response_text, prompt_tokens, completion_tokens)`.
        """
        max_retries = 3
        last_err: Exception | None = None

        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=self.temperature,
                    ),
                )
                text = response.text or ""
                usage = getattr(response, "usage_metadata", None)
                prompt_toks = getattr(usage, "prompt_token_count", None) if usage else None
                comp_toks = getattr(usage, "candidates_token_count", None) if usage else None
                return text, prompt_toks, comp_toks
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2**attempt))

        raise RuntimeError(f"Gemini API request failed after {max_retries} attempts: {last_err}") from last_err


def extract_lean_code(raw_response: str) -> str:
    """
    Extract clean Lean 4 code from an LLM response.
    Prefers the last ` ```lean ... ``` ` block if the model reasoned before outputting code.
    """
    matches = CODE_FENCE_RE.findall(raw_response)
    if matches:
        return matches[-1].strip()
    return raw_response.strip()


class LeanAutoformalizerAgent:
    """
    Compiler-in-the-loop agent translating MathDB theorem nodes into verified Lean 4.
    """

    def __init__(
        self,
        verifier: LeanVerifier | None = None,
        generator: CodeGenerator | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.verifier = verifier or LeanVerifier()
        self.generator: CodeGenerator = generator or GeminiCodeGenerator(
            api_key=api_key,
            model_name=model_name,
        )

    def _environment_import_guidance(self) -> str:
        """
        Adapt import instructions to match the active Lean 4 verification environment.

        Why this matters in practice:
            If `lean` is installed standalone without a Lake `Mathlib` workspace, writing
            `import Mathlib` causes `unknown package 'Mathlib'`. Conversely, when Mathlib
            is available (or in Mathlib-aware static verification mode), `import Mathlib`
            unlocks canonical undergraduate analysis and linear algebra structures.
        """
        if self.verifier.mode == "lean4_compiler" and not self.verifier.has_mathlib_workspace:
            return (
                "Environment Note: Running against standalone Lean 4 core (`lean` without a Lake Mathlib project). "
                "Do NOT write `import Mathlib`; formulate the statement and proof using only built-in Lean 4 core types/defs."
            )
        return (
            "Environment Note: Mathlib4 conventions are active. Begin the file with `import Mathlib` "
            "and open any helpful namespaces (e.g., `open Filter Topology Matrix`)."
        )

    def build_initial_prompt(self, theorem: MathDBTheorem) -> str:
        """Construct the Iteration-1 translation prompt enriched with MathDB graph metadata."""
        deps_str = ", ".join(theorem.dependencies) if theorem.dependencies else "None"
        hints_str = ", ".join(theorem.mathlib_hints) if theorem.mathlib_hints else "None"

        return (
            f"Formalize and prove the following MathDB theorem entry in Lean 4.\n\n"
            f"MathDB Node ID: {theorem.id}\n"
            f"Title: {theorem.title}\n"
            f"Domain: {theorem.domain} (Difficulty: {theorem.difficulty})\n"
            f"Upstream MathDB Dependencies: {deps_str}\n"
            f"Relevant Mathlib4 Hints: {hints_str}\n\n"
            f"Informal LaTeX Statement:\n"
            f"  {theorem.latex_statement}\n\n"
            f"Informal Proof Sketch:\n"
            f"  {theorem.informal_proof_sketch}\n\n"
            f"{self._environment_import_guidance()}\n\n"
            f"Return a single complete ```lean ... ``` code block containing necessary imports, "
            f"a clearly named `theorem`, and a complete Lean 4 proof without `sorry`."
        )

    def build_repair_prompt(
        self,
        theorem: MathDBTheorem,
        previous_code: str,
        verification: VerificationResult,
        iteration: int,
        max_iters: int,
    ) -> str:
        """
        Construct a targeted self-repair prompt from the failed candidate and its
        parsed Lean 4 compiler diagnostics.
        """
        observed_categories = {diag.category for diag in verification.diagnostics}
        category_tips = "\n".join(
            REPAIR_GUIDANCE_BY_CATEGORY[cat]
            for cat in sorted(observed_categories)
            if cat in REPAIR_GUIDANCE_BY_CATEGORY
        )
        if not category_tips:
            category_tips = REPAIR_GUIDANCE_BY_CATEGORY["other"]

        return (
            f"Your previous Lean 4 formalization for `{theorem.id}` ({theorem.title}) "
            f"failed verification on attempt {iteration - 1} of {max_iters}.\n\n"
            f"Original LaTeX Theorem (do NOT weaken this statement):\n"
            f"  {theorem.latex_statement}\n\n"
            f"Previous Candidate Lean 4 Code:\n"
            f"```lean\n{previous_code}\n```\n\n"
            f"Compiler Diagnostics & Unsolved Goals:\n"
            f"{verification.format_feedback_for_llm()}\n\n"
            f"Targeted Repair Checklist:\n"
            f"{category_tips}\n"
            f"{self._environment_import_guidance()}\n\n"
            f"Output the corrected, complete Lean 4 file inside a single ```lean ... ``` block."
        )

    def formalize(
        self,
        theorem: MathDBTheorem,
        max_iters: int = 5,
    ) -> FormalizationRunResult:
        """
        Run either single-shot translation (`max_iters=1`) or iterative compiler-guided
        self-repair (`max_iters > 1`) on a single MathDB theorem node.
        """
        if max_iters < 1:
            raise ValueError("max_iters must be >= 1")

        strategy = "single_shot" if max_iters == 1 else "iterative_repair"
        run_start_ns = time.perf_counter_ns()
        attempts: list[AttemptRecord] = []
        solved_at: int | None = None
        latest_code = ""

        for iteration in range(1, max_iters + 1):
            if iteration == 1:
                prompt = self.build_initial_prompt(theorem)
            else:
                prev_attempt = attempts[-1]
                prompt = self.build_repair_prompt(
                    theorem=theorem,
                    previous_code=prev_attempt.lean_code,
                    verification=prev_attempt.verification,
                    iteration=iteration,
                    max_iters=max_iters,
                )

            llm_start_ns = time.perf_counter_ns()
            raw_reply, prompt_toks, comp_toks = self.generator.generate(prompt)
            llm_latency_ms = round((time.perf_counter_ns() - llm_start_ns) / 1_000_000.0, 2)

            latest_code = extract_lean_code(raw_reply)
            verification = self.verifier.verify(latest_code)

            attempts.append(
                AttemptRecord(
                    iteration=iteration,
                    lean_code=latest_code,
                    verification=verification,
                    llm_latency_ms=llm_latency_ms,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                )
            )

            if verification.passed:
                solved_at = iteration
                break

        total_elapsed_ms = round((time.perf_counter_ns() - run_start_ns) / 1_000_000.0, 2)
        return FormalizationRunResult(
            theorem_id=theorem.id,
            theorem_title=theorem.title,
            domain=theorem.domain,
            difficulty=theorem.difficulty,
            strategy=strategy,
            max_iters=max_iters,
            succeeded=(solved_at is not None),
            iterations_used=len(attempts),
            solved_at_iteration=solved_at,
            final_lean_code=latest_code,
            attempts=attempts,
            total_elapsed_ms=total_elapsed_ms,
        )
