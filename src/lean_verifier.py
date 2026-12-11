"""
Lean 4 verification engine with native compiler execution and static fallback.

Why this module exists:
    LLMs frequently hallucinate plausible-looking Lean 4 proofs that fail due to
    subtle universe mismatches, deprecated Lean 3 syntax (`begin ... end`), wrong
    lemma argument order, or incomplete `sorry` placeholders. By wrapping the Lean 4
    kernel (`lean` / `lake env lean`) as an automated oracle and parsing its compiler
    output into structured `CompilerDiagnostic` records, the agent gets an exact,
    sound ground-truth reward and error signal for self-repair.

    To ensure this repository remains runnable out-of-the-box on
    machines where the Lean 4 / Mathlib4 toolchain (~6 GB) has not yet been installed,
    `LeanVerifier` also implements a transparent `heuristic_fallback` mode that runs
    multi-pass Lean 4 lexical, structural, and Mathlib-import checks.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Allow running scripts directly (`python src/evaluate.py`) or as modules (`python -m src.evaluate`)
# without requiring an empty boilerplate `__init__.py` file.
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from schema import CompilerDiagnostic, DiagnosticCategory, VerificationResult, VerifierMode


# Matches standard Lean 4 CLI diagnostic headers:
#   /path/to/file.lean:12:4: error: unknown identifier 'foo'
LEAN_DIAG_HEADER_RE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s*(?P<severity>error|warning|info):\s*(?P<msg>.*)$"
)

# Tokens prohibited in verified proofs because they bypass kernel proof checking
FORBIDDEN_PROOF_TOKENS_RE = re.compile(r"\b(sorry|admit)\b")
USER_AXIOM_DECL_RE = re.compile(r"^\s*axiom\s+[A-Za-z_]", re.MULTILINE)

# Common LaTeX commands accidentally left inside generated Lean 4 code
RAW_LATEX_LEAK_RE = re.compile(
    r"(\\(?:mathbb|frac|forall|exists|implies|iff|le|ge|ne|in|to|lim|operatorname|cdot|alpha|beta|lambda)\b)"
)

# Lean 3 legacy constructs that fail immediately in Lean 4
LEAN3_BEGIN_END_RE = re.compile(r"(?::=\s*begin\b|\bbegin\s*\n|\bend\s*$)", re.MULTILINE)

# Symbols that require `import Mathlib` (not available in bare Lean 4 `Std`/`Init`)
MATHLIB_ONLY_SYMBOLS: tuple[str, ...] = (
    "ℝ",
    "Real",
    "Filter.Tendsto",
    "ContinuousOn",
    "ContinuousAt",
    "UniformContinuous",
    "DifferentiableAt",
    "DifferentiableOn",
    "HasDerivAt",
    "CauchySeq",
    "LinearMap",
    "Module.finrank",
    "Matrix.trace",
    "Finset.sum",
    "Set.Icc",
    "Set.Ioo",
    "nhds",
)


def strip_lean_comments_and_strings(code: str) -> str:
    """
    Replace comments (`-- ...` and nested `/- ... -/`) and string literals with spaces
    while preserving exact newline layout so line numbers remain accurate.

    Why we strip comments before static token checks:
        An LLM often writes helpful comments like `-- Note: no sorry is used here` or
        `-- Translates \\lim_{n \\to \\infty}`. Naive regex scanning on raw source would
        trigger false-positive rejections on comments.
    """
    chars = list(code)
    n = len(chars)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            else:
                chars[i] = " "
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                chars[i] = " "
                chars[i + 1] = " "
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                chars[i] = " "
                chars[i + 1] = " "
                block_depth -= 1
                i += 2
                continue
            if ch != "\n":
                chars[i] = " "
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                chars[i] = " "
                if chars[i + 1] != "\n":
                    chars[i + 1] = " "
                i += 2
                continue
            if ch == '"':
                in_string = False
            if ch != "\n":
                chars[i] = " "
            i += 1
            continue

        # Normal code state
        if ch == "-" and nxt == "-":
            chars[i] = " "
            chars[i + 1] = " "
            in_line_comment = True
            i += 2
        elif ch == "/" and nxt == "-":
            chars[i] = " "
            chars[i + 1] = " "
            block_depth = 1
            i += 2
        elif ch == '"':
            chars[i] = " "
            in_string = True
            i += 1
        else:
            i += 1

    return "".join(chars)


def classify_diagnostic_message(message: str) -> DiagnosticCategory:
    """Map a Lean 4 compiler message string to a high-level repair category."""
    lowered = message.lower()
    if "sorry" in lowered or "admit" in lowered or "custom axiom" in lowered:
        return "sorry_detected"
    if "unsolved goals" in lowered or "don't know how to synthesize placeholder" in lowered:
        return "unsolved_goals"
    if (
        "type mismatch" in lowered
        or "application type mismatch" in lowered
        or "failed to synthesize" in lowered
        or "has type" in lowered
    ):
        return "type_mismatch"
    if (
        "unknown identifier" in lowered
        or "unknown constant" in lowered
        or "unknown namespace" in lowered
        or "unknown package" in lowered
        or "unknown module" in lowered
        or "unknown tactic" in lowered
    ):
        return "unknown_identifier"
    if (
        "expected" in lowered
        or "unexpected token" in lowered
        or "unmatched" in lowered
        or "parse" in lowered
        or "lean 3" in lowered
        or "raw latex" in lowered
    ):
        return "syntax_error"
    return "other"


class LeanVerifier:
    """
    Verifies generated Lean 4 files either via the real `lean` binary or a realistic
    structural/syntax fallback analyzer when Lean 4 is absent.
    """

    def __init__(
        self,
        lean_executable: str | None = None,
        lake_project_dir: Path | None = None,
        timeout_seconds: int = 30,
        force_fallback: bool = False,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.lake_project_dir = lake_project_dir
        self.lean_path: str | None = None if force_fallback else self._discover_lean_binary(lean_executable)
        self.lake_path: str | None = None if force_fallback else self._discover_lake_binary()
        self.mode: VerifierMode = "lean4_compiler" if self.lean_path else "heuristic_fallback"

    @staticmethod
    def _discover_lean_binary(explicit_path: str | None = None) -> str | None:
        """
        Locate the Lean 4 compiler binary across explicit config, system PATH,
        or standard `elan` toolchain locations (`~/.elan/bin/lean`).
        """
        candidates: list[str] = []
        if explicit_path:
            candidates.append(explicit_path)
        env_lean = os.getenv("LEAN_EXECUTABLE")
        if env_lean:
            candidates.append(env_lean)

        which_lean = shutil.which("lean")
        if which_lean:
            candidates.append(which_lean)

        elan_bin = Path.home() / ".elan" / "bin"
        for binary_name in ("lean.exe", "lean"):
            candidate = elan_bin / binary_name
            if candidate.is_file():
                candidates.append(str(candidate))

        for candidate in candidates:
            resolved = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
            if resolved:
                return resolved
        return None

    @staticmethod
    def _discover_lake_binary() -> str | None:
        """Locate `lake` so Mathlib environments can be invoked via `lake env lean`."""
        which_lake = shutil.which("lake")
        if which_lake:
            return which_lake
        elan_bin = Path.home() / ".elan" / "bin"
        for binary_name in ("lake.exe", "lake"):
            candidate = elan_bin / binary_name
            if candidate.is_file():
                return str(candidate)
        return None

    @property
    def has_mathlib_workspace(self) -> bool:
        """True if a Lake workspace directory with `lakefile.lean` or `lakefile.toml` is configured."""
        if not self.lake_project_dir or not self.lake_path:
            return False
        return (
            (self.lake_project_dir / "lakefile.lean").is_file()
            or (self.lake_project_dir / "lakefile.toml").is_file()
        )

    def verify(self, lean_code: str) -> VerificationResult:
        """
        Check a candidate Lean 4 source string and return structured diagnostics.
        """
        start_ns = time.perf_counter_ns()

        # Always run fast cheat-detection (`sorry`, `admit`, user `axiom`) even before
        # invoking `lean`, because `lean` treats `sorry` as a warning with exit code 0.
        sanitized = strip_lean_comments_and_strings(lean_code)
        forbidden_diags, has_sorry = self._check_forbidden_constructs(sanitized)

        if self.mode == "lean4_compiler" and self.lean_path is not None:
            result = self._verify_with_lean_subprocess(lean_code, forbidden_diags, has_sorry)
        else:
            result = self._verify_with_fallback_analyzer(lean_code, sanitized, forbidden_diags, has_sorry)

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return result.model_copy(update={"elapsed_ms": round(elapsed_ms, 2)})

    def _check_forbidden_constructs(
        self, sanitized_code: str
    ) -> tuple[list[CompilerDiagnostic], bool]:
        """Detect `sorry`, `admit`, or spoofed `axiom` declarations outside comments."""
        diagnostics: list[CompilerDiagnostic] = []
        has_sorry = False

        for line_num, line_text in enumerate(sanitized_code.splitlines(), start=1):
            for match in FORBIDDEN_PROOF_TOKENS_RE.finditer(line_text):
                has_sorry = True
                token = match.group(1)
                diagnostics.append(
                    CompilerDiagnostic(
                        line=line_num,
                        column=match.start() + 1,
                        severity="error",
                        category="sorry_detected",
                        message=(
                            f"Forbidden incomplete proof placeholder `{token}` detected. "
                            "Replace placeholder with a complete, kernel-checked Lean 4 proof."
                        ),
                    )
                )

            if USER_AXIOM_DECL_RE.match(line_text):
                has_sorry = True
                diagnostics.append(
                    CompilerDiagnostic(
                        line=line_num,
                        column=1,
                        severity="error",
                        category="sorry_detected",
                        message=(
                            "Custom `axiom` declarations are disallowed because they bypass verification. "
                            "State and prove a `theorem` or `lemma` instead."
                        ),
                    )
                )

        return diagnostics, has_sorry

    def _verify_with_lean_subprocess(
        self,
        lean_code: str,
        pre_diagnostics: list[CompilerDiagnostic],
        has_sorry: bool,
    ) -> VerificationResult:
        """
        Write candidate code to an isolated temporary `.lean` file, invoke `lean`
        (or `lake env lean` inside a Mathlib project), and parse compiler output.
        """
        assert self.lean_path is not None
        temp_dir = self.lake_project_dir if self.has_mathlib_workspace else None
        tmp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".lean",
                prefix="tmp_verify_",
                dir=temp_dir,
                encoding="utf-8",
                delete=False,
            ) as tmp_file:
                tmp_file.write(lean_code)
                tmp_path = Path(tmp_file.name)

            if self.has_mathlib_workspace and self.lake_path is not None:
                cmd = [self.lake_path, "env", "lean", str(tmp_path)]
                cwd = str(self.lake_project_dir)
            else:
                cmd = [self.lean_path, str(tmp_path)]
                cwd = None

            completed = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
            )

            combined_output = "\n".join(
                part for part in (completed.stdout.strip(), completed.stderr.strip()) if part
            )
            parsed_diags = self.parse_lean_output(combined_output)
            all_diags = pre_diagnostics + parsed_diags

            has_error = any(d.severity == "error" for d in all_diags)
            passed = (completed.returncode == 0) and (not has_error) and (not has_sorry)

            return VerificationResult(
                passed=passed,
                mode="lean4_compiler",
                has_sorry=has_sorry,
                diagnostics=all_diags,
                raw_output=combined_output,
                elapsed_ms=0.0,
            )

        except subprocess.TimeoutExpired:
            timeout_diag = CompilerDiagnostic(
                severity="error",
                category="other",
                message=(
                    f"Lean 4 typechecking timed out after {self.timeout_seconds}s. "
                    "Simplify expensive search tactics (e.g., unbounded `aesop` or deep `omega`/`ring` terms)."
                ),
            )
            return VerificationResult(
                passed=False,
                mode="lean4_compiler",
                has_sorry=has_sorry,
                diagnostics=pre_diagnostics + [timeout_diag],
                raw_output=f"TimeoutExpired after {self.timeout_seconds}s",
                elapsed_ms=0.0,
            )
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @staticmethod
    def parse_lean_output(raw_output: str) -> list[CompilerDiagnostic]:
        """
        Parse multi-line Lean 4 compiler diagnostics into `CompilerDiagnostic` objects,
        preserving indented unsolved tactic goal states (`⊢ ...`).
        """
        if not raw_output.strip():
            return []

        diagnostics: list[CompilerDiagnostic] = []
        current_header: dict[str, str | int] | None = None
        body_lines: list[str] = []

        def flush_current() -> None:
            if current_header is None:
                return
            full_msg_lines = [str(current_header["msg"])] + body_lines
            full_text = "\n".join(line for line in full_msg_lines if line.strip()).strip()

            # Separate tactic goal state (starting at `⊢` or `case `) for cleaner LLM repair prompts
            goal_lines: list[str] = []
            msg_lines: list[str] = []
            capturing_goal = False
            for line in full_text.splitlines():
                if "⊢" in line or line.lstrip().startswith("case "):
                    capturing_goal = True
                if capturing_goal:
                    goal_lines.append(line)
                else:
                    msg_lines.append(line)

            primary_msg = "\n".join(msg_lines).strip() or full_text
            goal_state = "\n".join(goal_lines).strip() or None
            severity_str = str(current_header["severity"])
            severity = severity_str if severity_str in ("error", "warning", "info") else "error"

            # Ignore benign `declaration uses 'sorry'` warnings here because `_check_forbidden_constructs`
            # already elevates `sorry` to a strict error with exact token coordinates.
            if severity == "warning" and "uses 'sorry'" in primary_msg:
                return

            diagnostics.append(
                CompilerDiagnostic(
                    line=int(current_header["line"]),
                    column=int(current_header["col"]),
                    severity=severity,  # type: ignore[arg-type]
                    category=classify_diagnostic_message(full_text),
                    message=primary_msg,
                    goal_state=goal_state,
                )
            )

        for raw_line in raw_output.splitlines():
            match = LEAN_DIAG_HEADER_RE.match(raw_line)
            if match:
                flush_current()
                current_header = {
                    "line": int(match.group("line")),
                    "col": int(match.group("col")),
                    "severity": match.group("severity"),
                    "msg": match.group("msg"),
                }
                body_lines = []
            elif current_header is not None:
                body_lines.append(raw_line)

        flush_current()

        # Fallback if `lean` emitted a non-standard fatal error without line/col headers
        if not diagnostics and "error" in raw_output.lower():
            diagnostics.append(
                CompilerDiagnostic(
                    severity="error",
                    category=classify_diagnostic_message(raw_output),
                    message=raw_output.strip(),
                )
            )

        return diagnostics

    def _verify_with_fallback_analyzer(
        self,
        raw_code: str,
        sanitized_code: str,
        pre_diagnostics: list[CompilerDiagnostic],
        has_sorry: bool,
    ) -> VerificationResult:
        """
        Multi-pass static analyzer emulating Lean 4 compiler checks when `lean` is not
        installed locally. Catches real structural mistakes LLMs make during translation:
            1. Empty output or missing `theorem` / `lemma` declaration.
            2. Raw LaTeX commands leaked into Lean source (`\\mathbb`, `\\le`, `\\frac`).
            3. Legacy Lean 3 `begin ... end` tactic blocks instead of Lean 4 `:= by`.
            4. Unbalanced brackets/parentheses/braces/angle-brackets (`()`, `{}`, `[]`, `⟨⟩`).
            5. Missing `import Mathlib` when referencing Mathlib4-only types/theorems.
            6. Missing proof body (`:=`) or empty tactic block after `:= by`.
            7. Synthesized placeholder holes (`_`) left unsolved in tactic/term proofs.
        """
        diagnostics: list[CompilerDiagnostic] = list(pre_diagnostics)
        lines = sanitized_code.splitlines()

        if not sanitized_code.strip():
            diagnostics.append(
                CompilerDiagnostic(
                    line=1,
                    column=1,
                    severity="error",
                    category="syntax_error",
                    message="Empty Lean 4 source file: expected a `theorem` or `lemma` declaration.",
                )
            )
            return self._build_fallback_result(diagnostics, has_sorry)

        # 1. Check for leaked LaTeX tokens
        for line_num, line_text in enumerate(lines, start=1):
            latex_match = RAW_LATEX_LEAK_RE.search(line_text)
            if latex_match:
                diagnostics.append(
                    CompilerDiagnostic(
                        line=line_num,
                        column=latex_match.start() + 1,
                        severity="error",
                        category="syntax_error",
                        message=(
                            f"Raw LaTeX macro `{latex_match.group(1)}` is invalid in Lean 4 syntax. "
                            "Use Unicode mathematical notation (`ℝ`, `≤`, `∀`, `∃`, `→`) or Lean identifiers."
                        ),
                    )
                )

        # 2. Reject Lean 3 `begin ... end` blocks
        lean3_match = LEAN3_BEGIN_END_RE.search(sanitized_code)
        if lean3_match:
            line_num = sanitized_code[: lean3_match.start()].count("\n") + 1
            diagnostics.append(
                CompilerDiagnostic(
                    line=line_num,
                    column=1,
                    severity="error",
                    category="syntax_error",
                    message=(
                        "Lean 3 `begin ... end` tactic block syntax is removed in Lean 4. "
                        "Use `:= by` followed by indented Lean 4 tactics."
                    ),
                )
            )

        # 3. Check delimiter balance across `()`, `{}`, `[]`, `⟨⟩`
        open_to_close = {"(": ")", "{": "}", "[": "]", "⟨": "⟩"}
        close_to_open = {v: k for k, v in open_to_close.items()}
        stack: list[tuple[str, int, int]] = []
        for line_num, line_text in enumerate(lines, start=1):
            for col_num, ch in enumerate(line_text, start=1):
                if ch in open_to_close:
                    stack.append((ch, line_num, col_num))
                elif ch in close_to_open:
                    if not stack or stack[-1][0] != close_to_open[ch]:
                        expected = open_to_close[stack[-1][0]] if stack else "none"
                        diagnostics.append(
                            CompilerDiagnostic(
                                line=line_num,
                                column=col_num,
                                severity="error",
                                category="syntax_error",
                                message=f"Unexpected closing delimiter `{ch}` (expected `{expected}`).",
                            )
                        )
                    else:
                        stack.pop()
        for opener, line_num, col_num in stack:
            diagnostics.append(
                CompilerDiagnostic(
                    line=line_num,
                    column=col_num,
                    severity="error",
                    category="syntax_error",
                    message=f"Unclosed delimiter `{opener}`; expected matching `{open_to_close[opener]}`.",
                )
            )

        # 4. Require at least one `theorem` or `lemma` declaration with `:` and `:=`
        decl_match = re.search(
            r"^\s*(?:noncomputable\s+)?(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)",
            sanitized_code,
            re.MULTILINE,
        )
        if not decl_match:
            diagnostics.append(
                CompilerDiagnostic(
                    line=1,
                    column=1,
                    severity="error",
                    category="syntax_error",
                    message="No top-level `theorem <name>` or `lemma <name>` declaration found.",
                )
            )
        else:
            decl_line = sanitized_code[: decl_match.start()].count("\n") + 1
            after_decl = sanitized_code[decl_match.end() :]
            if ":" not in after_decl:
                diagnostics.append(
                    CompilerDiagnostic(
                        line=decl_line,
                        column=1,
                        severity="error",
                        category="syntax_error",
                        message=f"Declaration `{decl_match.group(2)}` is missing its type signature `: <Prop>`.",
                    )
                )
            if ":=" not in after_decl:
                diagnostics.append(
                    CompilerDiagnostic(
                        line=decl_line,
                        column=1,
                        severity="error",
                        category="syntax_error",
                        message=(
                            f"Declaration `{decl_match.group(2)}` is missing `:= <proof>` or `:= by <tactics>`."
                        ),
                    )
                )
            else:
                proof_body = after_decl.split(":=", maxsplit=1)[1].strip()
                if not proof_body or proof_body == "by":
                    diagnostics.append(
                        CompilerDiagnostic(
                            line=len(lines),
                            column=1,
                            severity="error",
                            category="unsolved_goals",
                            message=f"Empty proof body in `{decl_match.group(2)}`; unsolved main theorem goal remains.",
                            goal_state=f"⊢ <statement of {decl_match.group(2)}>",
                        )
                    )
                # Detect bare `_` hole used as final proof term
                elif re.search(r"(?:^|\s)_(?:\s|$)", proof_body) and "refine" not in proof_body:
                    hole_line = len(lines)
                    diagnostics.append(
                        CompilerDiagnostic(
                            line=hole_line,
                            column=1,
                            severity="error",
                            category="unsolved_goals",
                            message="don't know how to synthesize placeholder `_` in proof body.",
                            goal_state=f"case h\n⊢ <subgoal of {decl_match.group(2)}>",
                        )
                    )

        # 5. Check Mathlib imports when Mathlib-specific identifiers appear
        has_mathlib_import = bool(
            re.search(r"^\s*import\s+Mathlib(?:\.[A-Za-z0-9_]+)*\b", sanitized_code, re.MULTILINE)
        )
        if not has_mathlib_import:
            for symbol in MATHLIB_ONLY_SYMBOLS:
                idx = sanitized_code.find(symbol)
                if idx != -1:
                    sym_line = sanitized_code[:idx].count("\n") + 1
                    diagnostics.append(
                        CompilerDiagnostic(
                            line=sym_line,
                            column=1,
                            severity="error",
                            category="unknown_identifier",
                            message=(
                                f"unknown identifier `{symbol}`: symbol belongs to Mathlib4, "
                                "but no `import Mathlib` statement was included at the top of the file."
                            ),
                        )
                    )
                    break

        return self._build_fallback_result(diagnostics, has_sorry)

    @staticmethod
    def _build_fallback_result(
        diagnostics: list[CompilerDiagnostic], has_sorry: bool
    ) -> VerificationResult:
        has_error = any(d.severity == "error" for d in diagnostics)
        raw_summary = (
            "Fallback static verification passed (Lean 4 compiler not installed locally)."
            if not has_error and not has_sorry
            else "\n".join(f"line {d.line or 1}: {d.severity}: {d.message}" for d in diagnostics)
        )
        return VerificationResult(
            passed=(not has_error) and (not has_sorry),
            mode="heuristic_fallback",
            has_sorry=has_sorry,
            diagnostics=diagnostics,
            raw_output=raw_summary,
            elapsed_ms=0.0,
        )
