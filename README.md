# Lean 4 Graph Autoformalizer

An iterative, compiler-in-the-loop agentic system that translates graph-structured informal LaTeX theorems into verified **Lean 4** formalizations using compiler diagnostics and unsolved tactic goal states as an automated self-repair signal.

---

## Overview & Motivation

Single-shot LLM autoformalization from informal LaTeX to Lean 4 frequently breaks down on small, deterministic obstacles: drifted Mathlib4 identifier names, implicit binder mismatches (`{x : ℝ}` vs. `(x : ℝ)`), legacy Lean 3 `begin ... end` syntax, or an incomplete final tactic step. Human formalizers rarely write nontrivial Lean proofs in a single pass—they iterate tightly against the Lean 4 kernel and InfoView goal states.

This project implements a lightweight agentic autoformalization pipeline built around two core ideas for structured mathematical knowledge graphs:

1. **Graph-Aware Context Conditioning**: Rather than translating isolated LaTeX sentences, each theorem entry in `data/sample_theorems.json` carries upstream dependency node IDs (`dependencies`), informal proof sketches, and canonical Mathlib4 declaration hints (`mathlib_hints`) so generated statements align with existing library abstractions.
2. **Compiler-in-the-Loop Iterative Self-Repair (`k ≤ 5`)**: Candidate Lean 4 files are checked by `LeanVerifier`, which parses raw compiler output into structured error categories (`unknown_identifier`, `type_mismatch`, `unsolved_goals`, `syntax_error`, `sorry_detected`) and extracts remaining `⊢` tactic goal states. These diagnostics are fed back into targeted repair prompts while strictly rejecting `sorry`, `admit`, and spoofed `axiom` declarations.

---

## System Architecture

```mermaid
flowchart LR
    DB[("Theorem Graph Node<br/>(LaTeX + Upstream Deps)")] --> Prompt["Graph-Aware<br/>Prompt Builder"]
    Prompt --> LLM["Gemini Model<br/>(google-genai SDK)"]
    LLM --> Extract["Lean 4 Code<br/>Extractor"]
    Extract --> Verifier{"LeanVerifier<br/>(lean / lake env lean)"}
    Verifier -- "Exit 0 & Zero sorry/axioms" --> Verified(["Verified Lean 4 Theorem"])
    Verifier -- "Compiler Errors &<br/>Unsolved Goals (⊢)" --> Parser["Diagnostic Categorizer<br/>& Goal Extractor"]
    Parser -- "Targeted Repair Prompt<br/>(iter < max_iters=5)" --> LLM
    Verified --> Eval["Benchmark Telemetry<br/>CSV + Pass@k Plot"]
```

---

## Repository Structure

```text
lean4-graph-autoformalizer/
├── .env.example              # Environment template for GEMINI_API_KEY and GEMINI_MODEL
├── .gitignore                # Ignores .env, caches, and temporary .lean build artifacts
├── requirements.txt          # Minimal dependencies: google-genai, pydantic, dotenv, matplotlib, pandas
├── README.md                 # System overview, architecture, setup guide, and benchmark methodology
├── data/
│   └── sample_theorems.json  # 15 Calculus, Real Analysis, and Linear Algebra theorems with graph metadata
└── src/
    ├── schema.py             # Pydantic models for theorem nodes, compiler diagnostics, and run telemetry
    ├── lean_verifier.py      # Subprocess wrapper for Lean 4 (`lean`) + static structural fallback mode
    ├── agent.py              # Iterative `google-genai` formalization agent with categorized repair prompts
    └── evaluate.py           # Single-shot vs. iterative benchmark runner exporting CSV & Pass@k plots
```

---

## Setup & Quickstart

### 1. Clone & Create a Python 3.10+ Virtual Environment

```bash
git clone https://github.com/OBAID-Sarkalvi/lean4-graph-autoformalizer.git
cd lean4-graph-autoformalizer
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Your Google AI Studio Credentials

Copy `.env.example` to `.env` and add your Google AI Studio API key. The agent uses the official `google-genai` SDK (`from google import genai`), which natively supports both `AQ.` and `AIza` Google AI Studio authentication keys without third-party OpenAI-compatible wrappers:

```bash
cp .env.example .env
```

```ini
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_MODEL=gemini-3.8-flash
```

### 3. Lean 4 Toolchain (Optional — Automatic Fallback Included)

- **Full Kernel Verification Mode (`lean4_compiler`)**: If [elan / Lean 4](https://leanprover-community.github.io/get_started.html) is installed on your `PATH` (or in `~/.elan/bin/lean`), `LeanVerifier` automatically invokes the native `lean` compiler (or `lake env lean` when pointed at a Mathlib4 Lake workspace).
- **Zero-Install Structural Fallback Mode (`heuristic_fallback`)**: If Lean 4 is not installed locally, `LeanVerifier` automatically falls back to a multi-pass Lean 4 static analyzer that enforces `theorem`/`lemma` structure, Mathlib imports, balanced `() {} [] ⟨⟩` delimiters, absence of leaked LaTeX macros or Lean 3 `begin ... end` blocks, and strict rejection of `sorry` / `admit` / `axiom` placeholders.

### 4. Run the Evaluation Benchmark

Run the full 15-theorem comparison (**Single-Shot `k=1`** vs. **Iterative Compiler-Feedback `k ≤ 5`**):

```bash
python src/evaluate.py
```

Useful CLI flags:

```bash
# Quick run on the first 5 theorems with up to 5 repair iterations
python src/evaluate.py --limit 5 --max-iters 5

# End-to-end offline smoke test of the verifier, repair loop, CSV export, and plotting (no API key required)
python src/evaluate.py --offline-mock
```

---

## Benchmark Dataset & Evaluation Metrics

### Dataset Coverage (`data/sample_theorems.json`)

| Domain | Count | Representative MathDB Entries |
| :--- | :---: | :--- |
| **Calculus** | 5 | Algebraic Limit Sum Rule, Squeeze Theorem, Differentiability $\Rightarrow$ Continuity, Rolle's Theorem, Lagrange Mean Value Theorem |
| **Real Analysis** | 5 | Triangle Inequality, Reverse Triangle Inequality, Cauchy $\Rightarrow$ Bounded, Uniform $\Rightarrow$ Pointwise Continuity, Contraction Fixed-Point Uniqueness |
| **Linear Algebra** | 5 | Kernel Closure, Injectivity via Trivial Kernel, Idempotent Operator Eigenvalues $\in \{0, 1\}$, Finite-Dimensional Rank–Nullity, Cyclic Trace Invariance $\operatorname{tr}(AB) = \operatorname{tr}(BA)$ |

### Metrics & Artifacts Generated

Running `python src/evaluate.py` produces two artifacts in `results/`:

1. **`results/benchmark_summary.csv`**: Per-theorem breakdown recording `verifier_mode`, `single_shot_passed`, `iterative_passed`, `solved_at_iteration`, `iterations_used`, `initial_error_category`, `final_error_category`, and wall-clock latency (`total_elapsed_ms`).
2. **`results/pass_at_k_comparison.png`**: Two-panel diagnostic visualization plotting:
   - **Panel A**: Cumulative verification rate (`Pass@k` for $k \in \{1, 2, 3, 4, 5\}$) demonstrating convergence across compiler-feedback iterations relative to the Single-Shot ($k = 1$) baseline.
   - **Panel B**: Domain-stratified pass rates across Calculus, Real Analysis, and Linear Algebra.

### Key Diagnostic Failure Modes Addressed by Iterative Repair

| Diagnostic Category | Typical Single-Shot LLM Error | Compiler-Guided Self-Repair Action |
| :--- | :--- | :--- |
| `unknown_identifier` | Hallucinated Lean 3 snake_case lemma name or omitted `import Mathlib` | Adds `import Mathlib` / `open` namespaces or unfolds into direct tactic steps |
| `type_mismatch` | Implicit `{x : ℝ}` vs. explicit `(x : ℝ)` argument mismatch or missing `ℕ → ℝ` coercion | Aligns binder types and hypothesis argument ordering |
| `unsolved_goals` | Tactic (`simp`, `ring`) leaves residual inequality or boundary case open | Reads extracted `⊢` goal state and closes remaining branch (`linarith`, `calc`, `exact`) |
| `syntax_error` | Legacy Lean 3 `begin ... end` block or leaked LaTeX macro (`\le`, `\mathbb{R}`) | Rewrites in idiomatic Lean 4 `:= by` syntax with Unicode notation |
| `sorry_detected` | Model emits `sorry` on a nontrivial sublemma (Lean 4 exits 0 with warning) | Strictly flagged as an error by `LeanVerifier`, forcing a complete proof |

---

## Roadmap

- **Semantic Faithfulness Verification (`Compile@k` vs. `Faithful@k`)**: Pair kernel proof checking with blind back-translation, hypothesis non-vacuity checks, and definitional equivalence verification to prevent statement drift.
- **Topological Graph Traversal**: Formalize theorem nodes in dependency order (`DAG` topological sort) so newly verified Lean 4 declarations become importable premises for downstream theorems.
- **Semantic Premise Retrieval**: Integrate vector/type-signature retrieval (e.g., LeanSearch / Loogle) into the `unknown_identifier` repair branch to ground Mathlib4 lemma names before generation.
- **Best-First Tactic Tree Search**: Extend linear `k`-step file repair to state-level branching over Lean REPL / Pantograph tactic states for deeper proofs.
