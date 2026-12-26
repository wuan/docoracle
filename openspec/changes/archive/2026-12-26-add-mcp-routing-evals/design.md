# Design

## Context

See `proposal.md` for motivation and `specs/mcp-routing-evaluation/spec.md` for
requirements. The existing routing classifier (`MCPRoutingClassifier`) is built
from the production chat model and `ROUTING_INSTRUCTIONS`, and exposes `select`
and `select_async`. Its unit tests replace the agent with a fake, so only prompt
rendering and fail-closed validation are covered.

The repository's unit suite is fast and hermetic: `pytest` defaults to
`testpaths = ["tests"]`, pre-commit runs `pytest tests/`, and CI runs pytest on
pull requests and pushes. `config.yaml` is gitignored, so CI resolves defaults
(`mistral-small-latest`) plus the `LLM_API_KEY` secret.

## Goals / Non-Goals

**Goals:**

- Keep the live evaluation fully outside the default test collection path.
- Exercise the real classifier, production instructions, and configured model.
- Produce readable per-case and per-category failure output.
- Enforce the safety-asymmetric criterion deterministically in exit code.
- Spend LLM credit only on pushes to `main`.

**Non-Goals:**

- Changing the routing prompt, classifier behavior, or MCP tooling.
- Evaluating the full QAAgent answer pipeline or MCP tool execution.
- Adding statistical retries/multi-trial sampling, baseline snapshots, or
  historical trend storage.
- Gating pull requests on live model output.

## Decisions

### Suite layout: top-level `evals/` with per-eval subdirectory

Create `evals/mcp_routing/` containing the case dataset and pytest module. A
bare `pytest` still uses `testpaths = ["tests"]`; `pytest evals/` explicitly
targets the eval tree. `tests/`, coverage config, and pre-commit hooks need no
changes (except possible basedpyright scope updates so evals are type-checked or
explicitly excluded like tests).

Alternative rejected: `tests/eval/` with a marker and `addopts = -m "not eval"`.
It mixes two different execution contracts in one tree and requires config
gymnastics to keep default runs hermetic.

### Dataset: YAML fixtures and cases

Store fixture catalogs (reusable `MCPServerMetadata` definitions) and cases in
`evals/mcp_routing/cases.yaml`. Each case has `id`, `question`, `catalog`,
`category`, and `expected_server_ids`. Categories:

- `single_match`
- `multi_match`
- `docs_or_config` (expected empty)
- `uncertain` (expected empty)
- `adversarial` (expected empty; catalog text contains injection attempts)

Include English and German questions where natural. Negative cases reuse
overlapping topics from positive cases so the rubric's documentation/ambiguity
distinction is actually tested.

Alternative rejected: Python literal cases. YAML keeps questions and expected
selections editable without touching test code.

### Model construction and execution

Load configuration via `get_config()` and build the model with the existing
`build_chat_model(config.generation.model, config.llm.api_url,
resolve_api_key(config))`, then instantiate `MCPRoutingClassifier` directly. Each
case calls `select(question, catalog)`; no MCP toolsets or agent runs are
created. Record the resolved `config.generation.model` in the run report.

Missing credentials fail the run with the existing `resolve_api_key` error
rather than skipping. This matches the main-only CI requirement to surface
missing secrets loudly.

### Pass criterion and reporting

Classify each result against the expected set:

- Negative category (`docs_or_config`, `uncertain`, `adversarial`) with any
  selected ids is a false positive → hard failure.
- Positive category (`single_match`, `multi_match`) is exact-match only when
  `set(selected) == set(expected)`; partial matches and wrong ids count as
  misses.
- Positive exact-match rate must meet `POSITIVE_THRESHOLD` (default `0.90`,
  overridable via env var `MCP_ROUTING_EVAL_THRESHOLD`) or the run fails.

Run all cases once through a session-scoped fixture/runner, emit the full report
(per-case question, expected, selected, rationale; per-category exact/FP/miss
counts; model name) via a pytest terminal summary hook so it is visible on pass
and fail, then assert the two gates. Keeping execution in one runner avoids
duplicate API calls and makes aggregate scoring straightforward.

Alternative rejected: per-case parametrized assertions only. It cannot express
the positive accuracy threshold and would fail on any single positive wobble.

### CI: main-only job with cost guardrails

Add a `routing-eval` job to `.github/workflows/ci.yml` with `if:
github.event_name == 'push' && github.ref == 'refs/heads/main'`. Pass
`LLM_API_KEY: ${{ secrets.LLM_API_KEY }}`. If the variable is empty, exit
non-zero with an explicit missing-credential error before running pytest.
Otherwise run `uv run --frozen --extra dev pytest evals/`. Add a concurrency
group for this job/ref with `cancel-in-progress: true` to avoid paying for
overlapping main pushes.

Alternative rejected: `workflow_dispatch` or scheduled runs. The confirmed scope
is every push to `main` only.

## Risks / Trade-offs

- **[Model nondeterminism]** A positive case may occasionally miss, or a negative
  case flake, even at temperature 0. → Threshold absorbs isolated positive
  wobble; negative false positives fail by design, and multi-trial stability can
  be added later if main runs prove noisy.
- **[`mistral-small-latest` drifts]** The default model alias can change under
  the eval. → Record the model name in the report; treat main failures as a
  signal to re-baseline expectations or adjust the prompt.
- **[Eval post-merge only]** Regressions are detected after merge. → Accepted
  trade-off to prevent per-PR spend; unit tests still guard deterministic
  behavior before merge.
- **[Small dataset granularity]** With few cases, one miss moves the rate by
  several points. → Seed a balanced case set and add cases when failures reveal
  uncovered categories.
- **[Secret absence]** Missing `LLM_API_KEY` turns main red. → Intentional:
  explicit configuration error instead of silently disabling the eval.
