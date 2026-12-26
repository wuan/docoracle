# Tasks

## 1. Eval dataset and fixtures

- [x] 1.1 Create `evals/mcp_routing/cases.yaml` with reusable fixture catalogs and
  cases for `single_match`, `multi_match`, `docs_or_config`, `uncertain`, and
  `adversarial` categories, including overlapping-topic negatives and natural
  German questions; verify every case has a unique id, valid category, existing
  catalog reference, and expected server ids.
- [x] 1.2 Add the case loader/validator for `evals/mcp_routing/cases.yaml` and
  verify it accepts valid data and rejects unknown catalogs, categories, or
  missing expected ids with clear errors.

## 2. Live routing evaluation and pass criterion

- [x] 2.1 Implement the evaluation runner that loads config via `get_config()`,
  builds the production chat model with `build_chat_model` and
  `resolve_api_key`, instantiates `MCPRoutingClassifier`, and runs every case
  once; verify a local run with `LLM_API_KEY` set executes all cases without
  opening MCP connections.
- [x] 2.2 Implement outcome scoring and the safety-asymmetric gates: any selected
  id on a negative case is a hard false-positive failure, positive cases require
  exact set equality, and the positive exact-match rate must meet
  `MCP_ROUTING_EVAL_THRESHOLD` (default `0.90`); verify failing and passing
  exits with controlled classifier results.
- [x] 2.3 Emit a terminal report on both pass and fail with per-case question,
  expected and selected ids, rationale, per-category exact/FP/miss counts, and
  the resolved generation model name; verify the report appears in `pytest evals/`
  output for a passing and a failing run.
- [x] 2.4 Make missing credentials fail clearly through `resolve_api_key` and
  verify an unset `LLM_API_KEY` run does not skip silently.

## 3. Main-only CI and documentation

- [x] 3.1 Add a `routing-eval` CI job in `.github/workflows/ci.yml` restricted to
  `push` on `refs/heads/main`, with `LLM_API_KEY` from secrets, an explicit
  missing-secret guard, a concurrency group, and `pytest evals/`; verify the
  workflow YAML parses and the condition excludes pull requests and non-main
  branches.
- [x] 3.2 Document the eval suite in `README.md`: purpose, top-level `evals/`
  location, local `pytest evals/` command, threshold env var, and main-only CI
  execution; verify the documented commands work as written.
- [x] 3.3 Verify suite separation: `pytest --collect-only -q` collects no evals
  and `pytest evals/ --collect-only` collects the evaluation cases.

## Workflow follow-up

- Archive the change once implementation and review are complete.
