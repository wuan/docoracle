# Proposal

## Why

The MCP routing classifier is exercised only with deterministic fake models in
`tests/test_mcp_routing.py`, so its real prompt-and-model behavior is unverified.
A prompt or model change can silently route documentation questions to MCP tools
or stop selecting tools for clear action requests. We need a live, curated
evaluation suite that measures classification quality without putting network,
cost, or nondeterminism into the fast unit test suite.

## What Changes

- Add a top-level `evals/` suite, separate from `tests/`, containing curated
  MCP routing questions and fixture catalogs.
- Run the real `MCPRoutingClassifier` against each case using the configured
  production model and record expected vs selected server ids, rationale, and
  per-category outcomes.
- Gate eval runs with a safety-asymmetric criterion: no false positives on
  documentation/configuration, uncertain, or adversarial cases; a configurable
  exact-match threshold on positive cases; per-category results always reported.
- Run the eval in CI only on pushes to `main`, with cost controls, so pull
  requests never spend LLM API credit.
- Add developer documentation for running the eval locally.

## Capabilities

### New Capabilities

- `mcp-routing-evaluation`: a live evaluation suite for MCP question routing,
  including curated cases, fixture catalogs, safety-asymmetric pass criteria,
  and main-only CI execution.

### Modified Capabilities

None.

## Impact

- New `evals/` directory and eval runner/helpers.
- New CI job in `.github/workflows/ci.yml` gated to pushes on `main`, using the
  `LLM_API_KEY` secret.
- Existing `tests/`, pre-commit hooks, and coverage configuration remain
  unchanged.
- No production code or runtime behavior changes; the suite uses
  `MCPRoutingClassifier` and existing configuration/model construction.
