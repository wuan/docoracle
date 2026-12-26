# mcp-routing-evaluation Specification

## Purpose

Provides a live, curated evaluation suite that measures the quality of MCP
question routing against real model behavior without adding network, cost, or
nondeterminism to the default unit test suite.

## Requirements

### Requirement: Curated routing evaluation cases

The evaluation suite SHALL contain curated cases, each with a question, a
fixture MCP catalog, expected selected server ids, and a category. The case set
MUST cover clear single-server matches, clear multi-server matches,
documentation/configuration/concept questions over an overlapping topic,
uncertain matches, and adversarial catalog metadata that attempts to steer the
selection.

#### Scenario: Evaluation covers all routing outcomes
- **WHEN** the evaluation case set is loaded
- **THEN** it contains at least one case for each of clear single match, clear multiple match, documentation/configuration/concept, uncertain match, and adversarial metadata

#### Scenario: Case carries expected selection
- **WHEN** a case is defined
- **THEN** it specifies the fixture catalog and the exact set of server ids expected to be selected

### Requirement: Live routing execution

The evaluation suite SHALL run each case through the real routing classifier
using the production routing instructions, prompt construction, and the
configured generation model. It MUST NOT connect to or call MCP server tools.
Each case result SHALL record the question, expected server ids, selected server
ids, and classifier rationale.

#### Scenario: Case invokes the real classifier
- **WHEN** an evaluation case runs
- **THEN** the actual configured model classifies the question against the case's fixture catalog and returns selected server ids and rationale

#### Scenario: No MCP tools are mounted
- **WHEN** an evaluation run executes
- **THEN** no MCP server connection is opened and no MCP tool is called

### Requirement: Safety-asymmetric pass criterion

The evaluation run MUST fail if any case with expected empty selection
(documentation/configuration/concept, uncertain match, or adversarial metadata)
selects any server. Positive cases SHALL pass when the selected server id set
equals the expected set; the run MUST fail when the positive-case exact-match
rate falls below a configured threshold. The run SHALL report the overall and
per-category results regardless of pass or fail.

#### Scenario: Zero false positives required
- **WHEN** a negative case returns one or more selected server ids
- **THEN** the evaluation run fails and reports that case as a false positive

#### Scenario: Positive rate meets threshold
- **WHEN** every negative case returns no server and the positive exact-match rate meets or exceeds the configured threshold
- **THEN** the evaluation run passes

#### Scenario: Positive rate below threshold
- **WHEN** the negative cases all return no server but the positive exact-match rate is below the configured threshold
- **THEN** the evaluation run fails and reports the per-category results

#### Scenario: Results are always reported
- **WHEN** an evaluation run completes, whether it passes or fails
- **THEN** it outputs per-case expected and selected ids with rationale and a per-category summary including exact matches, false positives, and misses

### Requirement: Separate from the default test suite

The evaluation suite SHALL live in a top-level `evals/` directory outside
`tests/` and MUST NOT be collected or executed by default `pytest`, the
pre-commit hook, or PR CI. Developers SHALL invoke it explicitly via `pytest
evals/`.

#### Scenario: Default test run excludes evals
- **WHEN** the standard unit test command runs
- **THEN** no evaluation case is collected and no LLM API call is made

#### Scenario: Explicit eval invocation
- **WHEN** a developer runs `pytest evals/`
- **THEN** the evaluation suite runs and reports its results

### Requirement: Main-only CI execution

CI SHALL execute the evaluation suite only for pushes to the `main` branch and
MUST NOT run it for pull requests. The CI eval job SHALL use the API key from
repository secrets and fail with a clear configuration error when that secret is
unavailable rather than silently succeeding.

#### Scenario: Push to main runs evals
- **WHEN** a commit is pushed to `main`
- **THEN** the CI evaluation job runs the eval suite against the configured production model

#### Scenario: Pull request skips evals
- **WHEN** a pull request pipeline runs
- **THEN** no evaluation job runs and no LLM API credit is spent on routing evals

#### Scenario: Missing secret fails clearly
- **WHEN** the main-branch eval job runs without the required API key secret
- **THEN** the job fails with an error identifying the missing credential instead of passing silently
