# Tasks

## 1. Configuration and URL matching

- [x] 1.1 Add `disabled_sources: list[str]` (default empty) to `SourcesConfig` in `src/docoracle/core/config.py` and verify config parsing tests pass
- [x] 1.2 Implement repository URL normalization/matching (trailing slash, `.git`, HTTPS/SSH equivalence, case-insensitive host) and verify unit tests cover matching and non-matching cases using synthetic example URLs
- [x] 1.3 Pass configured disabled URLs into `AntoraLoader` from CLI `ingest`, `components`, and `update`, and from the server `/ingest` endpoint; verify each caller is covered by tests or existing call-site assertions

## 2. Loader filtering

- [x] 2.1 Keep all playbook sources in `component_sources` with a `disabled` flag and skip disabled sources in `_load_all_components()`; verify disabled documents are excluded and disabled missing sources produce no missing-component warning
- [x] 2.2 Ensure ingest test mode respects disabled sources; verify test-mode output excludes disabled components
- [x] 2.3 Verify single-component roots without a playbook ignore `disabled_sources`

## 3. Component management and store reconciliation

- [x] 3.1 Mark disabled sources in `components --list-sources` output and skip disabled sources in `--clone` and `update`; verify with CLI tests using synthetic example URLs
- [x] 3.2 Resolve disabled source component names from the local `antora.yml` when present, falling back to the URL-derived name; verify unit tests cover both paths
- [x] 3.3 Extend `reconcile_chunks()` / ingestion with a deletion scope for disabled components and allow synchronization when all playbook sources are disabled; verify tests cover removing previously indexed disabled chunks, retaining missing-local components, and restoring chunks after re-enabling
- [x] 3.4 Document `sources.disabled_sources` in `config.yaml` and README, using placeholder repository URLs only; verify no private hostnames appear

## 4. Integration verification

- [x] 4.1 Run the full test suite and `openspec validate disable-antora-sources --strict`; verify all pass
- [x] 4.2 Check the change artifacts contain no private repository URLs; verify with a grep for internal hostnames
