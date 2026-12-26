# Proposal

## Why

The main Antora site playbook lists multiple documentation repositories, and
DocOracle indexes every one of them. There is currently no way to exclude a
selected repository without editing the shared playbook, so unwanted content
cannot be kept out of answers and search results.

## What Changes

- Add a `sources.disabled_sources` configuration list of repository URLs.
- Match disabled entries against playbook source URLs after normalization so
  trailing slashes, `.git` suffixes, and HTTPS/SSH forms of the same repository
  are equivalent.
- Skip disabled sources during document loading, including in test mode.
- Skip disabled sources during `components --clone` and `update`, and show
  them as disabled in `components --list-sources`.
- On ingestion, delete stored chunks belonging to disabled components instead
  of retaining them, while continuing to retain chunks for components that are
  merely missing locally.
- Re-enabling a source restores its documents on the next ingest.

## Capabilities

### New Capabilities

- `source-selection`: Disabling selected Antora content sources by repository
  URL across loading, component management, and store synchronization.

### Modified Capabilities

- `incremental-ingest`: Scoped deletion must also remove chunks for sources
  explicitly disabled in configuration, not only chunks for loaded components.

## Impact

- `src/docoracle/core/config.py` (`SourcesConfig`)
- `src/docoracle/core/loader.py` (`AntoraLoader` source parsing and loading)
- `src/docoracle/core/ingestion.py` (reconciliation deletion scope)
- `src/docoracle/cli.py` (`ingest`, `components`, `update`)
- `src/docoracle/server/main.py` (HTTP ingest uses the same loader/config)
- `config.yaml` and README documentation
