# Design

## Context

See `proposal.md` for motivation and `specs/` for requirements.

Currently `AntoraLoader._parse_playbook()` turns every `content.sources` entry
into a source dict (`url`, `name`, `branches`, `start_path`, `tags`), and
`_load_all_components()` loads each one whose local directory exists. The CLI's
`components`, `--clone`, and `update` commands reuse the same parsed sources via
`get_content_sources()`. Ingestion reconciles chunks by component and deletes
chunks only for `loaded_components`; components not loaded locally are retained.

## Goals / Non-Goals

**Goals:**
- One configuration list that consistently controls loading, cloning, updating,
  listing, and store reconciliation.
- URL matching that is insensitive to clone style (`https` vs SSH) and minor
  formatting differences.
- Disabled components are actually removed from the store on the next ingest.

**Non-Goals:**
- Module-level selection. Disabling is per repository/component.
- Changing the published Antora site build or the shared playbook.
- CLI flags overriding the config list.
- Editing or filtering documents inside a component.

## Decisions

### Config lives in `SourcesConfig`

Add `disabled_sources: list[str] = Field(default_factory=list)` to
`SourcesConfig`. `AntoraLoader` accepts the list as an optional constructor
argument (default empty) so tests and non-config callers can construct it
directly. CLI commands (`ingest`, `components`, `update`) and the server's
`/ingest` endpoint pass `config.sources.disabled_sources` to the loader.

Alternative: a top-level config section. Rejected because the setting is
inherently about sources and already has a natural home.

### Parse all sources, mark disabled ones

`_parse_playbook()` keeps every source in `component_sources` and adds a
`disabled: bool` flag computed by normalized URL match. `get_content_sources()`
returns all sources so `components --list-sources` can show disabled ones with a
marker, while `_load_all_components()` and `_clone_component_repositories()` skip
sources flagged `disabled`.

Alternative: drop disabled entries during parsing. Rejected because listing and
component management need to distinguish "not in playbook" from "disabled".

### URL normalization

A small helper strips whitespace, trailing slashes, and a trailing `.git`, then
reduces both `scheme://host/path` and `git@host:path` forms to
`host/path`. Two URLs match when those normalized values are equal. Host
comparison is case-insensitive; repository path is compared as-is.

### Identify disabled components for reconciliation

Stored chunks are keyed by the component name from `antora.yml`, not by repo
URL. To find chunks to delete, resolve each disabled source to a component
name:

1. If a local checkout exists at any candidate path, read its `antora.yml` and
   use its `name` (fallback `title`), mirroring `_load_antora_config()`.
2. Otherwise fall back to the URL-derived name
   (`_extract_component_name()`).

`Ingestion` passes these names as the deletion scope together with loaded
components. `reconcile_chunks()` gains an optional `removed_components`
parameter; deletion applies when `chunk.component` is in
`loaded_components` or `removed_components`. The guard that rejects
synchronization with no components is relaxed to accept a run where every
playbook source is disabled, so disabling the last component can still purge its
chunks.

### CLI/server behavior

- `ingest` (including test mode) loads through the configured loader, so
  disabled sources are skipped and previously indexed disabled components are
  removed.
- `components --clone` and `update` skip disabled sources.
- `components --list-sources` prints all sources, visibly marking disabled ones.
- Single-component roots have no playbook, so the setting is ignored.

## Risks / Trade-offs

- [Repo basename differs from `antora.yml` component name and local checkout is
  absent] → Chunks may not be identified for deletion. Mitigation: prefer the
  local `antora.yml` name when a checkout exists; document that the local
  directory should exist for exact matching.
- [All sources disabled] → Ingest succeeds with an empty corpus instead of
  refusing. This is intentional so the store can be emptied; an empty
  `disabled_sources` restores normal behavior.
- [Typo in disabled URL matches nothing] → Source stays enabled with no error.
  Mitigation: `--list-sources` shows which sources are disabled; optionally log
  disabled entries that match no playbook source.
- [Re-enabling re-embeds content] → Embedding cache may still hold vectors, so
  unchanged content is typically cheap to restore.

## Migration Plan

No data migration. Add the desired repository URLs to `sources.disabled_sources`
and run `docoracle ingest` (or `update`); previously indexed chunks for those
components are deleted in the same run. Remove an entry and re-ingest to
re-enable.
