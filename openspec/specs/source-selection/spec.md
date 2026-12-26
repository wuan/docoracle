# source-selection Specification

## Purpose

Lets operators exclude selected Antora content sources from DocOracle by
repository URL without editing the shared site playbook.

## Requirements

### Requirement: Configurable disabled content sources

The configuration MUST accept a list of repository URLs under
`sources.disabled_sources`. When the list is empty or omitted, all playbook
sources MUST remain enabled.

#### Scenario: Disabled source URL is configured
- **WHEN** a playbook source URL is listed in `sources.disabled_sources`
- **THEN** that source is treated as disabled

#### Scenario: No disabled sources configured
- **WHEN** `sources.disabled_sources` is absent or empty
- **THEN** every playbook source is enabled

### Requirement: Normalized URL matching

Disabled source URLs MUST be compared with playbook source URLs after
normalization: trailing slashes and a trailing `.git` suffix are ignored, and
HTTPS and SSH forms of the same host and repository path MUST match.

#### Scenario: Trailing slash matches
- **WHEN** the disabled entry omits a trailing slash present in the playbook URL, or vice versa
- **THEN** the source is disabled

#### Scenario: Git suffix matches
- **WHEN** the disabled entry includes `.git` and the playbook URL does not, or vice versa
- **THEN** the source is disabled

#### Scenario: HTTPS and SSH forms match
- **WHEN** the playbook uses `https://git.example.com/doc/repo` and the disabled entry uses `git@git.example.com:doc/repo.git`
- **THEN** the source is disabled

#### Scenario: Different repository is not disabled
- **WHEN** the disabled entry names a different host or repository path
- **THEN** the source remains enabled

### Requirement: Disabled sources are not loaded

Loading an Antora playbook MUST skip disabled sources. Their documents MUST NOT
appear in loaded documents, chunks, or ingestion results, including in test
mode, and they MUST NOT be reported as missing locally.

#### Scenario: Disabled component documents are excluded
- **WHEN** ingestion loads a playbook containing a disabled source
- **THEN** no documents or chunks from that component are produced

#### Scenario: Disabled source is not reported missing
- **WHEN** a disabled source has no local checkout during ingestion
- **THEN** no missing-component warning is emitted for it

#### Scenario: Test mode respects disabled sources
- **WHEN** ingest test mode loads a playbook containing a disabled source
- **THEN** chunks from that component are not displayed

### Requirement: Disabled sources are skipped in component management

Component management MUST NOT clone or update disabled sources. Listing playbook
sources MUST include disabled sources marked as disabled.

#### Scenario: Clone skips disabled sources
- **WHEN** the clone command runs against a playbook with a disabled source
- **THEN** the disabled repository is not cloned or updated

#### Scenario: Update skips disabled sources
- **WHEN** the update command runs against a playbook with a disabled source
- **THEN** the disabled repository is not cloned or updated before ingest

#### Scenario: Listing shows disabled sources
- **WHEN** the list-sources command runs against a playbook with a disabled source
- **THEN** the disabled source is shown and identified as disabled

### Requirement: Disabling removes previously indexed content

On ingestion, stored chunks belonging to disabled components MUST be deleted,
even though the source is still listed in the playbook. Re-enabling the source
MUST restore its documents on the next ingestion.

#### Scenario: Previously indexed disabled component is removed
- **WHEN** a component was indexed and its source is then disabled and ingestion runs
- **THEN** that component's chunks are removed from stored chunks and both search indices

#### Scenario: Re-enabled component is restored
- **WHEN** a disabled source is removed from the disabled list and ingestion runs
- **THEN** its documents are loaded and indexed again

### Requirement: Single-component mode is unaffected

When the Antora root has no playbook, disabled source configuration MUST have no
effect.

#### Scenario: Disabled list ignored without playbook
- **WHEN** ingestion runs against a single component with `sources.disabled_sources` configured
- **THEN** the single component is loaded normally
