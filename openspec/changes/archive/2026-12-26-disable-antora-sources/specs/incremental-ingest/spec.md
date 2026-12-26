# Spec Delta

## MODIFIED Requirements

### Requirement: Scoped deletion for partially loaded documentation sets

Deletion MUST be limited to components actually loaded during the current ingestion plus components whose playbook sources are explicitly disabled in configuration. Chunks belonging to components that were neither loaded nor disabled MUST remain in the store.

#### Scenario: Component not present locally is retained
- **WHEN** a multi-component playbook references a component that is missing locally during ingestion
- **THEN** that component's existing chunks remain in the store while loaded components are reconciled

#### Scenario: Deleted page in a loaded component is pruned
- **WHEN** a component is loaded successfully and one of its previously ingested pages is no longer present
- **THEN** that page's chunks are removed from the store

#### Scenario: Disabled component chunks are deleted
- **WHEN** a playbook source is listed in `sources.disabled_sources` and ingestion runs
- **THEN** that component's existing chunks are removed from the store while other components are reconciled
