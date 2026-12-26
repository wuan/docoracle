# cli-update-command Specification

## Purpose

Provides a single CLI subcommand for installed DocOracle deployments to sync Antora component repositories and re-ingest documentation without relying on a repository script.

## Requirements

### Requirement: Combined update subcommand

The CLI SHALL provide a `docoracle update` subcommand that runs component clone/update followed by ingest in one invocation, using the configured Antora root.

#### Scenario: Successful update
- **WHEN** a user runs `docoracle update`
- **THEN** missing component repositories are cloned or existing ones are updated, and documentation is ingested afterward using the configured Antora root

#### Scenario: Single component source setup
- **WHEN** the configured Antora root has no playbook
- **THEN** the update command skips component cloning and still runs ingest

### Requirement: Update reports clone failures with non-zero exit

The update subcommand SHALL continue to ingest after component clone/update failures and SHALL exit with a non-zero status when at least one component clone/update failed.

#### Scenario: A component repository fails to sync
- **WHEN** cloning or updating any component repository fails during `docoracle update`
- **THEN** ingest still runs and the command exits with a non-zero status after ingest completes

#### Scenario: All component repositories succeed
- **WHEN** all component repositories are cloned or updated successfully
- **THEN** ingest runs and the command exits with status zero unless ingest raises an error
