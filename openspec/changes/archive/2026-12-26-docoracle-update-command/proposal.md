# Proposal

## Why

Refreshing documentation from an installed DocOracle copy currently depends on the repository's `update.sh`, which hardcodes `uv run` and a repo-local `antora-docs` path. Installations without the source checkout have no supported one-step way to pull components and re-ingest, and the script swallows clone failures.

## What Changes

- Add a `docoracle update` subcommand that runs component clone/update followed by ingest in a single invocation, using the configured Antora root.
- Exit non-zero after ingest when any component clone/update failed, so scheduled runs report failures while still refreshing available components.
- Remove `update.sh` and update documentation references to point at `docoracle update`.
- Server restart remains out of scope; the running server already reloads a newly published store.

## Capabilities

### New Capabilities

- `cli-update-command`: Combined component sync and ingest subcommand for installed DocOracle deployments, including failure reporting.

### Modified Capabilities

## Impact

- `src/docoracle/cli.py`: new `update` command and shared result handling for component sync failures.
- `update.sh`: removed.
- `README.md`: references to `update.sh` replaced with `docoracle update`.
- CLI tests covering command composition and failure exit status.
