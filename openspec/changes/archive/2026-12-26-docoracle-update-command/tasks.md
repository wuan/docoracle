# Tasks

## 1. CLI update command

- [x] 1.1 Extract component sync into a shared helper that returns failed repository names while preserving `components` output and exit behavior; verify with existing CLI tests and a unit test covering failed repository reporting
- [x] 1.2 Add `docoracle update` command that runs component sync from the configured Antora root followed by ingest, and exits non-zero after ingest when any clone/update failed; verify with CLI runner tests for success ordering and exit codes
- [x] 1.3 Cover update edge cases in CLI tests: no playbook skips cloning but ingests, and a failed clone still runs ingest then reports non-zero; verify with `uv run --extra dev pytest`

## 2. Documentation and cleanup

- [x] 2.1 Remove `update.sh` and update README references to `docoracle update`; verify `rg "update\.sh" --glob '!openspec/changes/archive/**'` finds no project references
