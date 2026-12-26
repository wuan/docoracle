# Design

## Context

See proposal.md. The existing `components` command resolves `antora_root` from config and clones/updates playbook sources, but its callback discards the failed-repository list returned by `_clone_component_repositories`. `ingest` is already config-driven and records request history/tracing. `update.sh` simply chains the two commands with `uv run` and a hardcoded root.

## Goals / Non-Goals

**Goals:**
- Compose the existing component sync and ingest behavior under one installed CLI subcommand.
- Surface component sync failures through the process exit status while keeping incremental ingest useful.

**Non-Goals:**
- Starting, stopping, or restarting the server process.
- Changing standalone `components` or `ingest` command behavior.
- Adding new clone options or a separate root flag beyond the existing config.

## Decisions

- **Reuse existing command logic instead of shelling out to `docoracle`.** The `update` callback has the loaded context and config; invoking the existing Click callbacks with explicit parameters avoids `uv run` and subprocess overhead. Alternative: `subprocess.run(["docoracle", ...])`, rejected because it depends on PATH resolution and loses shared error handling.
- **Extract a shared component-sync helper returning failed repository names.** `components` and `update` share playbook resolution and cloning, while only `update` inspects failures to set the exit status. Alternative: change `components` to exit non-zero on failure, rejected as an unrequested behavior change to an existing command.
- **Ingest runs before exiting non-zero.** Matches the decision to refresh available documentation even when one repository fails; `update` tracks failure and calls `ctx.exit(1)` after ingest returns. Alternative: stop before ingest, rejected because partial syncs still yield useful updated docs.
- **Update has no extra flags.** It uses `sources.antora_root` from config for both steps, matching the installed service configuration. Alternative: expose `--antora-root`/`--https`, omitted until needed.
- **Delete `update.sh` and update README.** One supported refresh path, no drift between script and CLI.

## Risks / Trade-offs

- A failed clone in `update` produces a non-zero exit even if all available docs refreshed; callers that treat non-zero as total failure should inspect output. Acceptable for scheduled runs to surface issues.
- Extracting the sync helper touches `components`; keep its output and exit semantics identical to avoid regressions.
- `ctx.invoke(ingest, ...)` reuses the parent Click context; tracing resources registered by ingest close when the nested invocation ends. Ensure all ingest parameters are passed explicitly. If nested invocation proves awkward in tests, fall back to a shared helper function for ingest invoked by both commands.
