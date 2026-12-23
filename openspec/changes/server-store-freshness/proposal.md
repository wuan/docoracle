# Proposal

## Why

A running DocOracle server loads the hybrid store once and keeps that in-memory snapshot forever. When documentation is re-ingested out of process (for example `update.sh` running `docoracle ingest` while `docoracle serve` is running), answers, search results, and `/info` keep using stale data until the server process is restarted. Re-ingestion is incremental and safe to run while serving, so the server should pick up the synchronized store on its own.

## What Changes

- The server detects when the on-disk store has been replaced by another process and reloads its in-memory search state automatically, without a restart.
- Store persistence publishes a complete snapshot safely: data files are replaced atomically and a final marker identifies the published version, so a live server never loads a half-written store.
- The answer backend is rebound to the freshly loaded searcher as part of the swap; in-flight requests finish on their original snapshot and later requests use the new one.
- A failed reload logs the error, keeps serving the previous snapshot, and retries on later requests.
- Store reloading is limited to the vector store data; configuration files and already-open browser tabs (module dropdown / chunk count) are not refreshed.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `incremental-ingest`: Adds a requirement that the HTTP server automatically detects and applies store updates written by external processes, including the atomic publication and failure-handling contract.

## Impact

- `src/docoracle/core/hybrid_searcher.py` (and index persistence helpers) for atomic saves and store version marker.
- `src/docoracle/server/main.py` for freshness detection, snapshot swap, backend rebinding, and failure handling.
- Tests for store persistence and server reload behavior.
- No new dependencies; no API contract changes.
