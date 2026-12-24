# Tasks

## 1. Atomic store publication and version marker

- [x] 1.1 Add an atomic-write helper for store files and use it in `HybridSearcher.save()`, `SemanticIndex.save()`, and `BM25Index.save()`; verify every data file is replaced via temp file + `os.replace` and that failures clean up temp files.
- [x] 1.2 Write a store version marker (`store_version.json` with a fresh generation ID) as the last step of `HybridSearcher.save()`; verify the marker is absent/unchanged if a save fails before completion, and that an unchanged legacy store still loads normally.
- [x] 1.3 Add persistence tests covering marker creation, legacy store load without marker, reload of a newly published store, and no leftover temp files; verify existing persistence/incremental-ingest tests still pass.
- [x] 1.4 Update the on-disk state documentation (README and `docs/concepts.md`) to describe atomic publication and the marker file; verify the documented file list matches the implementation.

## 2. Server freshness detection and snapshot swap

- [x] 2.1 Introduce a server state snapshot holding searcher, backend, and loaded marker ID, with an async-locked freshness check that loads a changed store in a worker thread and rebuilds the backend via `create_answer_backend`; verify unchanged marker reuses the current state.
- [x] 2.2 Route `/ask`, `/search`, `/info`, and `/ingest` through the snapshot so each request uses one consistent searcher/backend pair, and update the snapshot marker ID after a successful HTTP ingest; verify existing server tests and ingest-live-state test still pass.
- [x] 2.3 Implement failure handling: marker read/load failure logs the error, keeps the previous snapshot, and retries on a later request; verify with a server test using a corrupt/missing changed store.
- [x] 2.4 Add server tests for external store updates reflected in subsequent `/ask`, `/search`, and `/info` responses, in-flight request snapshot isolation, and both `engine` and `agent` backends using the reloaded searcher.
- [x] 2.5 Document automatic store reload behavior and its scope (store data only, not config or open browser tabs) in README/`docs/concepts.md`; verify docs match the implemented behavior.

## 3. Integration verification

- [x] 3.1 Run an end-to-end check that starts a server on a store, re-ingests changed documentation from a separate CLI process, and confirms the next `/search` and `/info` requests see the new chunks without restarting; verify no partial-store errors.
- [x] 3.2 Run the full quality gate (`pytest`, `ruff check src/ tests/`, `basedpyright src/`, and `openspec validate server-store-freshness --strict`); verify all checks pass.

## Workflow follow-up

- Archive the change after implementation is reviewed and verified.
