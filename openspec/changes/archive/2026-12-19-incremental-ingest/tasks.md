# Tasks

## 1. Deterministic chunk identity

- [x] 1.1 Add a helper that derives `chunk_id` from SHA-256 of the stable location tuple (`component`, `version`, `module`, `page_id`, section path/id, chunk index) and use it in both `_create_chunk` and `chunk_text`; verify with `test_chunker.py` tests that re-chunking is stable, editing body keeps the ID, and moving changes it.
- [x] 1.2 Detect duplicate generated chunk IDs within one document/ingestion and raise a clear error; verify with a test that two colliding chunks fail instead of silently collapsing.
- [x] 1.3 Track successfully loaded component identifiers consistently for both single-component and playbook loader modes (and expose them for sync scoping); verify with `test_loader.py` coverage for both modes.

## 2. Embedding cache sidecar

- [x] 2.1 Add an embedding cache module owning `embedding_cache.pkl` with SHA-256(model + `\0` + text) keys, lookup/insert, save/load, and dimension validation; verify unit tests cover hit/miss, model change misses, dimension mismatch rejection, and missing-file-as-empty load.
- [x] 2.2 Add cache-aware embedding orchestration that deduplicates misses within a run, embeds only misses, reuses hits, and supports force bypass; verify tests assert embedding call counts and returned vectors in all three cases.
- [x] 2.3 Ensure cache persistence is safe when the cache is written independently of store files and verify a test that an existing store without `embedding_cache.pkl` loads and triggers cache-miss behavior on next sync.

## 3. Store synchronization

- [x] 3.1 Update `HybridSearcher` (and any index helpers) to build fresh semantic and BM25 indices from a reconciled chunk set and persist them, while preserving existing load/persistence behavior; verify with persistence/search tests that all indices contain exactly the supplied chunks.
- [x] 3.2 Implement chunk reconciliation by deterministic ID (keep unchanged, replace changed including metadata-only changes, add new, delete removed) with deletion scoped to loaded components; verify tests cover unchanged, changed, added, deleted, missing-local-component retention, and deleted-page pruning.
- [x] 3.3 Add the unchanged fast path: when reconciled chunks are identical to stored chunks and all vectors are cached, make no embedding calls and do not rewrite store files; verify with tests asserting zero embedding calls and unchanged mtimes/contents.
- [x] 3.4 Add a shared ingestion orchestration helper used by CLI and server that loads documents, chunks, syncs, embeds misses, rebuilds indices, and saves cache/store; verify with unit/integration tests using synthetic documents and a fake embedding client.

## 4. CLI, server, and docs

- [x] 4.1 Change CLI `ingest` to synchronize the existing store (no append confirmation), make `--force` bypass the cache, and print summary counts for added/changed/removed/embedded; verify with CLI tests covering re-ingest idempotency and forced re-embed.
- [x] 4.2 Change `POST /ingest` to synchronize without a 409 conflict, respect `force=true`, and replace/update the server's in-memory searcher immediately after sync; verify with `test_server.py` tests for successful re-ingest and immediate visibility of added/changed/deleted chunks.
- [x] 4.3 Update `docs/concepts.md` on-disk state to document `embedding_cache.pkl` and incremental sync/force behavior; verify documented file list matches `HybridSearcher`/cache persistence files.

## 5. Integration verification

- [x] 5.1 Run the full test suite (`pytest`) and verify all tests pass, including new incremental ingest scenarios.
- [x] 5.2 Run `ruff check .` and `basedpyright` and verify no new lint or type errors.
- [x] 5.3 Verify end-to-end with synthetic fixtures: first ingest embeds all; unchanged re-ingest makes zero embedding calls and leaves counts stable; edit/add/delete docs updates chunks, FAISS, BM25, and cache correctly.
- [x] 5.4 Verify legacy-store behavior with a fixture store containing UUID chunk IDs and no cache: first sync re-embeds once and writes `embedding_cache.pkl`, and subsequent sync is cache-hit-only.
