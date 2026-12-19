# Proposal

## Why

Re-ingesting documentation currently re-embeds every chunk on every run and appends the result to the existing store with fresh random chunk IDs. This wastes embedding API calls on unchanged content and duplicates chunks, vectors, and BM25 entries in the store.

## What Changes

- Assign deterministic location-based `chunk_id`s instead of random UUIDs so chunks can be matched across ingests.
- Add an embedding cache sidecar (`embedding_cache.pkl`) next to the vector store, keyed by embedding model and chunk text hash, so unchanged chunks reuse their existing vectors without an embedding API call.
- Reconciling ingest becomes an idempotent sync: unchanged chunks are kept, changed chunks are replaced, new chunks are added, and chunks missing from loaded components are removed.
- Build fresh FAISS and BM25 indices from the reconciled chunk set instead of appending, and skip embedding and store writes when nothing changed.
- Limit deletions to components actually loaded in the current run; components not present locally are left intact.
- **BREAKING**: CLI `ingest` and `POST /ingest` change from append-to-existing behavior to sync behavior; `--force` / `force` re-embeds by ignoring the cache. Existing stores require a one-time full re-embed on first sync because old chunk IDs are UUIDs and no embedding cache exists yet.

## Capabilities

### New Capabilities

- `incremental-ingest`: deterministic chunk identity, embedding vector caching, and idempotent store synchronization with scoped deletion.

### Modified Capabilities

- `hybrid-retrieval`: on-disk persistence now includes the embedding cache sidecar alongside the existing store files, and ingested chunks use deterministic IDs.

## Impact

- `src/docoracle/core/chunker.py`: deterministic chunk ID generation.
- `src/docoracle/core/` (new embedding cache module): cache sidecar load/save and hash-keyed lookup.
- `src/docoracle/core/hybrid_searcher.py`, `semantic_index.py`, `bm25_index.py`: rebuild/replace support for synced chunk sets.
- `src/docoracle/cli.py`, `src/docoracle/server/main.py`: sync semantics, cache-aware embedding, force behavior.
- `docs/concepts.md` and tests covering chunk identity, cache reuse, reconciliation, scoped deletion, and server/CLI ingest behavior.
