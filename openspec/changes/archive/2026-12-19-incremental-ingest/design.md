# Design

## Context

See `proposal.md` for motivation and `specs/` for behavior. Today `Chunker._create_chunk` assigns `uuid4()` IDs, `HybridSearcher.add_chunks` appends to chunks, vectors, and BM25 state, and both `cli.py` and `server/main.py` embed every chunk on every ingest. BM25 already rebuilds its whole `BM25Okapi` object on each `add()`; semantic vectors live positionally in FAISS, so there is no direct hash lookup for existing vectors.

## Goals / Non-Goals

**Goals:**
- Stable chunk identity across runs and idempotent synchronization of the store.
- Cache-backed embedding reuse keyed by model and exact chunk text.
- Correct removal of changed/deleted chunks without duplicating index entries.
- One shared ingestion path so CLI and HTTP behave identically.

**Non-Goals:**
- Migrating embeddings out of existing FAISS stores (one-time re-embed is accepted).
- Incremental document loading or partial-file parsing; documentation is still loaded and chunked in full each run.
- In-place mutation of FAISS/BM25 during sync; indices are rebuilt from the reconciled set.
- Pruning cache entries for deleted chunks.

## Decisions

### 1. Deterministic location-based chunk IDs

`chunk_id` is a SHA-256 hex digest of a stable source-location tuple: `component`, `version`, `module`, `page_id`, section identity (`section_path`/`section_id`), and `chunk_index` within the section. It excludes `source_file` because that depends on the local checkout path. Both `_create_chunk` and `chunk_text` use the same helper. During chunking, duplicate generated IDs within one run raise an error rather than silently collapsing chunks.

Alternative considered: content-addressed chunk IDs. Rejected because identical passages in different pages would collide, and a chunk moving to another location would become a delete/add with unclear provenance.

### 2. Two hashes: content hash for embeddings, location ID for identity

The embedding cache key is `sha256(embedding_model + "\0" + chunk.text)`. It uses the exact text sent to the embedding model (including the breadcrumb), so any change that alters the embedded input misses correctly. `chunk_id` remains location-based. The two are independent: a moved chunk with unchanged text can reuse its cached vector, while a metadata-only change keeps the same `chunk_id`, reuses the vector, and still updates the stored chunk.

### 3. Embedding cache sidecar

New cache module owns `embedding_cache.pkl` in the store directory next to `index.faiss`:

```python
{"entries": {cache_key: [float, ...]}}
```

Pickle matches the existing store files and is simple at this scale. The key embeds the model name, so switching models naturally misses; vector length is also validated against the expected/current dimension before reuse. Cache entries for chunks later deleted are retained (disk cost accepted; allows reuse if content returns). During an ingest, misses are deduplicated by key before batching to the embedding service. Cache writes are independent of store writes and may safely contain entries not currently indexed.

### 4. Reconcile and rebuild, rather than delete in place

Ingest computes current chunks, then reconciles against stored chunks by `chunk_id`: same ID and equal chunk → keep; same ID with different content or metadata → replace; new ID → add; stored ID absent within deletion scope → remove. Unloaded components are carried over unchanged.

The reconciled chunk list then drives a fresh semantic index and BM25 index, which are saved together. This avoids implementing FAISS `remove_ids` (especially for `IndexIVFFlat`) and BM25 removal, and BM25 already rebuilds on every add. At this project's scale, rebuilding indices is cheap relative to embedding calls. If reconciliation reports no additions, changes, or deletions, embedding requests and store writes are skipped (embedding cache hits alone are not sufficient reason to rewrite when chunks changed; vector reuse still applies then).

The ingestion orchestration lives in a shared core helper used by both CLI and server, rather than duplicating reconcile/cache logic in each interface.

### 5. Scope deletions to loaded components

The loader can skip playbook components missing locally. Before reconciling, capture the set of components actually loaded for this run (extend loader tracking so single-component mode also exposes its loaded component). Only stored chunks whose component is in that set are eligible for deletion; all other stored chunks are carried into the reconciled set. If loading fails or yields no loaded components, ingestion errors instead of deleting stored content.

### 6. Synchronizing interfaces and force semantics

CLI `ingest` and `POST /ingest` both run the shared sync. The existing-store confirmation prompt and the server's `409` conflict are removed: normal ingest synchronizes. `--force`/`force` still names the explicit "bypass cache, re-embed everything" operation. After server sync, the global in-memory searcher is replaced (or updated to the reconciled state) so subsequent queries see the change immediately.

### 7. Legacy migration: one-time full re-embed

Existing stores contain UUID chunk IDs and no cache. On first sync after upgrade, deterministic IDs do not match old IDs, so old chunks in loaded components are removed and all current chunks are embedded once, creating `embedding_cache.pkl`. Existing stores without the cache still load and serve queries normally; only the next ingest pays the one-time cost. No FAISS vector reconstruction/migration code is added.

## Risks / Trade-offs

- **Wrong deletion scope could drop indexed content** → derive scope strictly from successfully loaded components; retain unloaded components; fail without destructive changes when no component loaded.
- **Natural-key collision for two chunks in one document** → detect duplicate generated IDs during chunking and raise instead of silently overwriting.
- **Model/vector incompatibility** → cache key includes model name; validate vector dimension on reuse.
- **Cache grows without bound** → acceptable for now; retain deleted entries intentionally; pruning can be added later.
- **Full index rebuild cost at larger scale** → acceptable at current corpus size; if stores grow substantially, in-place delete/rebuild strategies can be revisited.
- **Crash between embedding and saving** → cache may miss embeddings from an interrupted run; next run retries. Saving cache independently before/after store write is safe because extra cache entries are harmless.
- **Duplicate texts** → deduplicated by cache key within a run so only one API request is made; both chunks receive the vector.

## Migration Plan

1. Deploy code; no config changes required.
2. Run `docoracle ingest` (or `POST /ingest`) once: loaded components are re-embedded in full, a fresh store and `embedding_cache.pkl` are written.
3. Subsequent ingests reuse cached vectors and only embed misses; no-change runs neither embed nor rewrite.
4. Rollback: existing `Chunk` schema is unchanged, so older code can still read `chunks.pkl`/`index.faiss`/`bm25.pkl` and ignores `embedding_cache.pkl`. Old append-based ingest should not be mixed with the new store without a fresh re-ingest.
