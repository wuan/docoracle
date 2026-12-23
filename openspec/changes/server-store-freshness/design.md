# Design

## Context

See `proposal.md` for motivation and `specs/incremental-ingest/spec.md` for the behavioral contract.

Today `src/docoracle/server/main.py` keeps module-level globals `_searcher`, `_backend`, `_llm_client`, `_config`, and `_mcp_manager`. `get_searcher()` builds and loads `HybridSearcher` once; `QAEngine` and `QAAgent` both retain a direct reference to that searcher. Store files (`chunks.pkl`, `index.faiss`, `_id_map.pkl`, `bm25.pkl`, `embedding_cache.pkl`) are written directly by `HybridSearcher.save()`, `SemanticIndex.save()`, and `BM25Index.save()` while an external CLI ingest may be running concurrently with server requests. Uvicorn's `--reload` watches Python files only.

## Goals / Non-Goals

**Goals:**
- Server requests observe store updates written by other processes without a restart.
- Reloads never expose partially written stores, never mix chunks and indices from different generations, and never take down a healthy server.
- Publication is cheap for the writer and freshness checking is cheap per request.

**Non-Goals:**
- Reloading `config.yaml`, secrets, prompt settings, or MCP server definitions.
- Refreshing already-open browser tabs' module dropdown or chunk count.
- Cross-process write locking between multiple concurrent ingesters.
- Watching arbitrary user documentation files; only the published vector store matters.

## Decisions

### Marker-based freshness with generator ID

Each store publish writes a marker file (for example `store_version.json`) containing a new random generation ID after all data files are atomically replaced. The server records the generation ID it loaded. On a request it reads the marker; if the ID differs from the loaded one, it reloads.

Alternatives considered:
- **Per-file mtimes/sizes**: detects writes but not whether a multi-file publish finished; partial publishes would trigger reload of a mixed store.
- **Directory watcher**: proactive, but adds a background lifecycle and still needs a "publish complete" signal to avoid partial reads; per-request marker read is simpler and deterministic.
- **Explicit notify endpoint/signal**: requires updating `update.sh` and misses manual CLI ingests or store copies.

Legacy stores without a marker still load at startup (loaded marker = absent). Their next publish under the new code writes a marker, which differs from "absent" and triggers reload. A store served by new code running alongside an old CLI without the marker feature will not auto-reload; both sides are expected to be upgraded together.

### Atomic store publication

Introduce a shared atomic-write helper (temp file in the store directory + `os.replace`) used for `chunks.pkl`, `bm25.pkl`, `_id_map.pkl`, and the FAISS index (FAISS writes to a temp path, then replace). `HybridSearcher.save()` replaces every data file first and writes the marker last. `embedding_cache.pkl` is already written atomically before `store.save()` in the ingestion flow. Failed writes clean up temp files and never update the marker.

Thus a request arriving mid-ingest sees the old generation ID and keeps its current snapshot; once the marker flips, all referenced files are complete.

### Snapshot object and async reload

Replace the independent server globals used for retrieval with one immutable request-facing state snapshot holding `(searcher, backend, marker_id)`. Handlers fetch the snapshot once at request start so an in-flight ask/search keeps using its original searcher/backend while a reload completes; later requests get the new snapshot.

Freshness check runs at the start of `/ask`, `/search`, `/info`, and `/ingest` (the HTTP ingest must not synchronize on top of a stale in-memory snapshot). Checking the marker is a cheap synchronous read. If changed, a reload is performed under an async lock (single reload at a time), loading the new `HybridSearcher` in a worker thread (`asyncio.to_thread`) so pickle/FAISS loading does not block the event loop. The new backend is created through `create_answer_backend(new_searcher, llm_client, config, toolsets=_current_mcp_toolsets())`, reusing the existing LLM client, config, and live MCP toolsets. Then the snapshot reference is swapped atomically.

After a successful `POST /ingest`, the handler updates the active snapshot's marker ID to the marker written by that save, since the in-memory searcher is already the live synchronized state; this avoids a redundant reload on the next request.

Alternative considered: rebinding `searcher` on existing backend instances. Rejected because both backends also pass the searcher into helper tools (`QAAgent.retrieval_tool`), so rebinding would need backend-specific hooks and is easy to miss; constructing a backend is cheap and keeps one binding path.

### Failure handling

If reading the marker or loading the new store fails (corrupt pickle, incompatible schema, missing files, exception), log the error and keep the current snapshot. Do not record the failed marker ID as loaded, so a subsequent request retries the reload. This favors availability and keeps the last known-good snapshot serving.

### Compatibility with existing server seams

Keep `get_searcher()` / `get_backend()` usable as thin accessors over the current snapshot and preserve enough module state for existing tests' monkeypatching, or update the affected server tests alongside the new state holder. The implementation should keep server tests deterministic by allowing explicit marker/state injection without starting real threads.

## Risks / Trade-offs

- **Reload latency paid by the detecting request** → load occurs in a worker thread with an async lock; only the first request after an update waits for it.
- **Concurrent writers (CLI ingest + HTTP `/ingest`)** → atomic files + marker-last prevent partial reads, but interleaved writers can still overwrite each other's final store; cross-process write locking remains out of scope.
- **Marker disappears or becomes unreadable** → treat as failed check, log, keep serving previous snapshot, retry later.
- **Old writer without marker** → not detected until an upgraded ingest publishes a marker; acceptable given both are part of the same install.
- **Backend rebuild resets transient backend state** (for example a retrieval mode previously set by `/search`) → new backend reads defaults from config, which matches restart behavior.

## Migration Plan

No data migration. Upgrade server and CLI together; existing stores load normally. The marker file is additive and ignored by older readers, so rollback is safe. Next ingest (CLI or HTTP) publishes the marker.
