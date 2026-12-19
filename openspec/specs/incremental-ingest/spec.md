# incremental-ingest Specification

## Purpose

Keeps re-ingestion incremental and idempotent by assigning stable chunk identities, reusing embeddings for unchanged chunk text, and synchronizing the stored chunks and indices with current documentation.

## Requirements

### Requirement: Deterministic chunk identity

Every chunk MUST receive a deterministic identifier derived from its source location — component, version, module, page identifier, section path/identifier, and chunk index within the section — and MUST NOT depend on the local filesystem path or a random UUID.

#### Scenario: Re-chunking an unchanged document yields the same identifiers
- **WHEN** the same document is loaded and chunked twice with unchanged content
- **THEN** every resulting chunk has the same identifier in both runs

#### Scenario: Editing a chunk body keeps its identity
- **WHEN** a section's chunk body changes but its location and chunk index are unchanged
- **THEN** the chunk keeps the same identifier so synchronization recognizes it as changed rather than new

#### Scenario: Moving a chunk changes its identity
- **WHEN** a chunk moves to a different page, section, or chunk index
- **THEN** it receives an identifier different from its previous location

### Requirement: Embedding cache sidecar

The system MUST maintain an embedding cache stored next to the vector indices in the store directory, keyed by the embedding model name and a cryptographic hash of the exact text embedded. A cache hit MUST reuse the stored vector without calling the embedding service; only cache misses MUST be embedded, and duplicate misses within one ingestion MUST be embedded once.

#### Scenario: Unchanged text reuses its cached vector
- **WHEN** a chunk's exact embedded text and embedding model match an existing cache entry
- **THEN** the old vector is reused and no embedding request is made for that chunk

#### Scenario: Changed text misses the cache
- **WHEN** a chunk's embedded text differs from every cached entry for the current model
- **THEN** that chunk is sent to the embedding service and the returned vector is stored in the cache

#### Scenario: Different embedding models do not share entries
- **WHEN** the configured embedding model changes between ingests
- **THEN** old model entries are not used as hits and the chunks are re-embedded for the new model

#### Scenario: Duplicate texts in one run are embedded once
- **WHEN** two new chunks in the same ingestion have identical embedded text
- **THEN** the embedding service is called once for that text and both chunks use the resulting vector

#### Scenario: Cached vectors match the current model dimension
- **WHEN** a cached vector's dimension does not match the vector returned for the current embedding model
- **THEN** that entry is treated as unusable rather than inserted into the semantic index

### Requirement: Cache-aware ingestion

Ingestion MUST compute the required vectors from the cache plus embeddings for misses only. When all chunks hit the cache, no embedding requests are made and the store is not rewritten if the reconciled chunks are unchanged. Forcing ingestion MUST ignore existing cache entries and re-embed all current chunks.

#### Scenario: Fully cached ingestion makes no embedding calls
- **WHEN** every current chunk matches a cache entry and the reconciled store is unchanged
- **THEN** no embedding request is made and the store files are not rewritten

#### Scenario: Partially cached ingestion embeds only misses
- **WHEN** some current chunks hit the cache and others miss
- **THEN** only the missing texts are sent to the embedding service

#### Scenario: Forced ingestion bypasses the cache
- **WHEN** ingestion is forced
- **THEN** all current chunks are re-embedded regardless of existing cache entries and the cache is updated with the new vectors

### Requirement: Idempotent store synchronization

Ingestion MUST reconcile the current chunks with the stored chunks by deterministic identifier instead of appending: unchanged chunks are kept, changed chunks replace their previous version, new chunks are added, and removed chunks are deleted. The semantic and lexical indices MUST represent exactly the reconciled chunk set, with no duplicate entries for unchanged chunks.

#### Scenario: Re-ingesting unchanged documentation does not duplicate chunks
- **WHEN** ingestion runs twice over identical documentation
- **THEN** chunk count, semantic vector count, and lexical index count are unchanged after the second run

#### Scenario: A changed chunk replaces its old version
- **WHEN** a chunk at an existing location has different text or metadata
- **THEN** the stored chunk and its vector and lexical entry are replaced, not appended

#### Scenario: A deleted chunk is removed from all indices
- **WHEN** a previously indexed chunk no longer appears in the current documentation
- **THEN** it is absent from stored chunks, semantic search, and lexical search after ingestion

#### Scenario: A new chunk is added to all indices
- **WHEN** the current documentation contains a chunk that was not in the store
- **THEN** the chunk and its vector and lexical entry are added and searchable after ingestion

### Requirement: Scoped deletion for partially loaded documentation sets

Deletion MUST be limited to components actually loaded during the current ingestion. Chunks belonging to components that were not loaded in the current run MUST remain in the store.

#### Scenario: Component not present locally is retained
- **WHEN** a multi-component playbook references a component that is missing locally during ingestion
- **THEN** that component's existing chunks remain in the store while loaded components are reconciled

#### Scenario: Deleted page in a loaded component is pruned
- **WHEN** a component is loaded successfully and one of its previously ingested pages is no longer present
- **THEN** that page's chunks are removed from the store

### Requirement: Synchronizing ingest interfaces

The CLI ingest command and the HTTP ingest endpoint MUST synchronize the existing store with the current documentation. The HTTP endpoint MUST accept ingestion when a store already exists without requiring a force flag, and the server's in-memory search state MUST reflect the synchronized store after ingestion. A force option MUST still be available to bypass the embedding cache.

#### Scenario: CLI re-ingest updates an existing store
- **WHEN** the CLI ingest command is run against an existing store without force
- **THEN** the store is synchronized and unchanged chunks are not embedded again

#### Scenario: HTTP re-ingest synchronizes without rejection
- **WHEN** `POST /ingest` is called while the store already contains chunks
- **THEN** the request succeeds and synchronizes the store instead of returning a conflict error

#### Scenario: Server uses updated state immediately
- **WHEN** `POST /ingest` synchronizes the store with added, changed, or deleted chunks
- **THEN** subsequent search and ask requests through the same server observe the synchronized chunks

#### Scenario: Force option bypasses cache through either interface
- **WHEN** the CLI ingest command is invoked with `--force` or `POST /ingest` is invoked with `force=true`
- **THEN** all current chunks are re-embedded and the synchronized store is written
