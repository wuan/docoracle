# Spec Delta

## MODIFIED Requirements

### Requirement: On-disk persistence

The system MUST persist four files under the configured store directory: `chunks.pkl` (canonical chunks), `index.faiss` (semantic vectors), `bm25.pkl` (lexical index), and `embedding_cache.pkl` (cached chunk embeddings). Each file MUST be owned by exactly one component: the canonical searcher owns chunks, the semantic index owns vectors, the lexical index owns lexical data, and the embedding cache owns cached vectors.

#### Scenario: Save writes all three files
- **WHEN** HybridSearcher.save() is called after ingestion
- **THEN** all three files exist and contain data sufficient to restore the system state

#### Scenario: Load reads all three files
- **WHEN** the system starts and the store directory contains all three files
- **THEN** the chunks, semantic index, and BM25 index are restored and queryable

#### Scenario: Missing file produces a clear error
- **WHEN** the store directory contains only some of the three files (e.g., `index.faiss` and `chunks.pkl` but no `bm25.pkl`)
- **THEN** the system raises an error identifying which expected file is missing

#### Scenario: Save writes embedding cache file
- **WHEN** ingestion synchronizes the store after chunks have been embedded
- **THEN** `embedding_cache.pkl` exists in the store directory and contains the cached chunk embeddings

#### Scenario: Load restores embedding cache
- **WHEN** the system starts and the store directory contains `embedding_cache.pkl`
- **THEN** the cached embeddings are restored and reusable by later ingestion

#### Scenario: Missing embedding cache is treated as empty
- **WHEN** an existing store has chunks and indices but no `embedding_cache.pkl`
- **THEN** the store loads normally and the next ingestion treats every chunk as a cache miss
