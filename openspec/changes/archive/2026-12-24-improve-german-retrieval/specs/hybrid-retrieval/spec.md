# Spec Delta

## MODIFIED Requirements

### Requirement: BM25 tokenization with German stemming

The `BM25Index` MUST tokenize text by: (1) lowercasing, (2) splitting on word boundaries via `\w+`, (3) removing tokens shorter than `min_token_length` (default 2) and tokens present in a German stopword list, (4) applying Snowball German stemming via `PyStemmer`, and (5) filtering stopwords again after stemming so inflected forms whose stem is a stopword (e.g. `unsere` → `uns`) are removed. The tokenizer MUST be applied identically at ingest time and at query time.

#### Scenario: German inflected forms within the same paradigm collapse to the same stem
- **WHEN** the tokenizer processes "Beispiel", "Beispiele", and "Beispielen" (or equivalently "Konfiguration" / "Konfigurationen")
- **THEN** all three produce the same stem token, allowing BM25 to match across singular and plural forms

#### Scenario: Stopwords are removed
- **WHEN** the tokenizer processes "Das ist ein Beispiel"
- **THEN** the token list is `["beispiel"]` after stopword removal and stemming

#### Scenario: Inflected stopwords are removed after stemming
- **WHEN** the tokenizer processes "Wo sind unsere Apfelbäume?" or "Seit wann haben wir unsere Apfelbäume?"
- **THEN** the token list is `["apfelbaum"]` and contains no `uns` or `seit` token

#### Scenario: Minimum token length is enforced
- **WHEN** `min_token_length` is `3` and the tokenizer processes "ab cdef ghi"
- **THEN** the token list is `["cdef", "ghi"]` after the length filter (and any stemming)

#### Scenario: Tokenization is consistent across ingest and query
- **WHEN** a chunk is ingested containing "konfigurierten" and a query is run for "konfigurieren"
- **THEN** both produce the same stem token, allowing BM25 to match them

## ADDED Requirements

### Requirement: Compound-aware BM25 query expansion

The BM25 lexical path SHALL match German compound query tokens against corpus sub-compounds when the exact query token is absent from the index vocabulary. Expansion MUST apply only to query tokens without exact matches and MUST be disabled during hybrid fusion so fuzzy lexical matches cannot displace semantic results.

#### Scenario: BM25-only search matches a query compound to a sub-compound
- **WHEN** BM25-only search runs for "Welche Apfelbäume haben wir?" against a corpus containing "Winterapfel" and "Herbstapfel"
- **THEN** the chunk containing the sub-compounds is returned as a positive-scoring BM25 result

#### Scenario: Exact lexical matches are not expanded
- **WHEN** a query token already exists in the index vocabulary
- **THEN** BM25 scores it using exact token matching without adding compound variants

#### Scenario: Hybrid fusion excludes fuzzy compound expansion
- **WHEN** hybrid retrieval runs for a compound query with no exact BM25 token match
- **THEN** BM25 contributes no fuzzy compound-expansion matches to the fused result list

#### Scenario: Compound expansion survives store reload
- **WHEN** a saved BM25 index is loaded and queried in BM25-only mode with a compound token absent from the vocabulary
- **THEN** compound expansion still finds matching sub-compound chunks

### Requirement: Content-focused semantic query embedding

Before embedding a query for semantic or hybrid retrieval, the system SHALL remove German stopwords and question/function words while preserving content words, so equivalent question phrasings produce the same embedding query. If no content words remain, the original query MUST be embedded unchanged.

#### Scenario: Equivalent question phrasings use the same embedding query
- **WHEN** "Wo sind unsere Apfelbäume?", "Seit wann haben wir unsere Apfelbäume?", and "Welche Apfelbäume haben wir?" are prepared for embedding
- **THEN** each produces `"apfelbäume"`

#### Scenario: Stopword-only queries fall back to the original text
- **WHEN** a query contains only stopwords and function words
- **THEN** the original query text is embedded unchanged

#### Scenario: Server and agent retrieval share the same embedding preparation
- **WHEN** a question is answered through either the deterministic engine or the tool-using agent in hybrid or semantic mode
- **THEN** both backends embed the stopword-filtered content query rather than the raw question
