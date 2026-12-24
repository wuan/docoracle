# Design

## Context

See `proposal.md` for motivation. `HybridSearcher` fuses `SemanticIndex` and `BM25Index` results with RRF. The semantic path receives an embedding computed by the caller (`QAEngine` or `QAAgent`/`RetrievalTool`), while the BM25 path uses the shared German tokenizer (`lowercase → split → stopword filter → length filter → Snowball stem`). Store files need no schema change for these fixes.

## Goals / Non-Goals

**Goals:**
- Consistent German stopword handling across inflected surface forms.
- Useful lexical matching for compound queries in BM25-only mode without adding noise to hybrid retrieval.
- Stable semantic retrieval across equivalent German question phrasings.
- No configuration, store format, or dependency changes.

**Non-Goals:**
- Re-embedding existing chunks or changing the embedding model.
- General German compound splitting with a dictionary.
- Adding stopword or language configuration UI.

## Decisions

- **Filter stopwords both before and after stemming, and extend the list.**
  Snowball German maps `unsere` to `uns`, but stopword filtering happened only on the original token. Filtering the stemmed token as well catches inflected forms whose stem is a stopword; adding `unsere`-family forms and `seit` also covers the no-stemming configuration.
  Alternative: stem the stopword list and compare stems only. Rejected because it changes the documented tokenizer pipeline more broadly and still needs inflected surface coverage when stemming is disabled.

- **Expand compound query tokens only on the BM25-only path.**
  A query token absent from the vocabulary is matched against corpus tokens when their shared prefix/suffix is at least 4 characters and covers at least half of the shorter token. Expansion is disabled during hybrid fusion because fuzzy matches like `Apfelbäume` → `Bratapfel`, `Granatapfel`, or `Apfelauer` can otherwise outvote semantic results and crowd out relevant chunks. The vocabulary is rebuilt from the persisted tokenized corpus on load, so no file format change is needed.
  Alternatives: index-time compound expansion (same ambiguity, larger index) or enabling expansion in hybrid (observed ranking noise in this corpus). Rejected.

- **Prepare semantic queries with content words only.**
  `prepare_query_for_embedding()` uses the BM25 stopword/length settings to strip question words and inflected function words while preserving surface content terms (not stems), falling back to the raw query when no content words remain. Applied in both `QAEngine` and `QAAgent` retrieval paths so behavior is backend-consistent.
  Alternative: keep embedding raw questions. Rejected because the same topic ranked differently enough to lose the relevant chunk under context truncation.

- **Isolate HTTP tests from local store data.**
  The server test fixture points `vector_store.path` at a temporary directory so freshness detection cannot reload a developer's local `./data/vectorstore`.

## Risks / Trade-offs

- Stopword list is German-specific with limited English coverage → existing list already targets German docs; fallback leaves queries usable, and stemming still runs.
- Compound expansion can match semantically different compounds in BM25-only mode → kept out of hybrid fusion, where semantic ranking resolves ambiguity.
- Existing stores keep previously indexed stopword tokens → harmless on the query side because queries no longer produce those tokens; an optional re-ingest cleans the corpus.
- Embedding only content words could lose intent for questions whose meaning depends on a question word → retrieval is topic-oriented and the fallback preserves raw text when no content words remain.

## Migration Plan

None required. Deploy code and tests; optionally re-ingest to rebuild the tokenized BM25 corpus with the updated stopword filter. Rollback is a normal code revert; store format is unchanged.
