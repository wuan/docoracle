# Proposal

## Why

German questions about the same topic retrieve inconsistently depending on phrasing. Inflected function words such as `unsere` and `seit` were not filtered consistently before spelling correction/stemming, producing high-scoring BM25 matches on unrelated chunks whose token `uns` came from `unsere`. In addition, semantic retrieval embedded full question sentences, so `"Wo sind unsere Apfelbäume?"`, `"Seit wann haben wir unsere Apfelbäume?"`, and `"Welche Apfelbäume haben wir?"` ranked the relevant `Pflanzgeschichte` chunk very differently and could lose it to context truncation.

## What Changes

- Filter stopwords consistently after German stemming and add missing inflected/function words (`unsere`, `seit`, etc.) so BM25 no longer votes for unrelated chunks via stopword stems.
- Add compound-aware query expansion to the BM25-only lexical path so a compound query like `Apfelbäume` can match document sub-compounds such as `Winterapfel` and `Herbstapfel`. Keep hybrid fusion on exact lexical matches so fuzzy compound matches cannot displace semantic results.
- Strip German stopwords and question/function words before embedding semantic retrieval queries, with the original query as fallback when nothing remains.
- Isolate server HTTP tests from any local `./data/vectorstore` so test results do not depend on developer-local ingested data.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `hybrid-retrieval`: Updates BM25 tokenization/stopword behavior, adds compound-aware BM25 query expansion, and adds content-focused semantic query preparation.

## Impact

- `src/docoracle/core/bm25_index.py`
- `src/docoracle/core/hybrid_searcher.py`
- `src/docoracle/backends/engine.py`
- `src/docoracle/backends/agent.py`
- Retrieval and persistence tests, plus `tests/test_server.py` fixture isolation
- No config/API schema changes, no new dependencies, and no mandatory store migration.
