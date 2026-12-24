# Tasks

## 1. German BM25 Stopwords and Compound Matching

- [x] 1.1 Add missing inflected/function stopwords and re-filter stopwords after stemming in `BM25Index`; verify tokenizer tests cover `unsere` and `seit`.
- [x] 1.2 Implement BM25 compound query expansion for tokens absent from the index vocabulary and rebuild vocabulary on load; verify tokenizer and persistence round-trip tests pass.
- [x] 1.3 Disable compound expansion during hybrid fusion; verify hybrid test confirms stopword-only and fuzzy compound matches do not pollute fused results.

## 2. Content-Focused Semantic Query Embedding

- [x] 2.1 Add `content_terms` and `prepare_query_for_embedding` helpers; verify all three apple question phrasings normalize to `apfelbäume`.
- [x] 2.2 Apply embedding query preparation in both `QAEngine` and `QAAgent` retrieval paths; verify backend/agent tests pass.

## 3. Test Isolation and Verification

- [x] 3.1 Isolate `tests/test_server.py` fixture from local `./data/vectorstore`; verify `tests/test_server.py` passes with a local store present.
- [x] 3.2 Run the full test suite and verify all tests pass (`374 passed`).
