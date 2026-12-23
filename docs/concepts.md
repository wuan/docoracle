# Concepts

A mental model of the DocOracle system: what it stores, how a question becomes
an answer, and how a browser session puts those pieces together.

## Overview

DocOracle answers natural-language questions about an Antora/AsciiDoc
documentation set. It does this in two phases:

1. **Ingest** (offline): read the documentation, split it into chunks, embed the
   chunks, and persist both a semantic index and a lexical (BM25) index.
2. **Query** (online): retrieve the chunks most relevant to a question and ask a
   language model to answer using only those chunks.

Nothing is generated from the model's own knowledge: answers are grounded in
retrieved documentation, and every answer can point back to its sources.

## Core concepts

- **Document** — one loaded Antora page, with its component/module metadata.
- **Chunk** — a passage of a document, sized in tokens, that is the unit of both
  storage and retrieval. A chunk carries its Antora metadata (component, module,
  version, page id, section id/title) so it can be linked back to the source.
- **Index** — a searchable store over chunks. There are two:
  - **Semantic index** (FAISS): compares the meaning of the question and the
    chunk via embedding vectors.
  - **BM25 index**: compares the words of the question and the chunk, with
    German stemming and stopword removal tuned for this corpus.
- **Scored chunk** — a retrieved chunk plus a score and **provenance**: which
  retriever(s) found it and at what rank (for example
  `{"semantic": 1, "bm25": 4}`). Provenance is shown to users but never sent to
  the model.
- **Retrieval mode** — how the two indices are used:
  - `hybrid` (default): query both, then fuse their rankings with Reciprocal
    Rank Fusion (RRF). Robust when either wording or meaning matches.
  - `semantic`: embeddings only. Good for paraphrases.
  - `bm25`: lexical only. Good for exact terms, identifiers, and rare tokens.

### Why fusion (RRF)

Semantic and BM25 scores are not comparable, so hybrid mode does not add them.
Instead each retriever produces a ranked list, and Reciprocal Rank Fusion scores
each chunk by `1 / (rrf_k + rank)` summed across retrievers. This rewards chunks
that both retrievers agree on without needing score normalization.

### On-disk state

Six files under `./data/vectorstore/` make up the store:

```
chunks.pkl            # canonical chunk list
index.faiss           # semantic vectors
_id_map.pkl           # FAISS position -> chunk ID sidecar
bm25.pkl              # tokenized corpus + BM25 parameters
embedding_cache.pkl   # cached chunk embeddings (keyed by model + text hash)
store_version.json    # generation ID of the last completed publication
```

Data files are replaced atomically via a temporary file in the same directory
and `os.replace`. `HybridSearcher.save()` writes `store_version.json` with a
fresh random generation ID as the final step, after all data files are in
place. A failed save cleans up its temp files and never advances the marker, so
a concurrent reader never loads a partially written store. Legacy stores
without a marker still load normally; their next ingest publishes one.

Chunk IDs are deterministic digests of each chunk's source location (component,
version, module, page, section, and chunk index), so re-ingesting can match
chunks across runs. Ingestion is an idempotent **sync** rather than an append:
unchanged chunks are kept, changed chunks are replaced, new chunks are added,
and chunks removed from loaded components are deleted (components missing
locally are retained). The semantic and lexical indices are rebuilt from the
reconciled chunk set.

Embeddings are cached in `embedding_cache.pkl` keyed by the embedding model
name and a SHA-256 hash of the exact embedded text. Unchanged chunks reuse
their cached vectors instead of calling the embedding service; when nothing
changed and all vectors are cached, ingestion neither embeds nor rewrites the
store. `docoracle ingest --force` and `POST /ingest` with `force=true` bypass
the cache and re-embed every current chunk. A missing `embedding_cache.pkl` is
treated as empty, so legacy stores (with UUID chunk IDs and no cache) load
normally and pay a one-time full re-embed on their next sync. Both interfaces
synchronize existing stores directly; there is no append confirmation or
`409` conflict.

Re-ingesting after a format change is required; there is no automatic migration
from the legacy `metadata.pkl` layout.

### Live server reload

A running HTTP server keeps one immutable snapshot of the loaded searcher and
its answer backend. At the start of each `/ask`, `/search`, `/info`, and
`/ingest` request it reads `store_version.json`; if the generation ID differs
from the loaded one, the new store is loaded in a worker thread and the answer
backend is rebuilt against the new searcher before the snapshot is swapped
atomically. Requests already in flight finish on their original snapshot and
later requests use the new one. Checking an unchanged marker reuses the
existing state without reloading.

A failed marker read or store load is logged while the previous snapshot keeps
serving; the next request retries. A successful HTTP `/ingest` records the
marker it just wrote so the next request does not redundantly reload. Reload
scope is vector-store data only: `config.yaml`, secrets, prompt settings, MCP
server definitions, and already-open browser tabs (module dropdown and chunk
count) are not refreshed.

## Answer generation

Retrieval is the same regardless of how the answer is produced. Two interchangeable
**answer backends** consume the retrieved chunks:

- **Engine** (`QAEngine`): a fixed retrieve-then-answer pipeline. Deterministic,
  the default.
- **Agent** (`QAAgent`): a pydantic-ai agent that decides for itself whether to
  call a retrieval tool before producing a structured answer. Its retrieved
  chunks are collected per run and reported with the same result shape.

Both backends return the same detailed result: the answer, model confidence and
citations, resolved citation details, the reasoning (if any), the sources,
per-chunk details with provenance, the retrieved count, and the retrieval mode
used. Which one runs is a
configuration choice (`docoracle.backend`, default `engine`); callers (CLI and web) do
not change. Both generate their answer through pydantic-ai's native structured
output, so the response is validated against the answer schema at the provider
boundary.

### Source citations

The model cites sources using compact labels such as
`IT > Medien > Technik im Wohnzimmer #technik-wohnzimmer`, built from the
component display title (falling back to the identifier), the module (omitted
for `ROOT` or a duplicate of the component label), the document title when
present, and the section ID when present. The engine's
`[Source N: ...]` markers and the agent retrieval tool both use this label
instead of the internal `module:pages:page#section` link. The detailed result
adds a `citation_details` list aligned with `citations`, resolving each returned
citation by compact label first and legacy internal link second. Unresolved
citations are preserved as plain entries without a label or URL.

## The browser session workflow

The web UI (`src/docoracle/server/static/ui.html`, served at `/ui`) is a single page. A
typical session proceeds like this:

1. **Load.** The page opens and calls `GET /info`. The response reports the
   indexed chunk count and the modules grouped by component, which populate the
   module dropdown and the status line. Previously asked questions are restored
   from the browser's `localStorage` (`qaHistory`), so history is per-browser and
   survives reloads.

2. **Compose a question.** The user types a question, optionally picks a module
   filter and the number of chunks to retrieve (`k`), then submits. Enter submits;
   Shift+Enter inserts a newline.

3. **Ask.** The page issues `POST /ask` with `{question, module, k,
   show_sources: true}`. The server resolves the configured answer backend and
   runs the retrieval-plus-generation pipeline. While waiting, a loading state is
   shown.

4. **Answer and confidence.** The response's `answer` is rendered as sanitized
   markdown. If the model returned a confidence value, it is shown as a coloured
   badge; model citations appear as chips. Resolved citations link to the
   published page with the compact label as their text when a site URL is
   available, render as plain label text when no URL can be derived, and
   unresolved citations stay plain text.

5. **Reasoning.** If the response includes `reasoning`, it is shown in a
   collapsible block; otherwise the block stays hidden.

6. **Sources.** The response's `source_details` are listed with their Antora
   component/module/section, a text preview, and provenance. If the site URL is
   configured, each source links to the published page; otherwise clicking copies
   the page identifier to the clipboard.

7. **History.** The question is prepended to the local history (capped at the 10
   most recent). Clicking a history entry re-runs it.

Errors (for example an unreachable API or an invalid retrieval mode) surface in
an inline error area; the page returns to an idle state when the request
finishes.

### Session at a glance

```
browser                         server
  |  GET /info            ----->  read indices, group modules by component
  |  <---- total_chunks, modules_by_component, retrieval_mode
  |
  |  POST /ask {question,module,k} ----> select backend, retrieve, generate
  |  <---- answer, confidence, citations, citation_details, reasoning,
  |        sources, source_details, retrieved_count, retrieval_mode
  |
  |  render + save question to localStorage
```

## CLI and HTTP are the same pipeline

The CLI (`docoracle ask`, `docoracle search`) and the HTTP API (`/ask`, `/search`) both go
through the same retrieval and answer backends. The CLI is a thin wrapper that
prints the same result fields; `--show-sources` and `--show-context` expose the
sources and per-chunk details that the browser UI renders. Behavior differences
between the interfaces are presentational, not architectural.
