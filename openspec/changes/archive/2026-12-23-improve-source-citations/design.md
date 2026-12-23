# Design

## Context

See `proposal.md` for the motivation. Today `Chunk` has two human/site-facing
helpers, `breadcrumb` (component title, module, document title, section titles)
and `site_url(antora_site.url)`, while `get_link()` returns the internal
`module:pages:page#section` ID. The engine embeds that internal ID in
`[Source N: ...]` context markers; the agent retrieval tool returns it as
`link`; `AnswerResponse.citations` gives the same internal format as its example;
and the web UI renders model citations as plain `<span class="citation-chip">`
chips. `build_answer_result` already puts `link`, `url`, and `breadcrumb` on
`chunk_details`, which `server/main.py` forwards as `source_details`.

## Goals / Non-Goals

**Goals:**
- Derive a compact citation label (`IT > Medien #fotografie`) from chunk metadata.
- Give the model human labels as the citation vocabulary, not internal IDs.
- Resolve returned citation strings back to retrieved sources and their published
  URLs, additively and without breaking unknown/legacy citation strings.
- Render resolved citations as clickable anchors in the web UI with the compact label.

**Non-Goals:**
- Changing CLI output, `/search` response shape, `sources` list semantics, or the
  web UI source-list no-URL fallback.
- Resolving citations into arbitrary external URLs outside `Chunk.site_url`.
- Enforcing that model citations are non-empty or strictly valid.

## Decisions

### 1. Add `Chunk.citation_label` as a separate property

Reuse the existing breadcrumb conventions (component title with identifier
fallback, omit `ROOT` and duplicate component labels) but emit only
`<component label> > <module>` plus ` #<section_id>` when a section exists.
`breadcrumb` cannot be reused directly because it includes document/section
titles and is used for chunk text prefixes; changing it would alter ingested
chunk text and break existing expectations.

Using `section_id` (not `section_title`) keeps the label stable and aligned with
the anchor that `site_url()` appends. The separator is exactly ` #` so a chunk
with component title `IT`, module `Medien`, section ID `fotografie` becomes
`IT > Medien #fotografie`.

### 2. Change the model-facing citation vocabulary

- `QAEngine._build_context` emits `[Source N: <citation_label>]`.
- `QAAgent`'s retrieval tool returns the compact label as its citation reference
  instead of the internal `link` (internal `ScoredChunk` metadata is unchanged).
- `AnswerResponse.citations` description/example is updated to the compact label
  format.

This ensures citations in model prose and in the structured `citations` field
both use human wording. The alternative (display-only transformation) was
rejected because the model would still echo internal IDs in the answer text.

### 3. Server-side additive citation resolution

Keep `citations: list[str]` as the raw model output for API compatibility and add
an additive, aligned `citation_details` list to the detailed result and
`AskResponse` (for example `citation`, `label`, `link`, `url`, with `label`/`url`
absent when unresolved). `build_answer_result` builds lookup maps from the
deduplicated results: `citation_label -> chunk detail` and `link -> chunk detail`.
Each citation is trimmed and matched against the label map first, then the legacy
internal-link map; duplicates resolve to the same source URL. Unknown citations
stay unresolved rather than failing the request or being dropped.

Resolution in the shared result builder keeps both answer backends consistent and
makes the behavior testable without a browser. The UI only maps/renders the
already-resolved entries; resolving exclusively in JavaScript was rejected
because it would leave API callers with unresolved citations and duplicate the
matching logic.

### 4. UI renders resolved citation chips as links

`renderResultMeta` iterates `citation_details` (falling back to raw `citations`
when the field is absent) and renders:
- resolved with `url`: `<a href="..." target="_blank" rel="noopener noreferrer">label</a>`
- resolved without `url`: plain `<span>` with `label`
- unresolved: plain `<span>` with the original citation text

URLs and labels go through the existing `escapeHtml` helper. `.citation-chip`
styles apply to both spans and anchors so layout stays unchanged.

## Risks / Trade-offs

- **Model paraphrases or hallucinates a citation** -> Exact label/legacy-link
  matching leaves it unresolved and it renders as plain text; no broken link is
  fabricated.
- **Legacy stores lack `component_title` in chunk metadata** -> The label falls
  back to the component identifier (`it` instead of `IT`); a re-ingest restores
  the display title. No on-disk migration is added.
- **Duplicate labels across chunks in the same section** -> All resolve to the
  same page/section URL, which is the intended target.
- **`citations` API field still contains model strings** -> Consumers relying on
  the old field are unaffected; new clickable behavior is opt-in via
  `citation_details`.

## Migration Plan

No data migration or config change is required; `antora_site.url` continues to
drive whether citations are clickable. Deploy and run tests; consumers should
re-ingest only if they need `component_title` labels on older chunks.

## Open Questions

None.
