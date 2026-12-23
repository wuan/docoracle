# Proposal

## Why

Answers in the web UI surface model-returned citations as raw Antora page IDs
such as `Medien:pages:index#fotografie`. That format omits the component title
(`IT`), includes internal path segments (`pages`), and is not clickable, so
readers cannot easily tell where a claim came from or open the source.

## What Changes

- Add a compact human-readable citation label for chunks:
  `component_title > module #section_id` (for example
  `IT > Medien #fotografie`), following the existing breadcrumb rules for
  component fallback and `ROOT` module omission, with the section anchor
  appended only when a section exists.
- Expose citation labels to the model: engine source markers and agent
  retrieval results use the human label, and `AnswerResponse.citations`
  guidance requests labels instead of internal page IDs.
- Resolve citation strings back to retrieved source details by matching either
  the human label or the legacy raw link; unresolved citations remain plain
  text.
- Render resolved citations in the web UI as clickable links to the published
  Antora site (`Chunk.site_url(antora_site.url)`), showing the compact label as
  the link text. When no site URL can be derived, render the label as plain
  text rather than an internal identifier.
- Out of scope: CLI `--show-sources`/`search` presentation, the `/search`
  response shape, and the source-list fallback behavior when no site URL is
  configured.

## Capabilities

### New Capabilities

- `source-citations`: human-readable citation labels, model-facing citation
  guidance, citation-to-source resolution, and clickable citation rendering in
  the web UI.

### Modified Capabilities

<!-- None: retrieval, ingestion, request usage, and backend selection behavior are unchanged. -->

## Impact

- `src/docoracle/core/models.py`: add the chunk citation label.
- `src/docoracle/backends/engine.py`, `src/docoracle/backends/agent.py`:
  surface human labels in model context and retrieval tool output.
- `src/docoracle/core/llm_outputs.py`: update `AnswerResponse.citations`
  guidance/example.
- `src/docoracle/backends/protocol.py`, `src/docoracle/server/main.py`: expose
  citation label details alongside source details for resolution.
- `src/docoracle/server/static/ui.html`: render resolved citation chips as
  links with compact labels.
- Tests: model label generation/fallbacks, prompt/tool citation format,
  citation resolution, and web UI/server response coverage.
