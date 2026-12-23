# source-citations Specification

## Purpose

Makes source citations human-readable and clickable by deriving compact labels
from Antora metadata and resolving model-returned citations to published page URLs.

## Requirements

### Requirement: Compact human-readable citation label

The system SHALL provide each chunk with a compact citation label built from the
component title (falling back to the component identifier), the module (omitting
`ROOT`), the document title when present, and, when present, the section anchor
` #<section_id>`, joined with ` > `. The module is omitted when it duplicates
the component label, and consecutive duplicates are collapsed.

#### Scenario: Component title module document and section
- **WHEN** a chunk has component title `IT`, module `Medien`, document title `Technik im Wohnzimmer`, and section ID `technik-wohnzimmer`
- **THEN** its citation label is `IT > Medien > Technik im Wohnzimmer #technik-wohnzimmer`

#### Scenario: Chunk without a document title or section
- **WHEN** a chunk has component title `IT`, module `Medien`, no document title, and no section ID
- **THEN** its citation label is `IT > Medien`

#### Scenario: ROOT module is omitted
- **WHEN** a chunk has module `ROOT` and section ID `fotografie`
- **THEN** the module segment is omitted and the label is `<component label> #fotografie`

#### Scenario: Component identifier fallback
- **WHEN** a chunk has no component title and component identifier `docs` with module `ROOT`
- **THEN** its citation label is `docs`

### Requirement: Model-facing citations use compact labels

The system SHALL present retrieved source markers and retrieval tool results to the
model using the compact citation label instead of the internal page ID, and SHALL
instruct the model to return citations in the compact label format.

#### Scenario: Engine context marker uses label
- **WHEN** the engine builds context for a retrieved chunk
- **THEN** the `[Source N: ...]` marker contains the compact citation label and not the internal page ID

#### Scenario: Agent retrieval results use label
- **WHEN** the agent retrieval tool returns a chunk to the model
- **THEN** the returned citation reference is the compact citation label rather than the internal page ID

#### Scenario: Citation output guidance uses label example
- **WHEN** a structured answer response schema is requested from the model
- **THEN** the citations field example uses the compact label format

### Requirement: Citation resolution to retrieved sources

The system SHALL resolve each model-returned citation to a retrieved source by
matching the citation against the source's compact citation label or its internal
link. Resolved citations SHALL expose the compact label and, when available, the
published site URL. Unresolved citations MUST be preserved without error.

#### Scenario: Resolve by compact label
- **WHEN** the model returns citation `IT > Medien #fotografie` matching a retrieved source
- **THEN** the citation resolves to that source with its compact label and site URL

#### Scenario: Resolve by legacy internal link
- **WHEN** the model returns citation `Medien:pages:index#fotografie` matching a retrieved source
- **THEN** the citation resolves to the same source and compact label

#### Scenario: Unresolved citation is preserved
- **WHEN** the model returns a citation that matches no retrieved source
- **THEN** the citation is preserved for display without a link and without failing the request

#### Scenario: Site URL unavailable
- **WHEN** no published site URL is configured or the page path cannot be derived
- **THEN** the resolved citation has no URL

### Requirement: Clickable citation rendering in the web UI

The web UI SHALL render citation chips using the compact label and SHALL render a
resolved citation with a published site URL as a clickable link to that URL.
Citations without a URL MUST render as plain label text; unresolved citations MUST
remain plain text.

#### Scenario: Resolved citation with URL
- **WHEN** a response contains a resolved citation with label and site URL
- **THEN** the UI renders an anchor linking to the URL with the compact label as its text

#### Scenario: Resolved citation without URL
- **WHEN** a response contains a resolved citation with no site URL
- **THEN** the UI renders the compact label as plain text without an internal page ID

#### Scenario: Unresolved citation
- **WHEN** a response contains a citation with no matching source
- **THEN** the UI renders the citation text as a non-link chip
