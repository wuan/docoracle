# Tasks

## 1. Compact citation label

- [x] 1.1 Add `Chunk.citation_label` in `src/docoracle/core/models.py` following the breadcrumb conventions (component title with identifier fallback, omit `ROOT` and duplicate component label, append ` #<section_id>` when present), and add unit tests in `tests/test_models.py` for `IT > Medien #fotografie`, no-section, `ROOT` omission, and identifier fallback; verify with `pytest tests/test_models.py`.

## 2. Model-facing citation format

- [x] 2.1 Update `QAEngine._build_context` source markers to use `citation_label` and update `AnswerResponse.citations` guidance to the compact label example; add or adjust tests in `tests/test_prompt_provenance.py`, `tests/test_backends.py`, and `tests/test_structured_llm_client.py` asserting the marker contains `IT > Medien #fotografie` and not the internal page ID; verify with `pytest tests/test_prompt_provenance.py tests/test_backends.py tests/test_structured_llm_client.py`.
- [x] 2.2 Update `RetrievalTool.search` in `src/docoracle/backends/agent.py` to return the compact citation label as the model-visible citation reference instead of the internal link; add agent tests in `tests/test_agents.py` asserting the tool payload uses the label; verify with `pytest tests/test_agents.py`.

## 3. Citation resolution and API exposure

- [x] 3.1 Add citation resolution in `src/docoracle/backends/protocol.py` (`build_answer_result`) producing an additive `citation_details` list aligned with `citations`, matching trimmed citations by `citation_label` first and legacy internal `link` second, preserving unresolved citations with no label/url, and exposing `citation_label` on `chunk_details`; add tests in `tests/test_backends.py` covering label match, legacy-link match, unresolved citation, and missing site URL; verify with `pytest tests/test_backends.py`.
- [x] 3.2 Add the `citation_details` response model/field to `AskResponse` and `citation_label` to `SourceLink` in `src/docoracle/server/main.py`, wiring them from the backend result; add server response tests in `tests/test_server.py`; verify with `pytest tests/test_server.py`.

## 4. Web UI rendering and documentation

- [x] 4.1 Update the citation rendering in `src/docoracle/server/static/ui.html` (`renderResultMeta` and `.citation-chip` styles) to render `citation_details` as anchors to `url` with the compact label, plain label text when no URL exists, and plain citation text when unresolved, falling back to raw `citations` if details are absent; verify via `pytest tests/test_server.py` and a browser smoke check of `/ui` with and without `antora_site.url` configured.
- [x] 4.2 Update source-linking documentation in `README.md` and `docs/concepts.md` to describe the compact citation label and clickable citations; verify the examples match the implemented `IT > Medien #fotografie` behavior.

## 5. Integration checks

- [x] 5.1 Run the full test, lint, and type-check suite (`pytest`, `ruff check src/ tests/`, `basedpyright src/`) and verify all pass.

## Workflow follow-up

- Archive the change after implementation and review are complete.
