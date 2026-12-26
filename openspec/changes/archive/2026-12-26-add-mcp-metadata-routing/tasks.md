# Tasks

## 1. MCP metadata catalog

- [x] 1.1 Add routing catalog data structures and a startup snapshot builder from connected toolsets (configured name, server info, instructions, model-visible tool name/title/description), verified by unit tests covering enabled and disabled servers and hidden tools
- [x] 1.2 Populate the catalog after the MCP manager connects in the HTTP server and CLI startup paths, verified by startup tests asserting enabled servers are catalogued and disabled servers are not

## 2. Metadata classifier

- [x] 2.1 Implement the structured routing classifier over the catalog with the strict selection rubric (action/live data only, documentation/concepts/configuration excluded, uncertain -> none), verified by unit tests for clear single/multi matches and documentation-topic fallback
- [x] 2.2 Validate classifier output against catalog ids, record classifier model usage with its own phase, and treat unknown ids as no selection, verified by unit tests for unknown ids and usage recording
- [x] 2.3 Handle classifier errors, timeouts, and malformed output as fail-closed no-selection and log the decision or fallback reason, verified by unit tests for each failure path and log output

## 3. Per-run tool selection

- [x] 3.1 Stop mounting MCP toolsets on the agent constructor and pass only the selected toolsets into each run while keeping built-ins always mounted, verified by tests that selected servers expose tools and unselected servers do not
- [x] 3.2 Append `MCP_TOOLS_INSTRUCTION` only when a run has mounted MCP toolsets and keep base instructions equal to `prompts.system` otherwise, verified by instruction tests for matched and fallback runs
- [x] 3.3 Confirm long-lived MCP connections are still opened once at startup/shutdown and not per request, verified by existing and updated lifecycle/factory tests

## 4. Integration and documentation

- [x] 4.1 Add end-to-end agent tests for clear single match, multiple matches, documentation question fallback, and classifier failure fallback, verified by the new tests passing
- [x] 4.2 Update configuration comments and README MCP/agent documentation to describe metadata-based routing and document-search fallback, verified by checking the documented behavior matches the implementation
- [x] 4.3 Run the full test suite and linters and verify all checks pass

## Workflow follow-up

- Archive the change after implementation and review are complete.
