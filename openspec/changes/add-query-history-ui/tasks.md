# Tasks

## 1. Request store read API

- [x] 1.1 Add a read-only list method to `RequestStore` supporting `kind`, `source`, `status`, text substring search (`q`), `limit`, and `offset`, returning newest-first items and the matching total without creating the database; verify with unit tests covering filtering, ordering, pagination/total, and missing-file behavior
- [x] 1.2 Ensure JSON columns (`usage_json`, `details_json`) are parsed defensively and malformed values fall back to empty defaults; verify with a test inspecting returned item shape and null `cost_usd` preservation

## 2. History HTTP endpoint

- [x] 2.1 Add `GET /history` to the server with filter validation (422 for invalid `kind`/`source`/`status`), `limit` default 50 and cap 200, non-negative `offset`, and `{"items": [...], "total": n}` response; verify with endpoint tests for listing, filters, pagination, invalid values, and missing database not creating the file
- [x] 2.2 Verify history items exclude generated answers, reasoning, citations, and chunk text; verify via a test asserting the response only contains stored request-log fields

## 3. Web UI history browser

- [x] 3.1 Replace the localStorage `Recent Questions` card with a `History` view that loads `/history`, shows timestamp, kind, source, status, request text, duration, and usage/cost (including `unknown` for null cost), and hides gracefully when empty or on fetch error; verify by checking the served UI and manual run against a populated request log
- [x] 3.2 Add kind filter buttons, debounced text search, "Load more" offset pagination, and expandable row details (backend, model, mode, tool calls, details, error); verify manually in the browser against rows of each kind
- [x] 3.3 Wire re-run behavior: clicking an `ask` row prefills and submits the question, while clicking a `search` row only prefills the input; remove all `qaHistory` localStorage reads/writes; verify with a UI/JS test or manual browser check that no localStorage history is written

## 4. Documentation and integration checks

- [x] 4.1 Document `GET /history` and the web UI history browser in `README.md`; verify the documented endpoint matches the implemented behavior
- [x] 4.2 Run the full test suite and `openspec validate add-query-history-ui --strict`; verify all tests and validation pass
