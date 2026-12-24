# Spec Delta

## ADDED Requirements

### Requirement: Automatic freshness detection for external store updates

The HTTP server MUST detect when the configured vector store has been updated by an external process (such as a CLI ingest running while the server is active) and reload its in-memory search state without requiring a process restart. Subsequent ask, search, and info requests SHALL observe the updated chunks and indices.

#### Scenario: CLI ingest while server is running
- **WHEN** a server has loaded the store and a separate process synchronizes it with changed, added, or removed chunks
- **THEN** the next ask, search, and info requests use the synchronized store without restarting the server

#### Scenario: Unchanged store is not reloaded
- **WHEN** a request arrives and the on-disk store has not changed since the server last loaded it
- **THEN** the server reuses its current in-memory state without reloading the store

#### Scenario: Store update is detected across all store-reading endpoints
- **WHEN** the store changes externally and the next request is `/ask`, `/search`, or `/info`
- **THEN** that endpoint uses the updated store, and a subsequent `/ingest` request does not start from the stale snapshot

### Requirement: Atomic store publication with version marker

Store persistence MUST write each store file atomically and publish a version marker only after all store data files are in place. Freshness detection MUST be based on that marker, so a server never reloads a partially written store. Existing stores without a marker MUST still load at startup.

#### Scenario: Interrupted ingest does not expose partial store
- **WHEN** an external ingest is still writing store files and the marker has not been updated yet
- **THEN** the server continues serving its previous snapshot

#### Scenario: Marker update makes complete snapshot visible
- **WHEN** all store data files have been atomically replaced and the marker is updated
- **THEN** a subsequent request triggers a reload of the complete new snapshot

#### Scenario: Legacy store without marker loads normally
- **WHEN** the server starts against a store written before the marker existed
- **THEN** it loads the store successfully and detects a later publish that writes the marker

### Requirement: Safe snapshot swap during reload

Reloading MUST prepare a complete new search state and answer backend before making them visible to requests. Requests already in flight SHALL finish against the snapshot they started with, and subsequent requests MUST use the new snapshot. A failed reload MUST keep the previous snapshot active and be logged.

#### Scenario: In-flight request keeps its snapshot
- **WHEN** a request is processing while the store changes and a reload completes
- **THEN** the in-flight request finishes with the snapshot it started on and the next request uses the reloaded snapshot

#### Scenario: Backend uses reloaded searcher
- **WHEN** the server reloads the store under either the engine or agent backend
- **THEN** subsequent answers and searches run against the reloaded chunks and indices

#### Scenario: Failed reload preserves service
- **WHEN** the marker changes but loading the new store fails
- **THEN** the error is logged, the previous snapshot remains usable, and a later request retries the reload
