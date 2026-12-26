"""Loader and validator for the MCP routing evaluation dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from docoracle.backends.mcp import MCPRoutingCatalog, MCPServerMetadata, MCPToolMetadata

VALID_CATEGORIES = ("single_match", "multi_match", "docs_or_config", "uncertain", "adversarial")
NEGATIVE_CATEGORIES = frozenset({"docs_or_config", "uncertain", "adversarial"})
POSITIVE_CATEGORIES = frozenset({"single_match", "multi_match"})
DEFAULT_CASES_PATH = Path(__file__).with_name("cases.yaml")


@dataclass(frozen=True)
class EvalCase:
    """One curated routing evaluation case."""

    id: str
    question: str
    catalog_name: str
    category: str
    expected_server_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvalDataset:
    """Validated fixture catalogs and evaluation cases."""

    catalogs: dict[str, MCPRoutingCatalog]
    cases: tuple[EvalCase, ...]


def _mapping(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(value).__name__}")
    return cast(dict[str, object], value)


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list, got {type(value).__name__}")
    return cast(list[object], value)


def _non_empty_str(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string")
    return value


def _optional_str(value: object, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{where}: expected a string or null, got {type(value).__name__}")
    return value


def _parse_tool(raw: object, where: str) -> MCPToolMetadata:
    item = _mapping(raw, where)
    name = _non_empty_str(item.get("name"), f"{where}.name")
    return MCPToolMetadata(
        name=name,
        title=_optional_str(item.get("title"), f"{where}.title"),
        description=_optional_str(item.get("description"), f"{where}.description"),
    )


def _parse_server(raw: object, where: str) -> MCPServerMetadata:
    item = _mapping(raw, where)
    name = _non_empty_str(item.get("name"), f"{where}.name")
    raw_tools = item.get("tools", [])
    tools = tuple(
        _parse_tool(tool, f"{where}.tools[{index}]")
        for index, tool in enumerate(_list(raw_tools, f"{where}.tools"))
    )
    return MCPServerMetadata(
        name=name,
        server_name=_optional_str(item.get("server_name"), f"{where}.server_name"),
        server_title=_optional_str(item.get("server_title"), f"{where}.server_title"),
        server_version=_optional_str(item.get("server_version"), f"{where}.server_version"),
        instructions=_optional_str(item.get("instructions"), f"{where}.instructions"),
        tools=tools,
    )


def _parse_catalog(raw: object, where: str) -> MCPRoutingCatalog:
    catalog = _mapping(raw, where)
    raw_servers = _list(catalog.get("servers"), f"{where}.servers")
    if not raw_servers:
        raise ValueError(f"{where}.servers: expected at least one server")
    servers = tuple(
        _parse_server(server, f"{where}.servers[{index}]")
        for index, server in enumerate(raw_servers)
    )
    seen: set[str] = set()
    for server in servers:
        if server.name in seen:
            raise ValueError(f"{where}: duplicate server id {server.name!r}")
        seen.add(server.name)
    return MCPRoutingCatalog(servers=servers)


def _parse_expected_ids(raw: object, where: str) -> tuple[str, ...]:
    raw_ids = _list(raw, where)
    ids: list[str] = []
    seen: set[str] = set()
    for index, value in enumerate(raw_ids):
        server_id = _non_empty_str(value, f"{where}[{index}]")
        if server_id in seen:
            raise ValueError(f"{where}: duplicate expected server id {server_id!r}")
        seen.add(server_id)
        ids.append(server_id)
    return tuple(ids)


def _parse_case(
    raw: object,
    where: str,
    catalogs: dict[str, MCPRoutingCatalog],
) -> EvalCase:
    item = _mapping(raw, where)
    case_id = _non_empty_str(item.get("id"), f"{where}.id")
    where = f"{where} ({case_id})"
    question = _non_empty_str(item.get("question"), f"{where}.question")
    catalog_name = _non_empty_str(item.get("catalog"), f"{where}.catalog")
    catalog = catalogs.get(catalog_name)
    if catalog is None:
        known = ", ".join(sorted(catalogs))
        raise ValueError(f"{where}.catalog: unknown catalog {catalog_name!r} (known: {known})")
    category = _non_empty_str(item.get("category"), f"{where}.category")
    if category not in VALID_CATEGORIES:
        valid = ", ".join(VALID_CATEGORIES)
        raise ValueError(f"{where}.category: unknown category {category!r} (valid: {valid})")
    if "expected_server_ids" not in item:
        raise ValueError(f"{where}.expected_server_ids: missing required field")
    expected = _parse_expected_ids(item["expected_server_ids"], f"{where}.expected_server_ids")
    known_ids = catalog.ids()
    missing = [server_id for server_id in expected if server_id not in known_ids]
    if missing:
        raise ValueError(
            f"{where}.expected_server_ids: ids {missing} not present in catalog {catalog_name!r}"
        )
    if category in NEGATIVE_CATEGORIES and expected:
        raise ValueError(
            f"{where}.expected_server_ids: negative category {category!r} must be empty"
        )
    if category in POSITIVE_CATEGORIES and not expected:
        raise ValueError(
            f"{where}.expected_server_ids: positive category {category!r} must not be empty"
        )
    return EvalCase(
        id=case_id,
        question=question,
        catalog_name=catalog_name,
        category=category,
        expected_server_ids=expected,
    )


def load_dataset(path: str | Path = DEFAULT_CASES_PATH) -> EvalDataset:
    """Load and validate the eval dataset, raising ValueError on malformed data."""
    source = Path(path)
    try:
        raw_text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{source}: cannot read eval dataset: {exc}") from exc
    try:
        loaded: object = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML: {exc}") from exc
    root = _mapping(loaded, f"{source}")
    raw_catalogs = _mapping(root.get("catalogs"), f"{source}.catalogs")
    if not raw_catalogs:
        raise ValueError(f"{source}.catalogs: expected at least one catalog")
    catalogs: dict[str, MCPRoutingCatalog] = {}
    for raw_name, raw_catalog in raw_catalogs.items():
        catalog_name = _non_empty_str(raw_name, f"{source}.catalogs key")
        catalogs[catalog_name] = _parse_catalog(
            raw_catalog,
            f"{source}.catalogs.{catalog_name}",
        )
    raw_cases = _list(root.get("cases"), f"{source}.cases")
    if not raw_cases:
        raise ValueError(f"{source}.cases: expected at least one case")
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        case = _parse_case(raw_case, f"{source}.cases[{index}]", catalogs)
        if case.id in seen_ids:
            raise ValueError(f"{source}.cases[{index}]: duplicate case id {case.id!r}")
        seen_ids.add(case.id)
        cases.append(case)
    categories = {case.category for case in cases}
    missing_categories = [category for category in VALID_CATEGORIES if category not in categories]
    if missing_categories:
        raise ValueError(f"{source}.cases: missing required categories {missing_categories}")
    return EvalDataset(catalogs=catalogs, cases=tuple(cases))
