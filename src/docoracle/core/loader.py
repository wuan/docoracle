"""Antora-aware AsciiDoc loader.

Supports both single-component Antora sites and multi-component
sites defined by an Antora playbook (antora-playbook.yml).
"""

import re
from pathlib import Path
from typing import Any

import yaml

from .converter import convert_asciidoc_to_markdown
from .models import Document

ANTORA_CONFIG_FILE = "antora.yml"


def normalize_repository_url(url: str) -> str:
    """Normalize a Git repository URL so clone styles compare equal.

    Strips whitespace, trailing slashes, and a trailing ``.git`` suffix, then
    reduces both ``scheme://[user@]host/path`` and ``git@host:path`` forms to
    ``host/path``. The host is lowercased; the repository path is kept as-is.
    """
    value = url.strip().rstrip("/")
    if value.endswith(".git"):
        value = value[:-4]
    value = value.rstrip("/")

    if "://" in value:
        _scheme, rest = value.split("://", 1)
        if "/" in rest:
            netloc, path = rest.split("/", 1)
        else:
            netloc, path = rest, ""
        host = netloc.rsplit("@", 1)[-1]
    elif "@" in value and ":" in value:
        user_host, path = value.split(":", 1)
        host = user_host.rsplit("@", 1)[-1]
    elif "/" in value:
        host, path = value.split("/", 1)
    else:
        host, path = value, ""

    path = path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    host = host.lower()
    return f"{host}/{path}" if path else host


def _split_section_anchor(text: str) -> tuple[str, str | None]:
    """Split a trailing AsciiDoc ``[[anchor]]`` or ``[anchor]`` off a heading title."""
    stripped = text.rstrip(" \t")
    if match := re.search(r"\[\[([^\[\],]+)(?:,[^\[\]]*)?\]\]$", stripped):
        return stripped[: match.start()].rstrip(" \t"), match.group(1)
    if not stripped.endswith("]"):
        return stripped, None
    open_index = stripped.rfind("[")
    # Without a preceding space the bracket belongs to a macro (``link:url[text]``).
    if open_index < 1 or stripped[open_index - 1] not in " \t":
        return stripped, None
    anchor = stripped[open_index + 1 : -1]
    if not anchor or "]" in anchor or "\n" in anchor:
        return stripped, None
    return stripped[:open_index].rstrip(" \t"), anchor


def _verbatim_block_end(lines: list[str], start: int) -> int | None:
    """Return the closing line index if ``lines[start]`` opens a verbatim block.

    Heading-like lines inside these blocks are code, table, or comment text. An
    unclosed block returns ``None`` so it cannot hide the headings after it.
    """
    opening = lines[start].rstrip()
    if opening.startswith("```"):
        closing = "```"
    elif opening == "|===" or re.fullmatch(r"-{4,}|\.{4,}|\+{4,}|/{4,}", opening):
        closing = opening
    else:
        return None
    for index in range(start + 1, len(lines)):
        if lines[index].rstrip() == closing:
            return index
    return None


def _normalize_version(version: Any) -> str | None:
    """Convert an ``antora.yml`` version to the string Antora publishes.

    YAML parses unquoted versions such as ``2.0`` as numbers. Antora stringifies
    them in JavaScript, which drops a zero fraction (``2.0`` becomes ``2``), and
    site URLs must match.
    """
    if version is None:
        return None
    if isinstance(version, float) and version.is_integer():
        version = int(version)
    return str(version)


class AntoraLoader:
    """Loads AsciiDoc documents from Antora project structure.

    Supports:
    - Single component: antora.yml with modules/
    - Multi-component: antora-playbook.yml with content.sources
    - Mixed: playbook with some local, some remote sources
    """

    def __init__(
        self,
        antora_root: str = "./antora-docs",
        disabled_sources: list[str] | None = None,
    ):
        """
        Initialize loader.

        Args:
            antora_root: Path to Antora project root or playbook directory
            disabled_sources: Repository URLs of playbook sources to skip
        """
        self.antora_root = Path(antora_root)
        self.disabled_sources = list(disabled_sources or [])
        self.component_sources: list[dict[str, Any]] = []
        self.components_loaded: list[str] = []
        self.missing_sources: list[str] = []
        # ``(component, source file)`` of pages that exist but could not be loaded.
        self.failed_pages: list[tuple[str, str]] = []

    def load_component(self) -> list[Document]:
        """
        Load all documents from Antora components.

        Detects if antora_root contains a playbook and loads all
        components, or loads a single component if no playbook found.

        Returns:
            List of Document objects
        """
        self.components_loaded = []
        self.component_sources = []
        self.missing_sources = []
        self.failed_pages = []

        # Try to detect and parse playbook
        playbook_path = self._find_playbook()

        if playbook_path:
            # Multi-component site via playbook
            self._parse_playbook(playbook_path)
            return self._load_all_components()
        else:
            # Single component site
            return self._load_single_component()

    def _find_playbook(self) -> Path | None:
        """Find Antora playbook in the root directory."""
        # Check for common playbook filenames
        playbook_files = [
            "antora-playbook.yml",
            "antora-playbook.yaml",
            "playbook.yml",
            "playbook.yaml",
        ]

        for filename in playbook_files:
            path = self.antora_root / filename
            if path.exists():
                return path

        return None

    def _parse_playbook(self, playbook_path: Path):
        """Parse Antora playbook to extract content sources."""
        with open(playbook_path) as f:
            playbook: dict[str, Any] = yaml.safe_load(f) or {}

        # Extract content sources
        content: dict[str, Any] = playbook.get("content", {})
        sources: list[dict[str, Any]] = content.get("sources", [])

        if not sources:
            # Maybe it's a v1 playbook format
            sources = playbook.get("sources", [])

        disabled_urls = {normalize_repository_url(url) for url in self.disabled_sources}

        for source in sources:
            source_dict: dict[str, Any] = {
                "url": source.get("url", ""),
                "branches": source.get("branches", ["HEAD"]),
                "start_path": str(source.get("start_path") or ".").strip("/") or ".",
                "tags": source.get("tags", []),
            }

            # Extract component name from URL
            # URL formats: https://git.xxx/owner/repo or git@git.xxx:owner/repo
            component_name = self._extract_component_name(source_dict["url"])
            source_dict["name"] = component_name
            source_dict["disabled"] = normalize_repository_url(source_dict["url"]) in disabled_urls

            self.component_sources.append(source_dict)

    def _extract_component_name(self, url: str) -> str:
        """Extract component name from repository URL.

        Handles formats:
        - https://git.example.com/owner/repo
        - https://git.example.com/owner/repo.git
        - https://git.example.com/owner/repo/
        - git@git.example.com:owner/repo.git
        """
        url = url.strip()

        # Remove trailing slashes
        while url.endswith("/"):
            url = url[:-1]

        # Remove .git suffix
        if url.endswith(".git"):
            url = url[:-4]

        # Handle URLs with a scheme (e.g. https://, http://)
        if "://" in url:
            # Remove scheme
            clean_url = url.split("://", 1)[1]
            # Get path parts
            parts = clean_url.split("/")
            # Filter empty parts from trailing slashes
            parts = [p for p in parts if p]
            return parts[-1] if parts else "unknown"

        # Handle SSH URLs (git@host:owner/repo)
        if "@" in url:
            # Split host from path
            if ":" in url:
                _host_part, path_part = url.split(":", 1)
                # Get repo name from path
                parts = path_part.split("/")
                parts = [p for p in parts if p]
                return parts[-1] if parts else "unknown"
            return url.split("@")[-1]

        # Fallback for any other format
        parts = url.replace(".git", "").split("/")
        parts = [p for p in parts if p]
        return parts[-1] if parts else "unknown"

    def _load_all_components(self) -> list[Document]:
        """Load documents from all components in the playbook."""
        all_documents: list[Document] = []

        for source in self.component_sources:
            if source.get("disabled"):
                continue
            component_name = source["name"]
            possible_paths = self._possible_component_paths(component_name, source["start_path"])
            component_dir = self._locate_component_dir(component_name, possible_paths)

            if component_dir:
                all_documents.extend(self._load_component_from_dir(component_dir))
            else:
                self.missing_sources.append(component_name)
                print(
                    f"Warning: Component '{component_name}' not found locally. "
                    f"Expected at one of: {[str(p) for p in possible_paths]}"
                )

        return all_documents

    def _possible_component_paths(self, component_name: str, start_path: str = ".") -> list[Path]:
        """Return the candidate locations for a component's ``start_path`` directory."""
        checkouts = [
            self.antora_root / component_name,
            self.antora_root / "components" / component_name,
            self.antora_root.parent / component_name,
            self.antora_root.parent / "components" / component_name,
            self.antora_root.parent.parent / component_name,
            self.antora_root.parent.parent / "components" / component_name,
        ]
        return [checkout / start_path for checkout in checkouts]

    def _locate_component_dir(
        self,
        component_name: str,
        possible_paths: list[Path],
    ) -> Path | None:
        """Find the local directory for a component listed in the playbook."""
        for path in possible_paths:
            if path.exists() and (path / "modules").exists():
                return path
        if self._root_matches_component(component_name):
            return self.antora_root
        return None

    def _root_matches_component(self, component_name: str) -> bool:
        """Check whether ``antora_root`` itself is ``component_name``."""
        if not (self.antora_root.exists() and (self.antora_root / "modules").exists()):
            return False
        antora_yml = self.antora_root / ANTORA_CONFIG_FILE
        if not antora_yml.exists():
            return False
        with open(antora_yml) as f:
            config: dict[str, Any] = yaml.safe_load(f) or {}
        comp_name: str | None = config.get("name") or config.get("title")
        return comp_name == component_name

    def _load_single_component(self) -> list[Document]:
        """Load documents from a single Antora component."""
        # Check if this is a component directory (has antora.yml)
        component_yml = self.antora_root / ANTORA_CONFIG_FILE
        if component_yml.exists():
            return self._load_component_from_dir(self.antora_root)

        # Maybe it's a directory with modules/
        modules_dir = self.antora_root / "modules"
        if modules_dir.exists():
            # Create a temporary component context
            return self._load_component_from_dir(self.antora_root)

        raise FileNotFoundError(
            f"No Antora component or playbook found at {self.antora_root}. "
            f"Expected antora.yml or modules/ directory."
        )

    def _load_component_from_dir(self, component_dir: Path) -> list[Document]:
        """Load documents from a single component directory."""
        # Save original root
        original_root = self.antora_root

        try:
            # Temporarily set root to component directory
            self.antora_root = component_dir

            # Load component config
            self._load_antora_config()
            documents: list[Document] = []
            modules_dir = component_dir / "modules"

            # Not counted as loaded: that would remove its stored chunks.
            if not modules_dir.exists():
                print(f"Warning: No modules directory in {component_dir}")
                return documents

            if self.component_name and self.component_name not in self.components_loaded:
                self.components_loaded.append(self.component_name)

            for module_dir in sorted(modules_dir.iterdir()):
                if not module_dir.is_dir():
                    continue

                module_name = module_dir.name
                pages_dir = module_dir / "pages"

                if not pages_dir.exists():
                    continue

                for adoc_file in sorted(pages_dir.rglob("*.adoc")):
                    document = self._load_document(adoc_file, module_name)
                    if document:
                        documents.append(document)

            return documents

        finally:
            # Restore original root
            self.antora_root = original_root

    def _load_antora_config(self):
        """Load antora.yml for component metadata."""
        antora_yml = self.antora_root / ANTORA_CONFIG_FILE
        self.component_name = None
        self.component_title = None
        self.component_version = None

        if antora_yml.exists():
            with open(antora_yml) as f:
                config = yaml.safe_load(f)

            # Antora convention: ``name`` is the component identifier (URL
            # slug), ``title`` is the human display label. Prefer ``name`` so
            # filters and page IDs use a stable identifier; expose ``title``
            # separately for breadcrumbs / UI.
            self.component_name = config.get("name") or config.get("title")
            self.component_title = config.get("title")
            self.component_version = _normalize_version(config.get("version"))

            if not self.component_name:
                name_config = config.get("asciidoc", {}).get("config", {})
                self.component_name = name_config.get("name")

            if not self.component_version:
                self.component_version = "latest"

        # Fallback
        if not self.component_name:
            self.component_name = self.antora_root.name
        if not self.component_version:
            self.component_version = "1.0.0"

    def _load_document(self, file_path: Path, module: str) -> Document | None:
        """Load a single AsciiDoc file."""
        try:
            with open(file_path, encoding="utf-8") as f:
                raw_content = f.read()

            # Extract metadata from AsciiDoc attributes
            metadata = self._extract_metadata(raw_content)

            # Extract title
            title = metadata.get("page-title") or self._extract_title(raw_content)

            # Extract page role
            page_role = metadata.get("page-role")

            # Generate page ID (module:pages:path-without-ext). The folder is
            # included because filenames repeat across folders.
            pages_dir = self.antora_root / "modules" / module / "pages"
            page_path = file_path.relative_to(pages_dir).with_suffix("").as_posix()
            page_id = f"{module}:pages:{page_path.replace('-', '_')}"

            # Extract sections with IDs
            sections = self._extract_sections(raw_content)

            # Normalize to Markdown here so everything downstream (chunker,
            # embeddings) works on a single format. Content without AsciiDoc
            # heading markers (e.g. already-Markdown pages) passes through.
            content = raw_content
            if re.search(r"^={1,6}\s", raw_content, re.MULTILINE):
                content = convert_asciidoc_to_markdown(raw_content)

            return Document(
                content=content,
                file_path=str(file_path.relative_to(self.antora_root)),
                module=module,
                component=self.component_name or "unknown",
                component_title=getattr(self, "component_title", None),
                version=self.component_version or "1.0.0",
                page_id=page_id,
                title=title,
                page_role=page_role,
                sections=sections,
                metadata=metadata,
                hierarchy=[],
            )

        except Exception as e:
            print(f"Warning: Could not load document {file_path}: {e}")
            source_file = str(file_path.relative_to(self.antora_root))
            self.failed_pages.append((self.component_name or "unknown", source_file))
            return None

    def _extract_metadata(self, content: str) -> dict[str, str]:
        """Extract AsciiDoc attributes from content."""
        metadata: dict[str, str] = {}

        lines = content.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith(":") and ":" in line[1:]:
                parts = line[1:].split(":", 1)
                if len(parts) == 2:
                    name = parts[0].strip()
                    value = parts[1].strip()
                    metadata[name] = value

        return metadata

    def _extract_title(self, content: str) -> str | None:
        """Extract document title from AsciiDoc."""
        for line in content.splitlines():
            if line.startswith("="):
                title = line.lstrip("=").strip()
                if title:
                    return title
        return None

    def _extract_sections(self, content: str) -> list[dict[str, Any]]:
        """Extract sections with their IDs, titles, and own Markdown content.

        Each section's ``content`` excludes its heading and its subsections.
        """
        sections: list[dict[str, Any]] = []
        stack: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        lines = content.splitlines()
        headings: list[tuple[int, dict[str, Any]]] = []
        block_end = -1

        for index, raw_line in enumerate(lines):
            if index <= block_end:
                continue
            end = _verbatim_block_end(lines, index)
            if end is not None:
                block_end = end
                continue
            line = raw_line.rstrip()
            level = len(line) - len(line.lstrip("="))
            if not 1 <= level <= 6:
                continue
            rest = line[level:]
            if not rest or rest[0] not in " \t":
                continue
            title, explicit_id = _split_section_anchor(rest.lstrip(" \t"))
            title = title.strip()
            if not title:
                continue

            # Pop stack to current level
            while stack and stack[-1]["level"] >= level:  # type: ignore[operator]
                stack.pop()

            # Generate ID if not explicit
            if explicit_id:
                section_id = explicit_id
            else:
                section_id = re.sub(r"[^\w\-]", "-", title.lower())
                section_id = re.sub(r"-+", "-", section_id).strip("-")

            # Number repeated IDs like Asciidoctor: ``install``, ``install-2``.
            base_id = section_id
            suffix = 2
            while section_id in used_ids:
                section_id = f"{base_id}-{suffix}"
                suffix += 1
            used_ids.add(section_id)

            section: dict[str, Any] = {
                "title": title,
                "id": section_id,
                "level": level,
                "parent_id": stack[-1]["id"] if stack else None,
            }

            if stack:
                parent = stack[-1]
                if "children" not in parent:
                    parent["children"] = []
                parent["children"].append(section)  # type: ignore[arg-type]
            else:
                sections.append(section)

            stack.append(section)
            headings.append((index, section))

        ends = [index for index, _ in headings[1:]] + [len(lines)]
        for (index, section), end in zip(headings, ends, strict=True):
            section["content"] = convert_asciidoc_to_markdown("\n".join(lines[index + 1 : end]))

        return sections

    def get_loaded_components(self) -> list[str]:
        """Get list of loaded component names."""
        return self.components_loaded

    def get_content_sources(self) -> list[dict[str, Any]]:
        """Get list of content sources from playbook."""
        return self.component_sources

    def get_failed_pages(self) -> list[tuple[str, str]]:
        """Get ``(component, source file)`` of pages that could not be loaded."""
        return self.failed_pages

    def get_missing_sources(self) -> list[str]:
        """Get names of playbook sources that could not be located locally."""
        return self.missing_sources

    def get_disabled_component_names(self) -> list[str]:
        """Get component names for playbook sources disabled in configuration."""
        names: list[str] = []
        for source in self.component_sources:
            if not source.get("disabled"):
                continue
            name = self._resolve_source_component_name(source["name"], source["start_path"])
            if name not in names:
                names.append(name)
        return names

    def _resolve_source_component_name(self, source_name: str, start_path: str) -> str:
        """Resolve a disabled source to its component name.

        Prefers the local checkout's ``antora.yml`` name/title and falls back
        to the URL-derived source name when no local checkout is present.
        """
        candidates = self._possible_component_paths(source_name, start_path)
        if self._root_matches_component(source_name):
            candidates.append(self.antora_root)
        for path in candidates:
            antora_yml = path / ANTORA_CONFIG_FILE
            if not antora_yml.is_file():
                continue
            with open(antora_yml) as f:
                config: dict[str, Any] = yaml.safe_load(f) or {}
            name = config.get("name") or config.get("title")
            if name:
                return str(name)
        return source_name
