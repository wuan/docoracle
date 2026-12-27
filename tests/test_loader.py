"""Tests for the Antora-aware AsciiDoc loader."""

import shutil
import tempfile
from pathlib import Path

import pytest

from docoracle.core.ingestion import chunk_documents
from docoracle.core.loader import AntoraLoader
from docoracle.core.models import Document


@pytest.fixture
def temp_antora_project():
    """Create a temporary Antora project for testing."""
    tmpdir = tempfile.mkdtemp()

    # Create antora.yml
    antora_yml = Path(tmpdir) / "antora.yml"
    antora_yml.write_text("""name: test-component
version: 1.0.0
title: Test Component
""")

    # Create module structure
    modules_dir = Path(tmpdir) / "modules"
    modules_dir.mkdir()

    module_a_dir = modules_dir / "module-a"
    module_a_dir.mkdir()
    pages_dir = module_a_dir / "pages"
    pages_dir.mkdir()

    # Create a simple AsciiDoc page
    page1 = pages_dir / "page1.adoc"
    page1.write_text("""= Page 1
:page-role: concept
:page-description: A test page

This is the content of page 1.

== Section 1

Content for section 1.

== Section 2

Content for section 2.
""")

    # Create nav.adoc
    nav_file = module_a_dir / "nav.adoc"
    nav_file.write_text("""* xref:page1.adoc[Page 1]
""")

    yield tmpdir

    # Cleanup
    shutil.rmtree(tmpdir)


def test_load_component(temp_antora_project):
    """Test loading an Antora component."""
    loader = AntoraLoader(temp_antora_project)
    documents = loader.load_component()

    assert len(documents) == 1

    doc = documents[0]
    assert isinstance(doc, Document)
    assert doc.component == "test-component"
    assert doc.version == "1.0.0"
    assert doc.module == "module-a"
    assert doc.page_id == "module-a:pages:page1"  # Uses original filename with hyphens
    assert doc.title == "Page 1"
    assert doc.page_role == "concept"
    assert "Page 1" in doc.content


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2.0", "2"),  # Antora publishes unquoted 2.0 as "2"
        ("1.5", "1.5"),
        ("3", "3"),
        ("0", "0"),
        ("'2.0'", "2.0"),
        ("2024-01-31", "2024-01-31"),
        ("~", "latest"),
    ],
)
def test_yaml_version_is_normalized_to_antora_string(temp_antora_project, raw, expected):
    (Path(temp_antora_project) / "antora.yml").write_text(f"name: demo\nversion: {raw}\n")

    documents = AntoraLoader(temp_antora_project).load_component()

    assert [doc.version for doc in documents] == [expected]


def test_extract_sections(temp_antora_project):
    """Test section extraction from AsciiDoc."""
    loader = AntoraLoader(temp_antora_project)
    loader._load_antora_config()

    page1 = Path(temp_antora_project) / "modules" / "module-a" / "pages" / "page1.adoc"
    doc = loader._load_document(page1, "module-a")

    assert doc is not None
    # The document title is the first section, with children for == sections
    assert len(doc.sections) >= 1

    # Collect all section titles including children
    all_titles = []

    def collect_titles(sections):
        for s in sections:
            all_titles.append(s["title"])
            if "children" in s:
                collect_titles(s["children"])

    collect_titles(doc.sections)

    assert "Page 1" in all_titles
    assert "Section 1" in all_titles
    assert "Section 2" in all_titles


def test_extract_metadata(temp_antora_project):
    """Test metadata extraction from AsciiDoc attributes."""
    loader = AntoraLoader(temp_antora_project)

    content = """:page-role: tutorial
:page-description: A tutorial page
:custom-attr: custom-value

= Title

Content
"""

    metadata = loader._extract_metadata(content)

    assert metadata["page-role"] == "tutorial"
    assert metadata["page-description"] == "A tutorial page"
    assert metadata["custom-attr"] == "custom-value"


def test_extract_title():
    """Test title extraction from AsciiDoc."""
    loader = AntoraLoader(".")

    content = "= My Document Title\n\nContent here"
    title = loader._extract_title(content)
    assert title == "My Document Title"

    content = "== Section Title\n\nContent"
    title = loader._extract_title(content)
    assert title == "Section Title"

    content = "No title here"
    title = loader._extract_title(content)
    assert title is None


def test_single_component_tracks_loaded_components(temp_antora_project):
    loader = AntoraLoader(temp_antora_project)
    documents = loader.load_component()

    assert len(documents) == 1
    assert loader.get_loaded_components() == ["test-component"]


def test_single_component_tracks_name_without_antora_yml(tmp_path):
    modules_pages = tmp_path / "fallback-component" / "modules" / "ROOT" / "pages"
    modules_pages.mkdir(parents=True)
    (modules_pages / "index.adoc").write_text("= Index\n\nContent.\n")

    loader = AntoraLoader(str(tmp_path / "fallback-component"))
    documents = loader.load_component()

    assert len(documents) == 1
    assert loader.get_loaded_components() == ["fallback-component"]


def _write_component(base: Path, name: str, title: str) -> None:
    pages = base / name / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (base / name / "antora.yml").write_text(f"name: {name}\nversion: 1.0.0\ntitle: {title}\n")
    (pages / "index.adoc").write_text(f"= {title}\n\nContent for {name}.\n")


def test_playbook_tracks_only_successfully_loaded_components(tmp_path):
    _write_component(tmp_path, "comp-a", "Component A")
    _write_component(tmp_path, "comp-b", "Component B")
    (tmp_path / "antora-playbook.yml").write_text(
        """content:
  sources:
    - url: https://example.invalid/docs/comp-a.git
    - url: https://example.invalid/docs/comp-b.git
    - url: https://example.invalid/docs/missing-comp.git
"""
    )

    loader = AntoraLoader(str(tmp_path))
    documents = loader.load_component()

    assert sorted(doc.component for doc in documents) == ["comp-a", "comp-b"]
    assert loader.get_loaded_components() == ["comp-a", "comp-b"]
    assert loader.get_missing_sources() == ["missing-comp"]

    # Reloading resets tracking instead of accumulating duplicates.
    loader.load_component()
    assert loader.get_loaded_components() == ["comp-a", "comp-b"]
    assert loader.get_missing_sources() == ["missing-comp"]


# =============================================================================
# SECTION CONTENT
# =============================================================================


def _load_sections(project: str, body: str) -> dict[str, str]:
    """Load one page and return its chunk text (without breadcrumb) by section ID."""
    page = Path(project) / "modules" / "module-a" / "pages" / "page1.adoc"
    page.write_text(f"= Page\n\n{body}\n")
    documents = AntoraLoader(project).load_component()
    assert len(documents) == 1
    return {
        str(chunk.section_id): chunk.text.split("\n\n", 1)[1] for chunk in documents[0].to_chunks()
    }


def test_repeated_heading_under_different_parents_keeps_own_text(temp_antora_project):
    sections = _load_sections(
        temp_antora_project,
        "== Linux\n\n=== Install\n\nuse apt\n\n== Mac\n\n=== Install\n\nuse brew",
    )
    assert sections == {"install": "use apt", "install-2": "use brew"}


def test_repeated_sibling_heading_does_not_abort(temp_antora_project):
    sections = _load_sections(temp_antora_project, "== Example\n\none\n\n== Example\n\ntwo")
    assert sections == {"example": "one", "example-2": "two"}


def test_generated_id_suffix_skips_taken_ids(temp_antora_project):
    sections = _load_sections(temp_antora_project, "== A\n\n1\n\n== A 2\n\n2\n\n== A\n\n3")
    assert sections == {"a": "1", "a-2": "2", "a-3": "3"}


@pytest.mark.parametrize(
    ("opening", "closing"),
    [("----", "----"), ("....", "...."), ("-----", "-----"), ("```bash", "```")],
)
@pytest.mark.parametrize("marker", ["#", "=", "=="])
def test_heading_like_line_in_code_block_does_not_split(
    temp_antora_project, opening, closing, marker
):
    sections = _load_sections(
        temp_antora_project,
        f"== Setup\n\nintro\n\n{opening}\n{marker} install it\napt install demo\n{closing}\n\ntail"
        "\n\n== Next\n\nafter",
    )
    assert list(sections) == ["setup", "next"]
    for text in ("intro", "install it", "apt install demo", "tail"):
        assert text in sections["setup"]
    assert sections["next"] == "after"


def test_unclosed_block_does_not_swallow_later_sections(temp_antora_project):
    sections = _load_sections(temp_antora_project, "== One\n\n----\ncode\n\n== Two\n\nlater")
    assert sections["two"] == "later"


@pytest.mark.parametrize(
    ("heading", "section_id", "title"),
    [
        ("Title [[custom]]", "custom", "Title"),
        ("Title [[custom,Label]]", "custom", "Title"),
        ("Title [custom]", "custom", "Title"),
        ("C# and F# notes", "c-and-f-notes", "C# and F# notes"),
        (
            "See link:https://docs.example.com[Docs]",
            "see-link-https-docs-example-com-docs",
            "See link:https://docs.example.com[Docs]",
        ),
    ],
)
def test_heading_markup_does_not_drop_section_text(temp_antora_project, heading, section_id, title):
    page = Path(temp_antora_project) / "modules" / "module-a" / "pages" / "page1.adoc"
    page.write_text(f"= Page\n\n== {heading}\n\nbody text\n")
    chunks = AntoraLoader(temp_antora_project).load_component()[0].to_chunks()
    assert [(c.section_id, c.section_title) for c in chunks] == [(section_id, title)]
    assert chunks[0].text.endswith("\n\nbody text")


# =============================================================================
# PAGE IDS
# =============================================================================


def test_same_filename_and_title_in_different_folders(temp_antora_project):
    pages = Path(temp_antora_project) / "modules" / "module-a" / "pages"
    for folder in ("", "guides", "guides/setup", "reference"):
        (pages / folder).mkdir(exist_ok=True)
        (pages / folder / "index.adoc").write_text(f"= Overview\n\ntext in '{folder}'\n")
    documents = [
        doc for doc in AntoraLoader(temp_antora_project).load_component() if doc.title == "Overview"
    ]

    chunks = chunk_documents(documents, chunk_size=512, overlap=50)

    assert {chunk.page_id: chunk.text.rsplit("\n\n", 1)[1] for chunk in chunks} == {
        "module-a:pages:index": "text in ''",
        "module-a:pages:guides/index": "text in 'guides'",
        "module-a:pages:guides/setup/index": "text in 'guides/setup'",
        "module-a:pages:reference/index": "text in 'reference'",
    }
    assert len({chunk.get_link() for chunk in chunks}) == 4


# =============================================================================
# PLAYBOOK START PATH
# =============================================================================


def test_playbook_start_path_is_loaded(tmp_path):
    (tmp_path / "antora-playbook.yml").write_text(
        "content:\n  sources:\n"
        "    - url: https://git.example.com/doc/app\n      start_path: docs/user\n"
        "    - url: https://git.example.com/doc/app\n      start_path: /docs/admin/\n"
    )
    _write_component(tmp_path / "app" / "docs", "user", "User")
    _write_component(tmp_path / "app" / "docs", "admin", "Admin")

    loader = AntoraLoader(str(tmp_path))
    documents = loader.load_component()

    assert [doc.component for doc in documents] == ["user", "admin"]
    assert documents[0].file_path == "modules/ROOT/pages/index.adoc"
    assert loader.get_missing_sources() == []


def test_disabled_source_name_is_resolved_from_start_path(tmp_path):
    url = "https://git.example.com/doc/app"
    (tmp_path / "antora-playbook.yml").write_text(
        f"content:\n  sources:\n    - url: {url}\n      start_path: docs/user\n"
    )
    _write_component(tmp_path / "app" / "docs", "user", "User")
    loader = AntoraLoader(str(tmp_path), disabled_sources=[url])
    assert loader.load_component() == []
    assert loader.get_disabled_component_names() == ["user"]
