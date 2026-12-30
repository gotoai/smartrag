"""What every extractor produces: an ordered list of `Unit`s.

A unit is the smallest piece the chunker never splits unless it has to: a heading, a
paragraph (a PDF text box, a DOCX paragraph, a slide's text frame), a table's header
row, or one table row in TSV. The chunker packs units into chunks; the document's
canonical text is the units joined by newlines.

A heading is one the file itself marks: Markdown `#`, an HTML `h1`, a Word style, a slide's
title. A line's wording never makes it one, so plain text and PDFs have none.

`extract(path)` dispatches on the file's extension, and reads a file whose extension names
no extractor as plain text when its bytes are text. `EXTRACTOR_VERSION` goes into the
pipeline version hash, which an index is built with: bump it whenever an extractor's
output changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from smartrag.core.errors import Unsupported
from smartrag.core.util.extract.tabular import TABULAR_EXTENSIONS

EXTRACTOR_VERSION = "8"  # 2: PDF lines joined; 3: deterministic PDF reading order;
#                          4: more file types, and text files found by their bytes;
#                          5: Markdown pipe tables read as tables; captions kept with headers;
#                          6: Markdown headings are its `#` lines only;
#                          7: PDF text inside figures is read;
#                          8: a line is never a heading because of its wording

UnitKind = Literal["heading", "text", "header", "row"]


@dataclass
class Unit:
    text: str
    kind: UnitKind = "text"
    level: int = 0
    """Heading level, 1 = top."""
    page: int | None = None
    """PDF page or PPTX slide, from 1."""
    location: str | None = None
    """Where the unit's table or frame sits: `見積!B4:E40`, `slide 3 notes`."""
    group: int | None = None
    """Table id within the document: a table's rows share chunks only with each other."""
    row: int | None = None
    """Source row number of a table row."""
    generated: bool = False
    """A label the extractor made up, such as `Slide 3`: not text of the file."""


@dataclass
class Extracted:
    units: list[Unit]
    title: str | None = None
    pages: int | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        """Whether the file holds any text; headings alone are enough."""
        return any(u.text.strip() and not u.generated for u in self.units)


# --- dispatch ----------------------------------------------------------------------

TEXT_EXTENSIONS = frozenset({".txt", ".text", ".log"})
Markup = Literal["plain", "markdown", "asciidoc", "rst"]
MARKUP_EXTENSIONS: dict[str, Markup] = {".md": "markdown", ".markdown": "markdown", ".rst": "rst",
                                        ".adoc": "asciidoc", ".asciidoc": "asciidoc"}
HTML_EXTENSIONS = frozenset({".html", ".htm", ".xhtml"})
WORD_EXTENSIONS = frozenset({".docx", ".docm"})
POWERPOINT_EXTENSIONS = frozenset({".pptx", ".pptm"})
JSON_EXTENSIONS = frozenset({".json"})
YAML_EXTENSIONS = frozenset({".yaml", ".yml"})

#: Every extension with an extractor of its own. Other files are
#: extracted as plain text when their bytes are text.
EXTRACTOR_EXTENSIONS = (TEXT_EXTENSIONS | frozenset(MARKUP_EXTENSIONS) | HTML_EXTENSIONS
                        | WORD_EXTENSIONS | POWERPOINT_EXTENSIONS | JSON_EXTENSIONS
                        | YAML_EXTENSIONS | TABULAR_EXTENSIONS
                        | frozenset({".pdf", ".jsonl", ".xml", ".rtf", ".eml"}))


def extract(path: Path) -> Extracted:
    """Extract a file. A file whose extension names no extractor is read as plain text
    when its bytes are text (`smartrag.core.util.extract.sniff`). Raises `Unsupported` for any
    other file and `ExtractError` for one that cannot be read as what its name says."""
    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS or ext in MARKUP_EXTENSIONS:
        from smartrag.core.util.extract.text import extract_text

        return extract_text(path, markup=MARKUP_EXTENSIONS.get(ext, "plain"))
    if ext in HTML_EXTENSIONS:
        from smartrag.core.util.extract.text import extract_html

        return extract_html(path)
    if ext == ".pdf":
        from smartrag.core.util.extract.pdf import extract_pdf

        return extract_pdf(path)
    if ext in WORD_EXTENSIONS:
        from smartrag.core.util.extract.office import extract_docx

        return extract_docx(path)
    if ext in POWERPOINT_EXTENSIONS:
        from smartrag.core.util.extract.office import extract_pptx

        return extract_pptx(path)
    if ext in JSON_EXTENSIONS:
        from smartrag.core.util.extract.structured import extract_json

        return extract_json(path)
    if ext == ".jsonl":
        from smartrag.core.util.extract.structured import extract_jsonl

        return extract_jsonl(path)
    if ext in YAML_EXTENSIONS:
        from smartrag.core.util.extract.structured import extract_yaml

        return extract_yaml(path)
    if ext == ".xml":
        from smartrag.core.util.extract.structured import extract_xml

        return extract_xml(path)
    if ext == ".rtf":
        from smartrag.core.util.extract.rtf import extract_rtf

        return extract_rtf(path)
    if ext == ".eml":
        from smartrag.core.util.extract.mail import extract_eml

        return extract_eml(path)
    if ext in TABULAR_EXTENSIONS:
        from smartrag.core.util.extract.tabular import convert_tabular

        return tabular_units(convert_tabular(path))
    from smartrag.core.util.extract.sniff import is_text_file

    if is_text_file(path):
        from smartrag.core.util.extract.text import extract_text

        return extract_text(path)
    raise Unsupported(f"no extractor for {ext or 'files without an extension'}")


def tabular_units(doc: object) -> Extracted:
    """Table blocks as units: a heading per sheet and per table title, then the header
    row and the data rows of each table, grouped so they chunk together."""
    from smartrag.core.util.extract.tabular import TabularDocument

    assert isinstance(doc, TabularDocument)
    units: list[Unit] = []
    sheet: str | None = None
    for block in doc.blocks:
        if block.sheet is not None and block.sheet != sheet:
            sheet = block.sheet
            units.append(Unit(sheet, "heading", level=1))
        if block.title:
            units.append(Unit(block.title, "heading", level=2))
        header = block.header_tsv()
        if header is not None:
            units.append(Unit(header, "header", location=block.location, group=block.index,
                              row=block.header_row))
        for i, number in enumerate(block.row_numbers):
            units.append(Unit(block.row_tsv(i), "row", location=block.location,
                              group=block.index, row=number))
    return Extracted(units=units, warnings=list(doc.warnings))
