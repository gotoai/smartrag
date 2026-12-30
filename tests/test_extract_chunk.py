"""Extractors (text, Markdown, HTML, PDF, DOCX, PPTX) and the chunker."""

from __future__ import annotations

import pytest

from smartrag.core.util.chunking import ChunkConfig, chunk_units, fit_opath
from smartrag.core.util.extract.units import Unit, extract
from smartrag.core.util.tokens import estimate_tokens

# --- text, Markdown, HTML ----------------------------------------------------------


def test_plain_text_is_paragraphs_without_headings(tmp_path):
    path = tmp_path / "規則.txt"
    path.write_bytes("第3章 休暇\n\n第12条 年次有給休暇\n社員は、10日の\n年休を取得できる。\n\n対象は全拠点。\n"
                     .encode("cp932"))
    extracted = extract(path)
    assert [(u.kind, u.level, u.text) for u in extracted.units] == [
        ("text", 0, "第3章 休暇"),
        ("text", 0, "第12条 年次有給休暇\n社員は、10日の\n年休を取得できる。"),
        ("text", 0, "対象は全拠点。")]
    assert extracted.title is None


@pytest.mark.parametrize("name", ["a.txt", "a.md", "a.rst", "a.adoc", "a.eml"])
def test_the_wording_of_a_line_never_makes_it_a_heading(tmp_path, name):
    lines = ["第3章 休暇", "第12条 年次有給休暇", "第２　事案の概要", "【対象】", "■ 申請方法"]
    head = ('Subject: Note\nMIME-Version: 1.0\nContent-Type: text/plain; charset="utf-8"\n'
            "Content-Transfer-Encoding: 8bit\n\n") if name.endswith(".eml") else ""
    path = tmp_path / name
    path.write_text(head + "\n\n".join(lines) + "\n", encoding="utf-8")
    units = extract(path).units
    assert [u.text for u in units if u.kind == "text"][-len(lines):] == lines
    assert [u.text for u in units if u.kind == "heading"] == (["Note"] if head else [])


def test_markdown_headings_and_fences(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Title\n\npara\n\n```\n# not a heading\n```\n## Sub\ntext\n",
                    encoding="utf-8")
    extracted = extract(path)
    assert extracted.title == "Title"
    kinds = [(u.kind, u.text) for u in extracted.units]
    assert ("text", "```\n# not a heading\n```") in kinds
    assert ("heading", "Sub") in kinds


def test_html_blocks_tables_and_no_spaces_at_inline_tags(tmp_path):
    path = tmp_path / "p.html"
    path.write_text("<html><head><title>規程</title><style>x{}</style></head><body>"
                    "<nav>menu</nav><h1>就業規則</h1><p>東京<b>都</b>庁で<br>勉強会</p>"
                    "<table><tr><th>項目</th><th>日数</th></tr><tr><td>年休</td><td>10</td></tr>"
                    "</table><footer>©</footer></body></html>", encoding="utf-8")
    extracted = extract(path)
    assert extracted.title == "規程"
    texts = [(u.kind, u.text) for u in extracted.units]
    assert texts == [("heading", "就業規則"), ("text", "東京都庁で 勉強会"),
                     ("header", "項目\t日数"), ("row", "年休\t10")]


# --- PDF ---------------------------------------------------------------------------


def _pdf(path, pages, forms=None):
    """A minimal PDF, one line of Helvetica text per entry in each page's list. `forms`
    gives, per page, lines that go below them inside a form the page draws."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []
    font = 3 + 2 * len(pages)
    resources = f"/Font << /F1 {font} 0 R >>"
    form_objects = []
    for i, lines in enumerate(pages):
        page_obj, content_obj = 3 + 2 * i, 4 + 2 * i
        kids.append(f"{page_obj} 0 R")
        ops = "".join(f"BT /F1 12 Tf 72 {720 - 60 * n} Td ({line}) Tj ET\n"
                      for n, line in enumerate(lines))
        page_resources = resources
        if forms and forms[i]:
            form_ops = "".join(f"BT /F1 12 Tf 72 {720 - 60 * n} Td ({line}) Tj ET\n"
                               for n, line in enumerate(forms[i], len(lines)))
            form_objects.append(
                f"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] "
                f"/Resources << {resources} >> /Length {len(form_ops)} >>\n"
                f"stream\n{form_ops}endstream")
            page_resources += f" /XObject << /Fm1 {font + len(form_objects)} 0 R >>"
            ops += "/Fm1 Do\n"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << {page_resources} >> /Contents {content_obj} 0 R >>")
        objects.append(f"<< /Length {len(ops)} >>\nstream\n{ops}endstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.extend(form_objects)
    out = b"%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path


def test_pdf_pages_and_repeated_headers(tmp_path):
    bodies = ["Alpha opening facts.", "Bravo arguments.", "Charlie reasoning.", "Delta ruling."]
    pages = [["Court Record 274", bodies[n - 1], f"- {n} -"] for n in range(1, 5)]
    extracted = extract(_pdf(tmp_path / "a.pdf", pages))
    texts = [(u.page, u.text) for u in extracted.units]
    assert extracted.pages == 4
    assert texts.count((1, "Court Record 274")) == 1
    assert sum(1 for _p, t in texts if t == "Court Record 274") == 1
    assert sum(1 for _p, t in texts if t.startswith("- ")) == 1
    assert (3, "Charlie reasoning.") in texts
    assert any("repeated" in w for w in extracted.warnings)


def test_pdf_lines_are_never_headings(tmp_path):
    extracted = extract(_pdf(tmp_path / "a.pdf", [["Chapter 1", "1. Scope", "It applies."]]))
    assert {(u.kind, u.level) for u in extracted.units} == {("text", 0)}


def test_pdf_text_inside_a_form_is_read(tmp_path):
    """Some PDFs hold a page's whole text in a form, which pdfminer reports as a figure."""
    extracted = extract(_pdf(tmp_path / "form.pdf", [[], []],
                             forms=[["Alpha opening facts."], ["Bravo arguments."]]))
    assert [(u.page, u.text) for u in extracted.units] == [
        (1, "Alpha opening facts."), (2, "Bravo arguments.")]


def test_pdf_text_of_a_form_follows_the_text_of_its_page(tmp_path):
    extracted = extract(_pdf(tmp_path / "mixed.pdf", [["Alpha opening facts."]],
                             forms=[["Bravo arguments."]]))
    assert [u.text for u in extracted.units] == ["Alpha opening facts.", "Bravo arguments."]


def test_pdf_without_text_has_none(tmp_path):
    assert not extract(_pdf(tmp_path / "scan.pdf", [[], []])).has_text


def test_broken_pdf_is_an_extract_error(tmp_path):
    from smartrag.core.util.extract.tabular import ExtractError

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ExtractError):
        extract(path)


# --- DOCX, PPTX --------------------------------------------------------------------


def test_docx_headings_paragraphs_and_tables(tmp_path):
    import docx

    document = docx.Document()
    document.core_properties.title = "就業規則"
    document.add_heading("第3章 休暇", level=1)
    document.add_paragraph("社員は年休を取得できる。")
    table = document.add_table(rows=2, cols=2)
    for r, row in enumerate([["項目", "日数"], ["年休", "10"]]):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    path = tmp_path / "a.docx"
    document.save(str(path))
    extracted = extract(path)
    assert extracted.title == "就業規則"
    assert [(u.kind, u.text) for u in extracted.units] == [
        ("heading", "第3章 休暇"), ("text", "社員は年休を取得できる。"),
        ("header", "項目\t日数"), ("row", "年休\t10")]


def test_slides_have_text_only_when_the_file_holds_some(tmp_path):
    from pptx import Presentation

    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[5])  # a title placeholder, left empty
    deck.save(str(tmp_path / "pictures.pptx"))
    assert not extract(tmp_path / "pictures.pptx").has_text
    deck.slides.add_slide(deck.slide_layouts[5]).shapes.title.text = "Roadmap"
    deck.save(str(tmp_path / "titles.pptx"))
    assert extract(tmp_path / "titles.pptx").has_text


def test_pptx_slides_in_position_order_with_notes(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "売上報告"
    lower = slide.shapes.add_textbox(Inches(1), Inches(5), Inches(4), Inches(1))
    lower.text_frame.text = "下の箱"
    upper = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1))
    upper.text_frame.text = "上の箱"
    slide.notes_slide.notes_text_frame.text = "話すこと"
    path = tmp_path / "a.pptx"
    deck.save(str(path))
    units = extract(path).units
    assert [(u.kind, u.text, u.page) for u in units] == [
        ("heading", "売上報告", 1), ("text", "上の箱", 1), ("text", "下の箱", 1),
        ("text", "話すこと", 1)]
    assert units[-1].location == "slide 1 notes"


# --- chunking ----------------------------------------------------------------------

def _small(**sizes: int) -> ChunkConfig:
    """Chunk sizes below the config's range, to test the chunker at a small scale. The
    range (50-8000) is a rule for config.yaml, not for the algorithm."""
    return ChunkConfig.model_construct(**sizes)


CONFIG = _small(target_tokens=60, max_tokens=100, min_tokens=20)


@pytest.mark.parametrize("sizes", [{"min_tokens": 49}, {"target_tokens": 8001},
                                   {"max_tokens": 49, "target_tokens": 49, "min_tokens": 49}])
def test_a_config_keeps_chunk_sizes_within_50_to_8000(sizes):
    with pytest.raises(ValueError):
        ChunkConfig(**sizes)
    assert ChunkConfig(target_tokens=50, max_tokens=8000, min_tokens=50).max_tokens == 8000


def test_token_estimate():
    assert estimate_tokens("あ" * 30) == 20 and estimate_tokens("a" * 40) == 10


def test_headings_set_paths_and_cut_full_chunks():
    units = [Unit("第3章 休暇", "heading", level=1), Unit("あ" * 60),
             Unit("第12条 年休", "heading", level=3), Unit("い" * 60),
             Unit("第4章 賃金", "heading", level=1), Unit("う" * 60)]
    text, chunks = chunk_units(units, CONFIG)
    assert [c.heading_path for c in chunks] == [["第3章 休暇"], ["第3章 休暇", "第12条 年休"],
                                                ["第4章 賃金"]]
    assert all(text[c.start:c.end] == c.text for c in chunks)
    assert chunks[1].embed_text() == "第3章 休暇 > 第12条 年休\n" + "い" * 60


def test_a_document_of_headings_alone_is_packed_like_text():
    units = [Unit(f"第{n}章 " + "あ" * 40, "heading", level=1) for n in range(1, 9)]
    text, chunks = chunk_units(units, CONFIG)
    assert len(chunks) > 1 and all(c.tokens <= CONFIG.max_tokens for c in chunks)
    assert all(c.heading_path == [] and c.embed_text() == text[c.start:c.end] for c in chunks)
    assert "\n".join(c.text for c in chunks) == text == "\n".join(u.text for u in units)


def _heading(text, level):
    return Unit(text, "heading", level=level)


def test_a_heading_with_nothing_under_it_is_in_the_text():
    units = [_heading("Guide", 1), _heading("Empty", 2), _heading("Filled", 2), Unit("b" * 100),
             _heading("Closing", 2)]
    text, chunks = chunk_units(units, CONFIG)
    assert [(c.heading_path, c.text) for c in chunks] == [
        (["Guide", "Filled"], "Empty\nFilled\n" + "b" * 100 + "\nClosing")]
    assert all(text[c.start:c.end] == c.text for c in chunks)
    _text, chunks = chunk_units(units[:1] + units[2:4], CONFIG)  # the OPath carries them all
    assert [c.text for c in chunks] == ["b" * 100]


def test_many_headings_with_nothing_under_them_have_a_chunk_of_their_own():
    contents = [_heading(f"Chapter {n} " + "x" * 30, 2) for n in range(4)]
    units = [_heading("Guide", 1), *contents, _heading("Filled", 2), Unit("body")]
    _text, chunks = chunk_units(units, CONFIG)
    assert [(c.heading_path, c.text) for c in chunks] == [
        (["Guide"], "\n".join(u.text for u in contents)), (["Guide", "Filled"], "body")]


def test_a_heading_never_joins_the_rows_of_a_large_table():
    rows = [Unit("r" * 100, "row", group=1, row=n) for n in range(2, 8)]
    units = [_heading("Empty", 1), _heading("Prices", 1), Unit("h", "header", group=1), *rows,
             _heading("Closing", 1)]
    _text, chunks = chunk_units(units, CONFIG)
    assert [c.text for c in chunks if not c.prefix] == ["Empty", "Closing"]
    assert all(set(c.text) <= {"r", "\n"} for c in chunks if c.prefix)


def test_a_heading_too_long_for_an_opath_is_in_the_text_in_full():
    long = "x" * 100 + " end"
    _text, chunks = chunk_units([_heading(long, 1), Unit("body")], _small(
        target_tokens=60, max_tokens=100, min_tokens=30))
    assert chunks[0].heading_path == ["x" * 80] and chunks[0].text == long + "\nbody"


def test_a_label_of_the_extractor_is_not_put_in_the_text():
    label = Unit("Slide 1", "heading", level=1, generated=True)
    _text, chunks = chunk_units([label, _heading("Plan", 1), Unit("body"), label], CONFIG)
    assert "Slide 1" not in chunks[0].embed_text().split("body")[0]


def test_the_embedded_opath_is_shortened_to_fit_its_budget():
    path = ["報告書", "第一部", "第４【経理の状況】", "３【中間財務諸表】", "（２）【中間損益計算書】"]
    full = estimate_tokens(" > ".join(path))
    short = estimate_tokens(" > ".join(path[:1] + path[-2:]))
    assert fit_opath(path, full) == path
    assert fit_opath(path, full - 1) == path[:1] + path[-2:]
    assert fit_opath(path, short - 1) == []
    three = estimate_tokens(" > ".join(path[:3]))
    assert fit_opath(path[:3], three - 1) == []  # three levels: no shorter form
    units = [Unit(h, "heading", level=n) for n, h in enumerate(path, 1)] + [Unit("あ" * 120)]
    ratio = (full - 1) / CONFIG.max_tokens  # the full path just over its budget
    _text, chunks = chunk_units(units, CONFIG.model_copy(update={"max_opath_info_ratio": ratio}))
    assert chunks[0].heading_path == path  # citations keep the full OPath
    assert chunks[0].embed_text() == "報告書 > ３【中間財務諸表】 > （２）【中間損益計算書】\n" + "あ" * 120
    _text, chunks = chunk_units(units, CONFIG)  # the default half of max_tokens
    assert chunks[0].embed_opath == path


def test_table_rows_stay_together_and_repeat_the_header():
    units = [Unit("intro text")]
    units.append(Unit("品名\t数量", "header", group=1, location="S!A1:B9", row=1))
    units += [Unit(f"品{n}\t{n}" + "x" * 80, "row", group=1, location="S!A1:B9", row=n + 1)
              for n in range(1, 7)]
    _text, chunks = chunk_units(units, CONFIG)
    assert chunks[0].text == "intro text" and chunks[0].prefix == ""
    rows = chunks[1:]
    assert len(rows) > 1 and all(c.prefix == "品名\t数量" for c in rows)
    assert rows[0].location == "S!A1:B9, rows 2-4"  # header 3 + rows 22 each: target 60
    assert all("intro" not in c.text for c in rows)


def test_oversized_paragraphs_split_at_sentences_then_windows():
    long = "。".join("文" * 40 for _ in range(10)) + "。"
    _text, chunks = chunk_units([Unit(long)], CONFIG)
    assert len(chunks) > 1 and all(c.tokens <= CONFIG.max_tokens for c in chunks)
    _text, windows = chunk_units([Unit("字" * 1000)], CONFIG)
    assert len(windows) > 5 and all(c.tokens <= CONFIG.max_tokens for c in windows)


def test_small_tail_merges_into_the_previous_chunk():
    units = [Unit("あ" * 80), Unit("い" * 10)]
    _text, chunks = chunk_units(units, _small(target_tokens=50, max_tokens=100, min_tokens=20))
    assert len(chunks) == 1 and chunks[0].text.endswith("い" * 10)


def test_pdf_joins_wrapped_lines_but_not_items_or_sentences():
    from smartrag.core.util.extract.pdf import _join_wrapped_lines

    units = [Unit("first part of a sentence that the", page=1), Unit("printer wrapped.", page=1),
             Unit("(1) an item", page=1), Unit("next line", page=2)]
    texts = [u.text for u in _join_wrapped_lines(units)]
    assert texts == ["first part of a sentence that the printer wrapped.", "(1) an item",
                     "next line"]
    japanese = _join_wrapped_lines([Unit("電子申告に当た", page=1), Unit("ってはシステム面で", page=1),
                                    Unit("（２）次の項目", page=1)])
    assert [u.text for u in japanese] == ["電子申告に当たってはシステム面で", "（２）次の項目"]


def test_pdf_reading_order_does_not_depend_on_memory_addresses():
    """Regression: pdfminer breaks distance ties by id(), a memory address. Four boxes on a
    square tie, and with the addresses reversed it groups them by columns instead of
    rows: a different reading order of the same page in another process."""
    import builtins

    from pdfminer import layout
    from pdfminer.layout import LAParams, LTLayoutContainer, LTTextBoxHorizontal, LTTextGroup

    from smartrag.core.util.extract.pdf import _deterministic_tie_breaks

    def group(fake_id):
        boxes = []
        for x, y in [(0, 0), (100, 0), (0, 100), (100, 100)]:
            box = LTTextBoxHorizontal()
            box.set_bbox((x, y, x + 10, y + 10))
            boxes.append(box)
        index = {builtins.id(b): i for i, b in enumerate(boxes)}

        def shape(obj):
            if isinstance(obj, LTTextGroup):
                return tuple(shape(o) for o in obj)
            return index[builtins.id(obj)]

        layout.id = fake_id  # simulates another process's memory addresses
        try:
            groups = LTLayoutContainer((0, 0, 200, 200)).group_textboxes(LAParams(), boxes)
            restored = not hasattr(layout, "id")
        finally:
            if hasattr(layout, "id"):
                del layout.id
        return [shape(g) for g in groups], restored

    _deterministic_tie_breaks()
    ascending, restored = group(lambda obj: builtins.id(obj))
    descending, _ = group(lambda obj: -builtins.id(obj))
    assert ascending == descending
    assert restored, "the replacement is removed after each call"
