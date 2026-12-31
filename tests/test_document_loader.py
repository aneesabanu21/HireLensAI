"""Tests for hirelens.ingestion.document_loader."""

import io

import pymupdf
import pytest
from docx import Document
from docx.oxml import parse_xml

from hirelens.config import InputLimits
from hirelens.enums import DocumentSource
from hirelens.errors import (
    DocumentError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from hirelens.ingestion.document_loader import (
    load_from_bytes,
    load_from_path,
    load_pasted_text,
    normalize_text,
)

ACCOUNTANT_RESUME = (
    "Senior Accountant\n"
    "Prepared monthly financial statements and reconciled accounts payable for a "
    "retail group with twelve branches. Led the year-end audit preparation and "
    "reduced closing time from ten days to six. Managed a team of three clerks.\n"
    "Education\nBachelor of Commerce, 2012\n"
)


def make_pdf(pages: list[str], *, password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
        else:
            page.draw_rect(pymupdf.Rect(100, 100, 300, 300))  # graphics only, no text
    kwargs = {}
    if password:
        kwargs = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password, "owner_pw": password}
    data = doc.tobytes(**kwargs)
    doc.close()
    return data


def make_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# --- normalize_text -------------------------------------------------------------


def test_normalize_text_cleans_layout_noise():
    raw = "Line  one\r\nLine\ttwo\u200b\n\n\n\n\u00a0Line\u00a0three\x00  \n"
    assert normalize_text(raw) == "Line one\nLine two\n\nLine three"


def test_normalize_text_expands_ligatures_and_removes_soft_hyphens():
    assert normalize_text("o\ufb03ce co\u00adordinator") == "office coordinator"


def test_normalize_text_keeps_non_latin_text():
    assert normalize_text("  Gestión de proyectos — 管理  ") == "Gestión de proyectos — 管理"


# --- Pasted text ----------------------------------------------------------------


def test_pasted_text_loads():
    doc = load_pasted_text(ACCOUNTANT_RESUME)
    assert doc.source_type is DocumentSource.PASTED
    assert doc.page_count is None
    assert "year-end audit" in doc.text
    assert 0.0 <= doc.quality_score <= 1.0


@pytest.mark.parametrize("value", ["", "   \n\t  ", None])
def test_empty_pasted_text_rejected(value):
    with pytest.raises(UnreadableDocumentError):
        load_pasted_text(value)


# --- TXT --------------------------------------------------------------------------


def test_txt_utf8_loads():
    doc = load_from_bytes(ACCOUNTANT_RESUME.encode("utf-8"), "resume.txt")
    assert doc.source_type is DocumentSource.TXT
    assert doc.filename == "resume.txt"
    assert "reconciled accounts payable" in doc.text


def test_txt_utf8_bom_and_utf16_load():
    with_bom = load_from_bytes(b"\xef\xbb\xbf" + ACCOUNTANT_RESUME.encode("utf-8"), "r.txt")
    utf16 = load_from_bytes(ACCOUNTANT_RESUME.encode("utf-16"), "r.txt")
    assert with_bom.text == utf16.text
    assert not with_bom.warnings or "encoding" not in " ".join(with_bom.warnings).lower()


def test_txt_cp1252_decodes_and_warns():
    text = "Caf\u00e9 manager responsible for daily cash-up and staff rotas. " * 3
    doc = load_from_bytes(text.encode("cp1252"), "r.txt")
    assert "Caf\u00e9 manager" in doc.text
    assert any("encoding" in w.lower() for w in doc.warnings)


def test_txt_with_binary_content_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"abc\x00\x01\x02binary" * 50, "r.txt")


# --- DOCX -----------------------------------------------------------------------------


def test_docx_paragraphs_and_tables_are_read_in_order():
    data = make_docx(
        ["Teacher Resume", "Taught secondary mathematics for six years."],
        table_rows=[["Skills", "Lesson planning"], ["Awards", "Teacher of the year 2019"]],
    )
    doc = load_from_bytes(data, "teacher.docx")
    assert doc.source_type is DocumentSource.DOCX
    assert doc.text.index("Teacher Resume") < doc.text.index("Lesson planning")
    assert "Teacher of the year 2019" in doc.text


def test_docx_merged_cells_are_not_duplicated():
    document = Document()
    table = document.add_table(rows=1, cols=2)
    merged = table.cell(0, 0).merge(table.cell(0, 1))
    merged.text = "Merged heading"
    buffer = io.BytesIO()
    document.save(buffer)
    doc = load_from_bytes(buffer.getvalue() + b"", "m.docx")
    assert doc.text.count("Merged heading") == 1


def test_docx_with_text_boxes_warns():
    document = Document()
    document.add_paragraph("Regular paragraph text that is long enough to be real content here.")
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    box = parse_xml(f'<w:txbxContent xmlns:w="{namespace}"><w:p/></w:txbxContent>')
    document.element.body.append(box)
    buffer = io.BytesIO()
    document.save(buffer)
    doc = load_from_bytes(buffer.getvalue(), "boxes.docx")
    assert any("text boxes" in w for w in doc.warnings)


def test_corrupt_docx_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"this is not a zip file", "bad.docx")


def test_empty_docx_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(make_docx([]), "empty.docx")


# --- PDF ------------------------------------------------------------------------------


def test_text_pdf_loads_with_page_count():
    doc = load_from_bytes(make_pdf([ACCOUNTANT_RESUME]), "cv.pdf")
    assert doc.source_type is DocumentSource.PDF
    assert doc.page_count == 1
    assert "financial statements" in doc.text
    assert doc.quality_score > 0.5


def test_multi_page_pdf_text_is_joined():
    doc = load_from_bytes(make_pdf(["First page " * 10, "Second page " * 10]), "cv.pdf")
    assert doc.page_count == 2
    assert "First page" in doc.text and "Second page" in doc.text


def test_scanned_style_pdf_rejected_with_guidance():
    with pytest.raises(UnreadableDocumentError) as excinfo:
        load_from_bytes(make_pdf(["", ""]), "scan.pdf")
    assert "scanned" in excinfo.value.message.lower()
    assert "DOCX" in excinfo.value.user_message


def test_partially_blank_pdf_loads_with_warning_and_lower_quality():
    full = load_from_bytes(make_pdf([ACCOUNTANT_RESUME]), "a.pdf")
    partial = load_from_bytes(make_pdf([ACCOUNTANT_RESUME, ""]), "b.pdf")
    assert any("no extractable text" in w for w in partial.warnings)
    assert partial.quality_score < full.quality_score


def test_password_protected_pdf_rejected():
    with pytest.raises(UnreadableDocumentError) as excinfo:
        load_from_bytes(make_pdf([ACCOUNTANT_RESUME], password="secret"), "locked.pdf")
    assert "password" in excinfo.value.message.lower()


def test_corrupt_pdf_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"%PDF-1.7 truncated garbage", "bad.pdf")


def test_non_pdf_content_with_pdf_extension_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"just text pretending to be a pdf", "fake.pdf")


# --- File-level validation --------------------------------------------------------------


@pytest.mark.parametrize("filename", ["photo.png", "sheet.xlsx", "archive.zip", "noextension"])
def test_unsupported_types_rejected(filename):
    with pytest.raises(UnsupportedFileTypeError):
        load_from_bytes(b"data", filename)


def test_legacy_doc_gets_specific_guidance():
    with pytest.raises(UnsupportedFileTypeError) as excinfo:
        load_from_bytes(b"data", "old.doc")
    assert "DOCX" in excinfo.value.user_message


def test_extension_matching_is_case_insensitive():
    assert load_from_bytes(ACCOUNTANT_RESUME.encode(), "RESUME.TXT").source_type is DocumentSource.TXT


def test_empty_file_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"", "r.txt")


def test_oversized_file_rejected():
    limits = InputLimits(max_file_size_mb=1)
    with pytest.raises(DocumentError) as excinfo:
        load_from_bytes(b"a" * (1024 * 1024 + 1), "big.txt", limits)
    assert "limit" in excinfo.value.message


def test_whitespace_only_file_rejected():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"  \n\n\t  ", "blank.txt")


# --- load_from_path ---------------------------------------------------------------------


def test_load_from_path(tmp_path):
    path = tmp_path / "resume.txt"
    path.write_text(ACCOUNTANT_RESUME, encoding="utf-8")
    doc = load_from_path(path)
    assert doc.filename == "resume.txt"
    assert "Senior Accountant" in doc.text


def test_load_from_missing_path(tmp_path):
    with pytest.raises(UnreadableDocumentError):
        load_from_path(tmp_path / "missing.txt")


def test_same_content_in_every_format_gives_the_same_text():
    txt = load_from_bytes(ACCOUNTANT_RESUME.encode(), "r.txt")
    docx = load_from_bytes(make_docx(ACCOUNTANT_RESUME.split("\n")), "r.docx")
    assert " ".join(txt.text.split()) == " ".join(docx.text.split())