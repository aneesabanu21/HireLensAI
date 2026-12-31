"""Load PDF, DOCX, TXT and pasted text into :class:`~hirelens.schemas.DocumentText`.

Rules:

* Failures are explicit. A scanned PDF, corrupted file or password-protected
  document raises a clear error asking for another format; partial text is never
  silently scored as if it were the whole document.
* Partial extraction (for example one blank PDF page) succeeds but is reported in
  ``DocumentText.warnings`` and lowers ``quality_score``.
* No OCR is performed. Image-only documents are rejected with guidance.
"""

import codecs
import io
import re
import unicodedata
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pymupdf
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from hirelens.config import INPUT_LIMITS, InputLimits
from hirelens.enums import DocumentSource
from hirelens.errors import (
    DocumentError,
    HireLensError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from hirelens.ingestion.text_quality import assess_text_quality
from hirelens.schemas import DocumentText

_MIN_CHARS_FOR_NON_EMPTY_PAGE = 20
_REMOVED_INVISIBLES = dict.fromkeys(map(ord, "\u200b\u2060\ufeff\u00ad"), None)


# --- Text normalisation ------------------------------------------------------


def normalize_text(text: str) -> str:
    """Normalise extracted text without changing its meaning.

    Applies Unicode NFKC (fixes ligatures and non-breaking spaces), removes
    invisible characters and control codes, unifies line endings and collapses
    runs of spaces and blank lines.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_REMOVED_INVISIBLES)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc")
    text = text.replace("\t", " ")
    text = re.sub(r"[ ]{2,}", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --- Format readers (each returns raw text, page count, warnings) -----------------


def _read_pdf(data: bytes) -> tuple[str, int, int, list[str]]:
    if not data.lstrip().startswith(b"%PDF"):
        raise UnreadableDocumentError(
            "The file has a .pdf extension but is not a valid PDF.",
            hint="Please re-export the document or upload it in another format.",
        )
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # parser errors vary by failure mode
        raise UnreadableDocumentError(
            "The PDF could not be opened; it may be corrupted.",
            hint="Please re-export the document or upload it in another format.",
        ) from exc

    with doc:
        if doc.needs_pass:
            raise UnreadableDocumentError(
                "The PDF is password-protected.",
                hint="Please remove the password or upload an unprotected copy.",
            )
        page_count = doc.page_count
        pages: list[str] = []
        empty_pages = 0
        try:
            for page in doc:
                page_text = page.get_text("text")
                if len(page_text.strip()) < _MIN_CHARS_FOR_NON_EMPTY_PAGE:
                    empty_pages += 1
                pages.append(page_text)
        except Exception as exc:
            raise UnreadableDocumentError(
                "Text could not be read from the PDF.",
                hint="Please upload the document in another format.",
            ) from exc

    if page_count == 0 or empty_pages == page_count:
        raise UnreadableDocumentError(
            "No readable text was found in the PDF. It may be a scanned image.",
            hint="OCR is not supported. Please upload a text-based PDF, DOCX or TXT version, "
            "or paste the text directly.",
        )
    return "\n\n".join(pages), page_count, empty_pages, []


def _iter_block_text(parent, container) -> Iterator[str]:
    """Yield paragraph and table text in document order (tables are common in resumes)."""
    for child in container.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent).text
        elif child.tag == qn("w:tbl"):
            table = Table(child, parent)
            for row in table.rows:
                seen: set[object] = set()
                for cell in row.cells:
                    if cell._tc in seen:  # merged cells repeat
                        continue
                    seen.add(cell._tc)
                    yield from _iter_block_text(cell, cell._tc)


def _read_docx(data: bytes) -> tuple[str, list[str]]:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise UnreadableDocumentError(
            "The file has a .docx extension but is not a valid Word document.",
            hint="Please re-save it as DOCX or PDF.",
        )
    try:
        document = Document(io.BytesIO(data))
        text = "\n".join(_iter_block_text(document, document.element.body))
        has_text_boxes = bool(document.element.body.xpath(".//w:txbxContent"))
    except Exception as exc:
        raise UnreadableDocumentError(
            "The Word document could not be opened; it may be corrupted.",
            hint="Please re-save it as DOCX or PDF.",
        ) from exc

    warnings: list[str] = []
    if has_text_boxes:
        warnings.append(
            "The document contains text boxes. Text inside them may be missing from the "
            "extraction; please check the preview."
        )
    return text, warnings


def _read_txt(data: bytes) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig"), warnings
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16"), warnings
    if b"\x00" in data:
        raise UnreadableDocumentError(
            "The text file appears to contain binary data.",
            hint="Please upload a plain-text, DOCX or PDF version.",
        )
    try:
        return data.decode("utf-8"), warnings
    except UnicodeDecodeError:
        pass
    try:
        text = data.decode("cp1252")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    warnings.append("The file was not UTF-8; its text encoding was guessed. Check for odd characters.")
    return text, warnings


# --- Public API --------------------------------------------------------------------


def _build_document(
    raw_text: str,
    source: DocumentSource,
    filename: str | None,
    page_count: int | None,
    empty_pages: int,
    extra_warnings: list[str],
) -> DocumentText:
    text = normalize_text(raw_text)
    if not text:
        raise UnreadableDocumentError(
            "No readable text could be extracted from this document.",
            hint="Please upload a text-based PDF, DOCX or TXT version, or paste the text directly.",
        )
    report = assess_text_quality(text, page_count=page_count, empty_pages=empty_pages)
    return DocumentText(
        text=text,
        source_type=source,
        filename=filename,
        page_count=page_count,
        quality_score=report.score,
        warnings=[*extra_warnings, *report.warnings],
    )


def load_pasted_text(text: str) -> DocumentText:
    """Wrap pasted text as a :class:`DocumentText` (normalised and quality-checked)."""
    if not text or not text.strip():
        raise UnreadableDocumentError(
            "No text was provided.", hint="Please paste the text or upload a file."
        )
    return _build_document(text, DocumentSource.PASTED, None, None, 0, [])


def load_from_bytes(
    data: bytes, filename: str, limits: InputLimits = INPUT_LIMITS
) -> DocumentText:
    """Read an uploaded file's bytes. The extension decides the parser.

    Raises:
        UnsupportedFileTypeError: Unsupported extension (including legacy ``.doc``).
        DocumentError: File is larger than the configured limit.
        UnreadableDocumentError: Empty, corrupted, password-protected or scanned file.
    """
    suffix = Path(filename).suffix.lower()
    if suffix == ".doc":
        raise UnsupportedFileTypeError(
            "Legacy .doc files are not supported.",
            hint="Please save the file as DOCX or PDF and upload it again.",
        )
    if suffix not in limits.supported_extensions:
        allowed = ", ".join(limits.supported_extensions)
        raise UnsupportedFileTypeError(
            f"Files of type '{suffix or 'unknown'}' are not supported.",
            hint=f"Please upload one of: {allowed}.",
        )
    if not data:
        raise UnreadableDocumentError("The file is empty.")
    if len(data) > limits.max_file_size_bytes:
        raise DocumentError(
            f"The file is larger than the {limits.max_file_size_mb} MB limit.",
            hint="Please upload a smaller file or paste the text directly.",
        )

    try:
        if suffix == ".pdf":
            text, pages, empty, warnings = _read_pdf(data)
            return _build_document(text, DocumentSource.PDF, filename, pages, empty, warnings)
        if suffix == ".docx":
            text, warnings = _read_docx(data)
            return _build_document(text, DocumentSource.DOCX, filename, None, 0, warnings)
        text, warnings = _read_txt(data)
        return _build_document(text, DocumentSource.TXT, filename, None, 0, warnings)
    except HireLensError:
        raise
    except Exception as exc:  # last-resort guard so the UI always gets a clear message
        raise UnreadableDocumentError(
            "The document could not be read.",
            hint="Please try another format or paste the text directly.",
        ) from exc


def load_from_path(path: str | Path, limits: InputLimits = INPUT_LIMITS) -> DocumentText:
    """Read a file from disk (used by tests, samples and scripts)."""
    file_path = Path(path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise UnreadableDocumentError(
            f"The file '{file_path.name}' could not be read.",
            hint="Check that the file exists and is not open in another program.",
        ) from exc
    return load_from_bytes(data, file_path.name, limits)