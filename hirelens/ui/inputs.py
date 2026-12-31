"""Turn pasted text or uploaded files into documents, and build extraction previews."""

from typing import Protocol

from hirelens.errors import UnreadableDocumentError
from hirelens.ingestion.document_loader import load_from_bytes, load_pasted_text
from hirelens.privacy.redaction import redact_text
from hirelens.schemas import DocumentText

PREVIEW_CHARS = 3000


class UploadedLike(Protocol):
    """The part of Streamlit's UploadedFile that the app relies on."""

    name: str

    def getvalue(self) -> bytes: ...


def load_document(*, pasted_text: str = "", upload: UploadedLike | None = None) -> DocumentText:
    """Load one document. An upload takes precedence over pasted text."""
    if upload is not None:
        return load_from_bytes(upload.getvalue(), upload.name)
    if pasted_text and pasted_text.strip():
        return load_pasted_text(pasted_text)
    raise UnreadableDocumentError(
        "No text was provided.", hint="Please paste the text or upload a file."
    )


def resume_preview(document: DocumentText, limit: int = PREVIEW_CHARS) -> tuple[str, list[str]]:
    """Redacted preview text and the categories removed.

    The preview shows what the analysis will see: contact details and labelled
    personal fields are already replaced with placeholders.
    """
    result = redact_text(document.text)
    text = result.text
    if len(text) > limit:
        text = text[:limit].rstrip() + "\n[preview truncated]"
    return text, result.categories


def document_summary(document: DocumentText) -> dict[str, str]:
    summary = {
        "Source": document.source_type.value.upper(),
        "Characters": f"{len(document.text):,}",
        "Extraction quality": f"{document.quality_score:.0%}",
    }
    if document.page_count:
        summary["Pages"] = str(document.page_count)
    return summary