"""Word (.docx) writer for the assessment report."""

import io

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

from hirelens.reporting.report_model import Block, Report, build_report
from hirelens.schemas import AssessmentResult

_GREY = RGBColor(0x55, 0x5F, 0x6B)


def _add_block(doc: Document, block: Block) -> None:
    if block.kind == "paragraph":
        doc.add_paragraph(block.text)
    elif block.kind == "note":
        run = doc.add_paragraph().add_run(block.text)
        run.italic = True
        run.font.color.rgb = _GREY
    elif block.kind == "bullets":
        for item in block.items:
            doc.add_paragraph(item, style="List Bullet")
    else:
        table = doc.add_table(rows=1, cols=len(block.headers))
        table.style = "Light Grid Accent 1"
        for cell, header in zip(table.rows[0].cells, block.headers, strict=True):
            cell.text = ""
            cell.paragraphs[0].add_run(header).bold = True
        for row in block.rows:
            cells = table.add_row().cells
            for cell, value in zip(cells, row, strict=True):
                cell.text = value
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(8.5)
        doc.add_paragraph()


def render_docx(report: Report) -> bytes:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    title = doc.add_heading(report.title, level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    sub = doc.add_paragraph().add_run(report.subtitle)
    sub.italic = True
    sub.font.color.rgb = _GREY

    for section in report.sections:
        doc.add_heading(section.title, level=1)
        for block in section.blocks:
            _add_block(doc, block)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def build_docx_report(result: AssessmentResult) -> bytes:
    return render_docx(build_report(result))