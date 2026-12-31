"""Downloadable recruitment assessment reports (Markdown and DOCX)."""

from hirelens.reporting.docx_report import build_docx_report
from hirelens.reporting.markdown_report import build_markdown_report
from hirelens.reporting.report_model import Report, build_report

__all__ = ["Report", "build_docx_report", "build_markdown_report", "build_report"]