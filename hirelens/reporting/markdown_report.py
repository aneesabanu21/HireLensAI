"""Markdown writer for the assessment report."""

from hirelens.reporting.report_model import Block, Report, build_report
from hirelens.schemas import AssessmentResult


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _render_block(block: Block) -> list[str]:
    if block.kind == "paragraph":
        return [block.text, ""]
    if block.kind == "note":
        return [f"*{block.text}*", ""]
    if block.kind == "bullets":
        return [*(f"- {item}" for item in block.items), ""]
    lines = [
        "| " + " | ".join(_cell(h) for h in block.headers) + " |",
        "|" + "|".join("---" for _ in block.headers) + "|",
        *("| " + " | ".join(_cell(c) for c in row) + " |" for row in block.rows),
        "",
    ]
    return lines


def render_markdown(report: Report) -> str:
    lines = [f"# {report.title}", "", f"*{report.subtitle}*", ""]
    for section in report.sections:
        lines += [f"## {section.title}", ""]
        for block in section.blocks:
            lines += _render_block(block)
    return "\n".join(lines).rstrip() + "\n"


def build_markdown_report(result: AssessmentResult) -> bytes:
    return render_markdown(build_report(result)).encode("utf-8")