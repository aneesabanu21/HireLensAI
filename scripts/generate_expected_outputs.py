"""Regenerate the sample outputs in ``samples/expected_outputs``.

Usage (from the project root):

    python scripts/generate_expected_outputs.py

For each sample pair this writes a readable report (``.md``) and a compact summary
(``.json``). The date is pinned so the files are reproducible. ``tests/test_sample_outputs.py``
compares the summaries with a fresh run, so a change in scoring behaviour is noticed.
Re-run this script, and review the difference, after an intentional change.
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hirelens.core.pipeline import assess_texts  # noqa: E402
from hirelens.reporting import build_markdown_report  # noqa: E402

PINNED_DATE = date(2026, 12, 21)
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "expected_outputs"

PAIRS = [
    ("software_engineer", "software_engineer"),
    ("civil_engineer", "civil_engineer"),
    ("hr_manager", "hr_manager"),
    ("accountant", "accountant"),
    ("sales", "sales"),
    ("nurse", "nurse"),
    ("teacher", "teacher"),
    ("marketing_matching", "marketing"),
    ("marketing_stuffed", "marketing"),
    ("incomplete", "accountant"),
    ("contradictory_dates", "sales"),
    ("software_junior_alt_layout", "software_engineer"),
    ("software_engineer", "sparse"),
]


def pair_name(resume: str, job: str) -> str:
    return f"{resume}__vs__{job}"


def run_pair(resume: str, job: str):
    resume_text = (SAMPLES / "resumes" / f"{resume}.txt").read_text(encoding="utf-8")
    job_text = (SAMPLES / "jds" / f"{job}.txt").read_text(encoding="utf-8")
    return assess_texts(resume_text, job_text, today=PINNED_DATE)


def summarise(result) -> dict:
    """The stable, reviewable facts of a result (no timestamps or timings)."""
    return {
        "total_score": round(result.score_card.total_score, 1),
        "recommendation": result.recommendation.label.value,
        "triggered_rules": list(result.recommendation.triggered_rules),
        "components": {
            c.component.value: round(c.raw_score, 1) for c in result.score_card.components
        },
        "evidence": {m.requirement_id: m.classification.value for m in result.evidence_matches},
        "processing_mode": result.processing.mode.value,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for resume, job in PAIRS:
        result = run_pair(resume, job)
        name = pair_name(resume, job)
        (OUT / f"{name}.json").write_text(
            json.dumps(summarise(result), indent=2) + "\n", encoding="utf-8"
        )
        (OUT / f"{name}.md").write_bytes(build_markdown_report(result))
        print(f"{name}: {result.score_card.total_score:.1f}  {result.recommendation.label.value}")


if __name__ == "__main__":
    main()