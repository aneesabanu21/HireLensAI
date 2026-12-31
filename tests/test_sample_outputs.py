"""Regression test: sample inputs must keep producing the stored sample outputs."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "generate_expected_outputs", ROOT / "scripts" / "generate_expected_outputs.py"
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


@pytest.mark.parametrize(("resume", "job"), gen.PAIRS, ids=[gen.pair_name(*p) for p in gen.PAIRS])
def test_sample_output_matches_stored_summary(resume, job):
    stored_path = gen.OUT / f"{gen.pair_name(resume, job)}.json"
    assert stored_path.exists(), "Run: python scripts/generate_expected_outputs.py"
    stored = json.loads(stored_path.read_text(encoding="utf-8"))
    fresh = gen.summarise(gen.run_pair(resume, job))
    assert fresh == stored, (
        "Sample output changed. If the change is intended, run "
        "'python scripts/generate_expected_outputs.py' and review the difference."
    )


def test_every_sample_file_is_used_by_a_pair():
    used_resumes = {r for r, _ in gen.PAIRS}
    used_jobs = {j for _, j in gen.PAIRS}
    on_disk_resumes = {p.stem for p in (gen.SAMPLES / "resumes").glob("*.txt")}
    on_disk_jobs = {p.stem for p in (gen.SAMPLES / "jds").glob("*.txt")}
    assert on_disk_resumes <= used_resumes
    assert on_disk_jobs <= used_jobs