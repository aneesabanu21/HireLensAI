# HireLens AI

Evidence-based resume-to-job-description match scoring for the Thinkbridge AI Hiring
Intelligence Challenge (Assignment 2).

HireLens AI reads a job description and a resume, compares them using the evidence in the
text, and produces an explainable score out of 100, a recruiter recommendation
(SHORTLIST, HUMAN REVIEW, HOLD or REJECT), interview questions and a downloadable report.
It works for any profession: it has no built-in list of jobs, industries or skills.

> **HireLens AI is decision support.** A person makes every hiring decision.

## What you get

| Stage | What the app produces |
|---|---|
| 1. Resume extraction | Skills, work experience, education, certifications, achievements, employment timeline, with confidence notes |
| 2. Job analysis | Must-have and nice-to-have requirements, responsibilities, seniority, experience expectations, hard constraints, evidence expected |
| 3. Match scoring | Score out of 100 in six weighted components, each with a written explanation |
| 4. Recruiter decision | Strengths, partial matches, missing evidence, uncertainties, concerns, and a recommendation with its rules and justification |
| 5. Interview guidance | Questions based on the candidate's own resume and on evidence still to be verified, with what a strong answer should show |
| Report | Word and Markdown reports, plus a JSON data export |

### Scoring weights

Must-have skills 30 · Relevant experience 25 · Domain / problem fit 15 ·
Evidence of impact 15 · Nice-to-have skills 10 · Stability / practical constraints 5.

The recommendation is **never** decided by the score alone. It also depends on must-have
coverage, hard constraints, extraction confidence and contradictions in the resume.

## Installation

Requires Python 3.13 on Windows, macOS or Linux.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (cmd)
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Optional: create a local configuration (never commit .env)
copy .env.example .env        # Windows
cp .env.example .env          # macOS / Linux
```

The app runs without a `.env` file.

## Run the app

```bash
python -m streamlit run app.py
```

Then either pick a fictional example from the dropdown, paste your own text, or upload a
PDF, DOCX or TXT file for the resume and the job description, and click **Analyse
candidate**. Ready-made files to upload are in `samples/resumes` and `samples/jds`.

## Run the tests

```bash
python -m pytest tests/ -v
```

## Processing engines

| Engine (`HIRELENS_PROVIDER`) | What it does | Setup |
|---|---|---|
| `rule_based` (default) | Deterministic text analysis. Clearly labelled, never described as AI. | None |
| `local_embedding` | Adds semantic similarity to evidence matching using a Sentence Transformers model that runs on your computer. Extraction and job analysis stay rule-based. Not generative AI. | `python -m pip install -r requirements-embeddings.txt` (the model downloads once on first use) |
| `thinkbridge_ai` | Thinkbridge-supplied AI model. **Not implemented yet**: its authentication and request format have not been confirmed. | Not available |

Choose the engine in the app sidebar or with `HIRELENS_PROVIDER` in `.env`. If the chosen
engine cannot run, the app falls back to the rule-based engine and says so in the result
banner and in the report. Every result names the engine that produced it.

## Fairness, privacy and reliability

- Names, contact details and labelled personal fields (age, gender, marital status,
  religion, caste, nationality) are removed **before** analysis, and are never used for
  scoring. The test suite checks that changing them does not change the assessment.
- Employment gaps are reported as neutral facts and are never scored.
- "Not evidenced" means the resume does not show a requirement. It never says the
  candidate cannot do it.
- Every quoted piece of evidence comes from the resume text and is checked against it.
- Repeating keywords adds no credit: lists and keyword lines never count as demonstrated work.
- Documents are processed in memory. The app does not store them.
- No availability, salary, references or background-check results are assumed or invented.

## Sample inputs and outputs

| Folder | Contents |
|---|---|
| `samples/resumes/` | 12 fictional resumes (7 professions, plus keyword-stuffed, incomplete, contradictory-dates and different-layout cases) |
| `samples/jds/` | 9 fictional job descriptions, including a deliberately sparse one |
| `samples/expected_outputs/` | For 13 pairings: a full Markdown report and a JSON summary |

All people, companies and contact details are invented. To regenerate the outputs after an
intentional change: `python scripts/generate_expected_outputs.py`. A test fails if the
stored outputs and a fresh run disagree.

A 10-minute demonstration plan is in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).

## Project layout

```
app.py                      Streamlit application
hirelens/
  config.py, enums.py, errors.py, schemas.py   Configuration, shared types, validated data models
  ingestion/                PDF / DOCX / TXT loading and text-quality checks
  privacy/                  Redaction of personal details before analysis
  nlp/                      Text utilities, similarity, timeline, keyword-stuffing detection
  core/                     Resume extractor, job analyzer, evidence matcher, scoring engine,
                            decision engine, interview generator, pipeline
  providers/                Rule-based, local-embedding and (future) Thinkbridge providers
  reporting/                Word and Markdown report builders
  ui/                       Streamlit components, charts, sample data
samples/                    Sample resumes, job descriptions and expected outputs
scripts/                    Sample output generator
tests/                      Automated tests
docs/DEMO_SCRIPT.md         Demonstration plan
```

## Known limitations

- **Wording-based matching.** The default engine compares wording, with simple handling of
  common verbs. Equivalent work described in very different words can be missed, and some
  clear matches are classed as "partially demonstrated". Example: "Experience writing
  automated tests" against "Wrote unit and integration tests" is only a partial match. A
  strong candidate can therefore land on HOLD or HUMAN REVIEW instead of SHORTLIST. The
  local embedding engine is meant to reduce this, but its similarity thresholds have not
  been calibrated on real models and resumes yet.
- **General terms versus specific tools.** "Proficiency with spreadsheets" is not linked to
  "Excel" in a skills list, and acronyms are not expanded (for example ACLS and Advanced
  Cardiac Life Support).
- **Qualifications.** "CPA, ACCA or equivalent" is not matched to a different but equivalent
  qualification such as a chartered accountant title. Such items are left for a person.
- **Unverified constraints.** A licence or similar hard requirement that the resume does not
  state sends the candidate to HUMAN REVIEW. The tool never assumes a licence is missing.
- **Redaction is pattern based.** Labelled fields and contact details are removed. Personal
  details written as free text (for example "Female, 29 years old" with no label) may remain
  in the text. They are not used for scoring.
- **Scanned documents.** Image-only PDFs have no text layer and are rejected. There is no OCR.
- **Two-column layouts.** Resumes laid out in columns may be read in the wrong order by the
  PDF reader. Check the extraction preview.
- **English only.**
- **Years of experience** are counted from the dates stated in the resume. Overlapping roles
  are flagged, not resolved.
- **No Thinkbridge model yet.** It will be added once its authentication and request format
  are confirmed. Nothing in the app currently calls an external service.

## Possible future improvements

- Thinkbridge AI provider, with validation of every model response before use.
- Calibrated embedding thresholds, checked against a labelled set of resumes.
- Skill and qualification equivalence (acronyms, tool-to-category links, "or equivalent").
- OCR for scanned resumes and better column handling.
- PDF export of the report.
- Reviewer feedback capture, to measure agreement between the tool and recruiters.
- More languages.