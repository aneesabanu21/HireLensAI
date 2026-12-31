# HireLens AI - 10 minute demonstration plan

Before starting: `python -m streamlit run app.py`, browser open, sidebar visible. Use
only the fictional samples. Keep `samples/expected_outputs/` open as a back-up.

## 1. The problem and the approach (1 min)

- Resume keyword matching rewards keyword stuffing and misses equivalent wording.
- HireLens AI scores *evidence*: each requirement is compared with what the resume shows,
  and every result can be traced to a quoted sentence.
- It supports a recruiter. It does not decide.

## 2. A strong match (2 min)

1. Choose the example **Healthcare administration**, click **Analyse candidate**.
2. **Summary tab:** recommendation, score, strengths, missing evidence, uncertainties.
   Point out that the score is not the only input to the recommendation.
3. **Candidate profile tab:** the banner shows the personal details that were removed
   before analysis.
4. **Evidence tab:** each requirement with its quoted resume evidence, source section and
   confidence. Open "Evidence detail".

## 3. Equivalent wording (1 min)

1. Choose **Reporting: equivalent wording**.
2. In the Evidence tab, find "Create reports, dashboards and data visualizations". The
   resume says "Developed Power BI dashboards to visualize organizational data". Different
   words, recognised as evidence.

## 4. Keyword stuffing (1 min)

1. Choose **Marketing: keyword-stuffed resume**.
2. The skills line repeats the job's keywords, and the work described shows little real marketing activity.
3. Show the stuffing warning, the low score and that nothing is "demonstrated".

## 5. Another profession (1 min)

Upload `samples/resumes/civil_engineer.txt` and `samples/jds/civil_engineer.txt` with the
upload option. Same app, no configuration. Optionally repeat with `nurse` to show the
licence being flagged for verification rather than assumed missing.

## 6. Uncertain and contradictory information (1 min)

Upload `samples/resumes/contradictory_dates.txt` with `samples/jds/sales.txt`. The end date
precedes the start date, so the recommendation is HUMAN REVIEW and the contradiction is
listed. Then `samples/resumes/incomplete.txt` with `samples/jds/accountant.txt`: little
information leads to HUMAN REVIEW, not rejection.

## 7. Score breakdown and interview guide (1 min)

- **Score breakdown tab:** the six weighted components with explanations and any limits
  applied (for example nice-to-have skills cannot make up for missing essentials).
- **Interview guide tab:** questions based on this candidate's work and on evidence still to
  be verified, with what a strong answer should show.

## 8. Report and engines (1 min)

- **Export tab:** download the Word report. Show the sections and the disclaimer.
- Sidebar: the three engines and their status. Explain that rule-based results are labelled
  as such and the local embedding engine adds semantic matching.
- Thinkbridge model, say this plainly: "We called the supplied endpoint and it answered, but
  it refuses our key: `Key based authentication is disabled for this resource`. We reported
  it and could not get a reply in time, so the model is not connected and nothing here claims
  it is. Its planned role is classifying evidence per requirement." Show
  `python scripts/probe_thinkbridge.py --post-test` output if asked. Details are in
  `docs/SUBMISSION_NOTES.md`.

## 9. Fairness, testing and limits (1 min)

- Personal details are removed before analysis, and a test proves that changing them does
  not change the score.
- The test suite covers seven professions, stuffing, incomplete and contradictory resumes,
  three file formats and the fallback behaviour.
- Be upfront about the limits in the README: wording-based matching can under-rate strong
  candidates, and the embedding thresholds are not yet calibrated.

## Likely questions

- **Is it AI?** The default engine is deterministic rules and says so. The embedding engine
  is a local similarity model, not generative AI. The Thinkbridge model is not connected: its
  resource rejects key authentication (see step 8).
- **Could it be biased?** Protected details are removed before analysis, are not scored, and
  the tests check identical results when only those details differ. Redaction is pattern
  based, which is listed as a limitation.
- **Why HUMAN REVIEW so often?** By design, unclear evidence, unverified hard requirements,
  and contradictions go to a person instead of being scored away.