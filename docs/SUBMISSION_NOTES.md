# HireLens AI - submission notes

Assignment 2: Resume-to-JD Match Scorer (Thinkbridge AI Hiring Intelligence Challenge).

## Decision the tool supports

Whether a recruiter should shortlist a candidate, hold them, reject them, or look at them
more closely, with the evidence behind that decision, and which questions to ask at interview.
A person makes the final decision.

## Models and their roles

| Engine | Status | Role | Why |
|---|---|---|---|
| Rule-based (default) | Working | Resume extraction, job analysis, evidence matching, and all scoring and decision rules | Deterministic, reproducible and explainable. Every result is labelled "not AI-generated". |
| Local embedding, `sentence-transformers/all-MiniLM-L6-v2` | Working (optional install) | Semantic evidence matching: finds equivalent work described in different words. Not generative AI | Runs on the user's computer, so resume text is never sent to a service. Thresholds are starting values and have not been calibrated on real resumes. |
| Thinkbridge-supplied model | **Not connected** | Planned role: classify, for each requirement, whether quoted resume evidence demonstrates it | See below. |

### Thinkbridge model: status and evidence

- Endpoint: `https://he-hiring-resource.services.ai.azure.com/providers/microsoft/v1/systemone`.
  This matches Microsoft's documented route for the Microsoft-Decision-1 / 1.1 models.
- A test call with the supplied key was refused with HTTP 403 and this message:
  `AuthenticationTypeDisabled: Key based authentication is disabled for this resource.`
  This happened for both the `api-key` header and `Authorization: Bearer`. A call with no key
  returns 401, so the address is reachable and correct.
- Microsoft's own example for this model authenticates with a Microsoft Entra ID token, which
  suggests the resource needs identity-based access instead of the key.
- The issue has been reported to Thinkbridge. No answer had been received at submission time.
- The model returns calibrated probabilities for multiple-choice answers and does not write
  explanations. That is why its planned role is evidence classification only, with all
  explanations produced by HireLens from the quoted evidence.
- The reproducible test is `python scripts/probe_thinkbridge.py --post-test`. It sends one
  made-up sentence, no candidate data, and never prints the key.

Nothing in the application calls this model, and no output claims that it did.

## How the structured output is protected

All results are validated data models. Every quoted piece of evidence is checked against the
resume text. If a provider returns something malformed, the app falls back to the labelled
rule-based engine and says so.

## Sample inputs and outputs

`samples/resumes`, `samples/jds` and `samples/expected_outputs` (13 pairings, each with a full
Markdown report and a JSON summary). A test fails if the outputs change unexpectedly.

## Run it

```
python -m pip install -r requirements.txt
python -m pytest tests/ -v
python -m streamlit run app.py
```

## Known limitations

See the README. The most important: the default engine matches wording, so a strong candidate
can be rated lower than deserved (HOLD or HUMAN REVIEW instead of SHORTLIST); the Thinkbridge
model is not connected; personal details written as free text may escape redaction (they are
still not used for scoring).

## Next steps with another day

1. Connect the Thinkbridge model once authentication is sorted out, using it to classify
   evidence per requirement with a validated response.
2. Calibrate the embedding thresholds on a labelled set of resumes.
3. Add skill and qualification equivalence (acronyms, "or equivalent").