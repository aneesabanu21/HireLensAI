"""Tests for hirelens.nlp: stemmer, lexicon, text_utils and similarity."""

import pytest

from hirelens.enums import ResumeSection
from hirelens.nlp import lexicon
from hirelens.nlp.similarity import (
    build_idf,
    compare,
    compare_tokens,
    idf_for_passages,
    rank_evidence,
    tfidf_cosine,
)
from hirelens.nlp.stemmer import stem
from hirelens.nlp.text_utils import (
    content_tokens,
    find_quantities,
    has_action_verb,
    has_quantification,
    is_descriptive_sentence,
    is_list_like,
    ngrams,
    segment_sections,
    semantic_tokens,
    split_lines,
    split_sentences,
    strip_redaction_markers,
    tokenize,
)

# =============================================================================
# Stemmer
# =============================================================================

PORTER_REFERENCE = {
    "caresses": "caress", "ponies": "poni", "ties": "ti", "cats": "cat", "feed": "feed",
    "agreed": "agre", "plastered": "plaster", "motoring": "motor", "sing": "sing",
    "conflated": "conflat", "troubled": "troubl", "sized": "size", "hopping": "hop",
    "tanned": "tan", "falling": "fall", "hissing": "hiss", "fizzed": "fizz",
    "failing": "fail", "filing": "file", "happy": "happi", "sky": "sky",
    "relational": "relat", "conditional": "condit", "rational": "ration",
    "valenci": "valenc", "digitizer": "digit", "operator": "oper", "feudalism": "feudal",
    "decisiveness": "decis", "hopefulness": "hope", "callousness": "callous",
    "formaliti": "formal", "sensitiviti": "sensit", "sensibiliti": "sensibl",
    "triplicate": "triplic", "formative": "form", "formalize": "formal",
    "electriciti": "electr", "electrical": "electr", "hopeful": "hope", "goodness": "good",
    "revival": "reviv", "allowance": "allow", "inference": "infer", "airliner": "airlin",
    "gyroscopic": "gyroscop", "adjustable": "adjust", "defensible": "defens",
    "irritant": "irrit", "replacement": "replac", "adjustment": "adjust",
    "dependent": "depend", "adoption": "adopt", "communism": "commun", "activate": "activ",
    "effective": "effect", "probate": "probat", "rate": "rate", "cease": "ceas",
    "controll": "control", "roll": "roll",
}


@pytest.mark.parametrize(("word", "expected"), sorted(PORTER_REFERENCE.items()))
def test_stemmer_matches_porter_reference(word, expected):
    assert stem(word) == expected


def test_related_word_forms_share_a_stem():
    assert len({stem(w) for w in ("manage", "managing", "management", "manager", "managed")}) == 1
    assert len({stem(w) for w in ("report", "reports", "reporting", "reported")}) == 1
    assert stem("dashboards") == stem("dashboard")


@pytest.mark.parametrize("word", ["c++", "c#", "2021", "ab", "r", "café", "401k", "Excel"])
def test_unstemmable_tokens_pass_through(word):
    assert stem(word) == word


# =============================================================================
# Lexicon
# =============================================================================


def test_each_verb_belongs_to_one_synonym_group():
    verbs = [v for group in lexicon.VERB_GROUPS for v in group]
    assert len(verbs) == len(set(verbs))


def test_lexicon_contains_no_industry_vocabulary():
    industry_samples = {
        "python", "java", "sql", "excel", "tableau", "nurse", "nursing", "accountant",
        "accounting", "teacher", "welding", "pharmacy", "payroll", "marketing", "surgery",
    }
    everything = set(lexicon.STOPWORDS) | set(lexicon.BOILERPLATE) | set(lexicon.ACTION_VERBS)
    for group in lexicon.VERB_GROUPS:
        everything |= set(group)
    assert industry_samples.isdisjoint(everything)


def test_synonym_groups_map_stems_to_shared_markers():
    assert lexicon.canonical_token(stem("create")) == lexicon.canonical_token(stem("developed"))
    assert lexicon.canonical_token(stem("manage")) == lexicon.canonical_token(stem("supervising"))
    assert lexicon.canonical_token("dashboard") == "dashboard"


# =============================================================================
# Splitting
# =============================================================================


def test_split_lines_removes_bullets_and_blanks():
    text = "\u2022 Led a team\n\n- Cut costs\n1) Trained staff\n  * Planned rotas  "
    assert split_lines(text) == ["Led a team", "Cut costs", "Trained staff", "Planned rotas"]


def test_split_lines_can_merge_wrapped_lines():
    text = "Provided bedside care to patients on a busy surgical ward and\ntrained new graduates."
    assert split_lines(text) == [
        "Provided bedside care to patients on a busy surgical ward and",
        "trained new graduates.",
    ]
    assert split_lines(text, merge_wrapped=True) == [
        "Provided bedside care to patients on a busy surgical ward and trained new graduates."
    ]


def test_headings_are_not_merged_into_wrapped_text():
    text = "EXPERIENCE\nsupervised a team"
    assert split_lines(text, merge_wrapped=True) == ["EXPERIENCE", "supervised a team"]


def test_split_sentences_basic():
    text = "Managed a budget of 2.5 million. Reduced waste by 10%! Trained 5 staff."
    assert split_sentences(text) == [
        "Managed a budget of 2.5 million.",
        "Reduced waste by 10%!",
        "Trained 5 staff.",
    ]


def test_split_sentences_respects_abbreviations_and_initials():
    text = "Worked with Dr. Patel on trials, e.g. dosing studies. Reported to J. Smith daily."
    assert split_sentences(text) == [
        "Worked with Dr. Patel on trials, e.g. dosing studies.",
        "Reported to J. Smith daily.",
    ]


def test_each_bullet_is_its_own_sentence():
    assert split_sentences("\u2022 Led rota planning\n\u2022 Trained new starters") == [
        "Led rota planning",
        "Trained new starters",
    ]


# =============================================================================
# Tokens
# =============================================================================


def test_tokenize_keeps_symbol_suffixes_and_drops_redaction_markers():
    assert tokenize("C++ and C# for [REDACTED-NAME] 2021") == ["c++", "and", "c#", "for", "2021"]
    assert "[REDACTED-NAME]" not in strip_redaction_markers("Hello [REDACTED-NAME] world")


def test_content_tokens_drop_filler_and_stem():
    assert content_tokens("Strong experience in budgeting and forecasts") == ["budget", "forecast"]
    assert content_tokens("Proven ability to manage the clinics") == ["manag", "clinic"]


def test_content_tokens_drop_numbers_and_single_letters_but_keep_capital_r():
    assert content_tokens("Used R and a 2021 model 12") == ["R".lower(), "model"]


def test_content_tokens_without_stemming():
    assert content_tokens("Managing budgets", apply_stemming=False) == ["managing", "budgets"]


def test_semantic_tokens_unify_equivalent_action_verbs():
    assert semantic_tokens("built dashboards") == semantic_tokens("create dashboards")
    assert semantic_tokens("supervised nurses") == semantic_tokens("led nurses")
    assert semantic_tokens("built dashboards") != semantic_tokens("audited dashboards")


def test_ngrams():
    assert ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert ngrams(["a"], 2) == []
    assert ngrams(["a", "b"], 0) == []


# =============================================================================
# Quantification
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reduced costs by 20%", ["20%"]),
        ("Managed 12 staff", ["12"]),
        ("Saved $1.2M annually", ["$1.2M"]),
        ("Grew revenue 3x", ["3x"]),
        ("Raised \u20b95 lakh in donations", ["\u20b95 lakh"]),
        ("Served 1,500 customers", ["1,500"]),
    ],
)
def test_quantities_are_found(text, expected):
    assert find_quantities(text) == expected


def test_scale_words_count_as_quantification():
    assert has_quantification("Served hundreds of clients")
    assert has_quantification("Doubled the intake")


@pytest.mark.parametrize(
    "text",
    [
        "Joined in 2019",
        "Over 5 years of experience",
        "Born 12/05/1990",
        "1. Managed the budget",
        "Led the team through a restructure",
        "Worked from 09:30 daily",
    ],
)
def test_dates_durations_and_numbering_are_not_quantification(text):
    assert not has_quantification(text)


# =============================================================================
# Verbs and list shape (professions beyond IT)
# =============================================================================


@pytest.mark.parametrize(
    "text",
    [
        "Managed a team of five nurses",
        "Led the migration to a new rota",
        "Manage daily operations of the clinic",
        "Responsible for monthly payroll",
        "Taught secondary mathematics to 120 students",
        "Negotiated supplier contracts worth 2M",
    ],
)
def test_action_statements_are_detected(text):
    assert has_action_verb(text)


@pytest.mark.parametrize(
    "text",
    ["Registered Nurse", "Excel, SQL, Tableau", "Bachelor of Science in Biology", "Detail-oriented team player"],
)
def test_non_actions_are_not_detected(text):
    assert not has_action_verb(text)


@pytest.mark.parametrize(
    "line",
    [
        "Python, SQL, Excel",
        "Patient assessment, wound care, medication administration, triage",
        "Customer service",
        "Budgeting | Forecasting | Payroll | Audit",
        "Lesson planning; classroom management; assessment design",
    ],
)
def test_keyword_lists_are_list_like(line):
    assert is_list_like(line)


@pytest.mark.parametrize(
    "line",
    [
        "Managed budgets, led teams, trained staff",
        "Prepared monthly financial statements for twelve branches",
        "Led the team",
    ],
)
def test_clauses_are_not_list_like(line):
    assert not is_list_like(line)


@pytest.mark.parametrize(
    "text",
    [
        "Managed a team of five nurses on a surgical ward",
        "Prepared monthly financial statements for twelve branches",
        "Designed and delivered lesson plans for 120 students",
    ],
)
def test_described_work_is_descriptive(text):
    assert is_descriptive_sentence(text)


@pytest.mark.parametrize(
    "text",
    ["Excel, SQL, Tableau, Power BI, Python", "Registered Nurse, City Hospital", "Led the team"],
)
def test_lists_titles_and_fragments_are_not_descriptive(text):
    assert not is_descriptive_sentence(text)


# =============================================================================
# Section segmentation
# =============================================================================

RESUME = """Maria Costa Teacher
maria@example.com

Professional Summary
Primary school teacher with a love of reading.

EXPERIENCE
Class Teacher, Hill School, 2016 - 2022
Taught a class of 28 pupils.

Education
BEd, 2015

Skills:
Lesson planning, classroom management
"""


def test_segment_sections_splits_on_headings():
    sections = segment_sections(RESUME)
    kinds = [s.section for s in sections]
    assert kinds == [
        ResumeSection.UNKNOWN,
        ResumeSection.SUMMARY,
        ResumeSection.EXPERIENCE,
        ResumeSection.EDUCATION,
        ResumeSection.SKILLS,
    ]
    assert sections[0].heading is None and "maria@example.com" in sections[0].text
    assert "Taught a class of 28 pupils." in sections[2].lines


def test_segment_sections_without_headings_returns_one_unknown_block():
    sections = segment_sections("Just some text\nAnd more text")
    assert len(sections) == 1 and sections[0].section is ResumeSection.UNKNOWN


def test_segment_sections_empty_text():
    assert segment_sections("") == []


# =============================================================================
# Similarity
# =============================================================================


def test_paraphrased_requirement_is_recognised_as_covered():
    result = compare(
        "Create reports, dashboards and data visualizations.",
        "Developed Power BI dashboards to visualize organizational data and present actionable insights.",
    )
    assert result.score >= 0.8
    assert "dashboard" in result.matched_terms
    assert result.missing_terms == ()


def test_healthcare_paraphrase_scores_above_unrelated_text():
    requirement = "Monitor patient vital signs and administer medication."
    related = "Tracked patients' vitals every hour and gave medications on a 24-bed ward."
    unrelated = "Taught secondary mathematics to classes of thirty students."
    assert compare(requirement, related).score >= 0.5
    assert compare(requirement, related).score > compare(requirement, unrelated).score + 0.4


def test_finance_paraphrase_scores_above_unrelated_text():
    requirement = "Prepare monthly financial statements."
    related = "Prepared month-end financial reports for 12 branches."
    unrelated = "Cared for patients on a surgical ward."
    assert compare(requirement, related).score >= 0.3
    assert compare(requirement, unrelated).score < 0.1


def test_identical_text_scores_one_and_empty_scores_zero():
    text = "Supervise a warehouse team and schedule deliveries"
    assert compare(text, text).score == 1.0
    assert compare("", text).score == 0.0
    assert compare(text, "").score == 0.0
    assert compare("the and of", text).score == 0.0


def test_coverage_is_directional():
    requirement = "Manage budgets"
    filler = " ".join(f"{w}" for w in "alpha beta gamma delta epsilon zeta theta kappa sigma omega lambda orchid walrus pencil harbor quartz meadow falcon ember".split())
    long_evidence = "Managed annual budgets " + filler
    assert compare(requirement, long_evidence).token_coverage == 1.0
    assert compare(long_evidence, requirement).token_coverage < 0.2


def test_phrase_proximity_rewards_clustered_terms():
    requirement = "financial statement preparation"
    together = "Handled financial statement preparation each quarter."
    scattered = "Financial controls. " + "Other work happened here. " * 3 + "Statement review. " + "More work. " * 3 + "Preparation."
    assert compare(requirement, together).phrase_coverage > compare(requirement, scattered).phrase_coverage


def test_idf_weights_rare_terms_more():
    neg = semantic_tokens("negotiate")[0]
    idf = {neg: 1.0, "vendor": 3.0, "contract": 3.0}
    requirement = "negotiate vendor contracts"
    only_verb = compare(requirement, "Negotiated pricing", idf)
    nouns = compare(requirement, "Managed vendor contracts", idf)
    assert nouns.token_coverage > only_verb.token_coverage


def test_build_idf_gives_common_terms_less_weight():
    idf = build_idf([["a", "common"], ["b", "common"], ["c", "common"], ["d", "rare"]])
    assert idf["rare"] > idf["common"]
    assert all(value >= 1.0 for value in idf.values())


def test_idf_for_passages_uses_semantic_tokens():
    idf = idf_for_passages(["Managed rotas", "Managed ledgers", "Audited accounts"])
    assert set(idf) >= {"rota", "ledger", "account"}


def test_compare_tokens_handles_empty_inputs():
    assert compare_tokens([], ["a"]).score == 0.0
    assert compare_tokens(["a"], []).missing_terms == ("a",)


def test_rank_evidence_orders_best_first_and_limits():
    requirement = "Train new staff and monitor safety procedures"
    candidates = [
        "Enjoys hiking and photography.",
        "Trained new staff on safety procedures.",
        "Monitored the stockroom.",
    ]
    ranked = rank_evidence(requirement, candidates, top_k=2)
    assert [r.index for r in ranked] == [1, 2]
    assert ranked[0].result.score > ranked[1].result.score


def test_rank_evidence_min_score_and_stable_ties():
    ranked = rank_evidence("Plan rotas", ["Planned rotas", "Planned rotas"], min_score=0.5)
    assert [r.index for r in ranked] == [0, 1]
    assert rank_evidence("Plan rotas", ["Gardening"], min_score=0.1) == []


def test_tfidf_cosine_properties():
    a = semantic_tokens("Manage a ward of patients and train nurses")
    assert tfidf_cosine(a, a) == pytest.approx(1.0)
    assert tfidf_cosine(a, semantic_tokens("Bake sourdough bread")) == 0.0
    assert 0 < tfidf_cosine(a, semantic_tokens("Train nurses in wound care")) < 1
    assert tfidf_cosine([], a) == 0.0


def test_similarity_is_deterministic():
    args = ("Coordinate school events", "Organised sports days and school fairs")
    assert compare(*args) == compare(*args)