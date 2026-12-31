"""Language-level word lists used by the rule-based text utilities.

Important: nothing here is industry-specific. There are no job titles, tools,
technologies or professional skills. The lists describe *English itself*:

* ``STOPWORDS``      - function words that carry no meaning for matching.
* ``BOILERPLATE``    - filler that appears in almost every job description and
                       resume ("strong", "proven", "ability", "experience").
* ``ACTION_VERBS``   - generic professional action verbs used across professions.
* ``IRREGULAR_PAST`` - irregular past-tense verbs (stemming cannot detect them).
* ``VERB_GROUPS``    - small groups of near-synonymous *action verbs* so that
                       "built dashboards" can match "create dashboards".

Skill and domain vocabulary is never listed: it is learned from the documents.
The rule-based provider is therefore weaker at deep semantic equivalence than the
embedding or AI providers, and says so in the UI.
"""

import re
from typing import Final

from hirelens.nlp.stemmer import stem

STOPWORDS: Final[frozenset[str]] = frozenset(
    """a about above across after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each either
    else few for from further had has have having he her here hers him his how i if in into is it
    its itself just me more most my myself no nor not of off on once only or other our ours out
    over own same she should so some such than that the their theirs them then there these they
    this those through to too under until up upon very was we were what when where which while who
    whom why will with would you your yours yourself per via within without among etc eg ie
    """.split()
)

BOILERPLATE: Final[frozenset[str]] = frozenset(
    """ability able abilities ideal ideally candidate candidates role roles position job seeking
    looking required require requires requirement requirements preferred prefer plus minimum
    must may strong strongly excellent good great proven demonstrated demonstrate demonstrates
    solid extensive significant relevant related various including include includes included
    well using use used uses new high highly level levels responsible responsibilities
    responsibility experience experiences experienced knowledge knowledgeable skill skills
    skilled proficient proficiency familiar familiarity understanding background hands
    year years month months etc work working works worked day daily
    """.split()
)

ACTION_VERBS: Final[tuple[str, ...]] = tuple(
    """achieve administer advise analyse analyze apply approve arrange assemble assess assist audit
    authorize budget build calculate calibrate chair clean close coach collaborate collect compile
    complete compose conduct configure construct consult control convert coordinate correct counsel
    create deliver deploy design determine develop diagnose direct distribute document draft drive
    edit educate enforce ensure establish estimate evaluate examine execute expand facilitate
    forecast generate guide handle head hire identify implement improve increase influence inform
    initiate inspect install instruct integrate interview investigate launch lead liaise maintain
    manage manufacture market measure mediate mentor migrate modify monitor motivate negotiate
    observe obtain onboard operate optimize optimise organize organise oversee perform plan
    prepare present process procure produce program promote provide purchase recruit reconcile
    reduce refine repair report represent research resolve review schedule screen secure sell
    serve streamline study supervise support teach test track train translate treat troubleshoot
    tutor update upgrade validate verify write
    """.split()
)

ACTION_VERB_STEMS: Final[frozenset[str]] = frozenset(stem(v) for v in ACTION_VERBS)

# Irregular past forms mapped to their base verb, so "built" and "led" can match
# "build" and "lead" (stemming alone cannot connect them).
IRREGULAR_PAST_BASE: Final[dict[str, str]] = {
    "led": "lead", "built": "build", "ran": "run", "wrote": "write", "made": "make",
    "grew": "grow", "drove": "drive", "taught": "teach", "sold": "sell", "oversaw": "oversee",
    "gave": "give", "held": "hold", "kept": "keep", "brought": "bring", "began": "begin",
    "took": "take", "found": "find", "spent": "spend", "paid": "pay", "met": "meet",
    "bought": "buy", "sent": "send", "spoke": "speak", "won": "win", "chose": "choose",
    "rose": "rise", "saw": "see", "stood": "stand", "understood": "understand",
}

IRREGULAR_PAST: Final[frozenset[str]] = frozenset(
    """led built ran wrote made grew won drove taught sold took brought began held kept set cut put
    gave found spent paid met oversaw undertook thought sought bought chose rose sent spoke stood
    understood withdrew saw hired
    """.split()
)

# Adjectives that end in "-ed" and must not be mistaken for verbs ("detailed", "certified").
NON_VERB_ED_WORDS: Final[frozenset[str]] = frozenset(
    """limited advanced skilled experienced certified qualified related required preferred detailed
    motivated dedicated talented accomplished seasoned licensed registered accredited committed
    determined oriented focused minded based driven needed sophisticated balanced varied
    """.split()
)

RESPONSIBILITY_PHRASES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:responsible\s+for|in\s+charge\s+of|accountable\s+for|tasked\s+with|"
    r"duties\s+(?:included?|involved?)|involved\s+in|worked\s+(?:on|with))\b",
    re.IGNORECASE,
)

ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {
        "e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "mrs.", "ms.", "inc.", "ltd.", "co.",
        "corp.", "st.", "no.", "approx.", "dept.", "sr.", "jr.", "u.s.", "u.k.", "fig.",
    }
)

# Groups of near-synonymous action verbs. Each verb belongs to exactly one group.
VERB_GROUPS: Final[tuple[tuple[str, ...], ...]] = (
    ("create", "develop", "build", "design", "construct", "establish", "produce", "generate",
     "launch", "devise", "make"),
    ("manage", "lead", "supervise", "oversee", "direct", "head", "run", "administer", "chair"),
    ("plan", "schedule", "organize", "organise", "arrange", "coordinate"),
    ("analyze", "analyse", "evaluate", "assess", "examine", "review", "audit", "investigate",
     "study", "research", "inspect"),
    ("improve", "enhance", "optimize", "optimise", "streamline", "upgrade", "refine"),
    ("increase", "grow", "expand", "boost", "raise"),
    ("reduce", "decrease", "lower", "minimize", "minimise", "cut"),
    ("report", "present", "communicate", "brief", "inform"),
    ("train", "teach", "instruct", "educate", "coach", "mentor", "tutor", "guide"),
    ("support", "assist", "help", "aid", "serve"),
    ("maintain", "sustain", "preserve", "uphold"),
    ("implement", "deploy", "execute", "install", "rollout"),
    ("sell", "market", "promote", "merchandise"),
    ("resolve", "troubleshoot", "fix", "repair", "solve", "remedy", "rectify", "debug"),
    ("monitor", "track", "observe", "survey"),
    ("hire", "recruit", "onboard"),
    ("write", "draft", "author", "compose", "document"),
    ("prepare", "compile", "assemble", "gather", "collect"),
    ("ensure", "verify", "validate", "confirm", "check", "test"),
    ("collaborate", "partner", "cooperate", "liaise"),
    ("budget", "forecast", "estimate"),
    ("negotiate", "bargain", "broker"),
)

VERB_GROUP_BY_STEM: Final[dict[str, str]] = {}
for _index, _group in enumerate(VERB_GROUPS):
    for _verb in _group:
        VERB_GROUP_BY_STEM.setdefault(stem(_verb), f"~v{_index}")


def canonical_token(stem_token: str) -> str:
    """Map a stemmed verb to its synonym-group marker; other tokens are unchanged."""
    return VERB_GROUP_BY_STEM.get(stem_token, stem_token)