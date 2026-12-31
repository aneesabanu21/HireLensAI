"""Lexical and phrase similarity for the rule-based provider.

This measures how much of a *requirement* is covered by a piece of *evidence*,
using stemmed content words, near-synonymous action verbs, IDF weighting (rare,
specific terms count for more than common ones) and nearby word pairs.

It has no industry dictionaries. It is also not true semantic understanding: it
cannot know that two unrelated-looking nouns mean the same thing. The local
embedding and AI providers are the route to deeper semantic matching, and results
from this module are always labelled as rule-based.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from hirelens.nlp.text_utils import semantic_tokens

_TOKEN_WEIGHT = 0.7
_PHRASE_WEIGHT = 0.3
_PAIR_WINDOW = 3


@dataclass(frozen=True, slots=True)
class SimilarityResult:
    """How well evidence covers a requirement (all values 0-1)."""

    score: float
    token_coverage: float
    phrase_coverage: float
    matched_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RankedText:
    """A candidate evidence passage with its similarity to a requirement."""

    index: int
    text: str
    result: SimilarityResult


def build_idf(documents: Iterable[Sequence[str]]) -> dict[str, float]:
    """Smoothed inverse document frequency over token lists (one list per passage)."""
    doc_count = 0
    frequency: Counter[str] = Counter()
    for tokens in documents:
        doc_count += 1
        frequency.update(set(tokens))
    return {
        term: math.log((doc_count + 1) / (count + 1)) + 1.0 for term, count in frequency.items()
    }


def idf_for_passages(passages: Iterable[str]) -> dict[str, float]:
    """Convenience: build IDF weights straight from raw passages."""
    return build_idf(semantic_tokens(passage) for passage in passages)


def _weight(term: str, idf: Mapping[str, float] | None) -> float:
    if not idf:
        return 1.0
    return idf.get(term, max(idf.values()))  # unseen terms are rare, hence specific


def _near(term_a: str, term_b: str, positions: Mapping[str, list[int]]) -> bool:
    pa, pb = positions.get(term_a), positions.get(term_b)
    if not pa or not pb:
        return False
    return any(abs(a - b) <= _PAIR_WINDOW for a in pa for b in pb)


def compare_tokens(
    requirement_tokens: Sequence[str],
    evidence_tokens: Sequence[str],
    idf: Mapping[str, float] | None = None,
) -> SimilarityResult:
    """Similarity of two semantic-token sequences. See :func:`compare`."""
    unique_requirement = list(dict.fromkeys(requirement_tokens))
    if not unique_requirement or not evidence_tokens:
        return SimilarityResult(0.0, 0.0, 0.0, (), tuple(unique_requirement))

    evidence_set = set(evidence_tokens)
    total_weight = sum(_weight(t, idf) for t in unique_requirement)
    matched = [t for t in unique_requirement if t in evidence_set]
    missing = [t for t in unique_requirement if t not in evidence_set]
    token_coverage = sum(_weight(t, idf) for t in matched) / total_weight if total_weight else 0.0

    positions: dict[str, list[int]] = {}
    for index, token in enumerate(evidence_tokens):
        positions.setdefault(token, []).append(index)
    pairs = [(a, b) for a, b in zip(unique_requirement, unique_requirement[1:], strict=False) if a != b]
    if pairs:
        phrase_coverage = sum(1 for a, b in pairs if _near(a, b, positions)) / len(pairs)
        score = _TOKEN_WEIGHT * token_coverage + _PHRASE_WEIGHT * phrase_coverage
    else:
        phrase_coverage = 0.0
        score = token_coverage

    return SimilarityResult(
        score=round(min(1.0, score), 4),
        token_coverage=round(token_coverage, 4),
        phrase_coverage=round(phrase_coverage, 4),
        matched_terms=tuple(matched),
        missing_terms=tuple(missing),
    )


def compare(
    requirement_text: str, evidence_text: str, idf: Mapping[str, float] | None = None
) -> SimilarityResult:
    """How much of ``requirement_text`` is covered by ``evidence_text``.

    Coverage is directional: a short requirement fully covered by a long evidence
    passage scores high; a long passage that merely contains the requirement's
    topic does not score higher for being longer.
    """
    return compare_tokens(semantic_tokens(requirement_text), semantic_tokens(evidence_text), idf)


def rank_evidence(
    requirement_text: str,
    candidates: Sequence[str],
    idf: Mapping[str, float] | None = None,
    *,
    top_k: int = 3,
    min_score: float = 0.0,
) -> list[RankedText]:
    """Rank candidate passages by similarity to a requirement (best first, stable on ties)."""
    requirement_tokens = semantic_tokens(requirement_text)
    ranked = [
        RankedText(index, text, compare_tokens(requirement_tokens, semantic_tokens(text), idf))
        for index, text in enumerate(candidates)
    ]
    ranked = [item for item in ranked if item.result.score > 0 and item.result.score >= min_score]
    ranked.sort(key=lambda item: (-item.result.score, item.index))
    return ranked[:top_k]


def tfidf_cosine(
    tokens_a: Sequence[str], tokens_b: Sequence[str], idf: Mapping[str, float] | None = None
) -> float:
    """Symmetric TF-IDF cosine similarity between two token lists (0-1).

    Suited to comparing whole passages, such as the problems a job description
    describes versus the problems a candidate has worked on.
    """
    if not tokens_a or not tokens_b:
        return 0.0
    count_a, count_b = Counter(tokens_a), Counter(tokens_b)
    vector_a = {t: c * _weight(t, idf) for t, c in count_a.items()}
    vector_b = {t: c * _weight(t, idf) for t, c in count_b.items()}
    dot = sum(vector_a[t] * vector_b[t] for t in vector_a.keys() & vector_b.keys())
    norm_a = math.sqrt(sum(v * v for v in vector_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vector_b.values()))
    if not norm_a or not norm_b:
        return 0.0
    return round(min(1.0, dot / (norm_a * norm_b)), 4)