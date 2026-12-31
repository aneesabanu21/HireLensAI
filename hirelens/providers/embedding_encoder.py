"""Text encoders for the local embedding provider.

``TextEncoder`` is the small interface the matcher needs. The real implementation wraps
Sentence Transformers, which is an optional dependency (``requirements-embeddings.txt``).
Tests and other callers can pass any object with the same shape.

Privacy: text is embedded on this computer. Nothing is sent to a service. The only
network use is the one-time download of the model files by the Sentence Transformers
library, which sends no resume or job description content.
"""

import importlib.util
import math
import threading
from collections.abc import Sequence
from typing import Protocol

from hirelens.errors import (
    MalformedModelOutputError,
    OptionalDependencyMissingError,
    ProviderUnavailableError,
)

INSTALL_HINT = "Install it with: python -m pip install -r requirements-embeddings.txt"

Vector = list[float]


class TextEncoder(Protocol):
    """Anything that turns texts into fixed-length vectors."""

    @property
    def model_name(self) -> str: ...

    def encode(self, texts: Sequence[str]) -> list[Vector]: ...


def sentence_transformers_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def require_sentence_transformers() -> None:
    if not sentence_transformers_installed():
        raise OptionalDependencyMissingError(
            "Local semantic matching needs the optional 'sentence-transformers' package.",
            hint=INSTALL_HINT,
        )


# --- Vector helpers ------------------------------------------------------------------


def normalise(vector: Sequence[float]) -> Vector:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0 or not math.isfinite(norm):
        raise MalformedModelOutputError("The embedding model returned an unusable vector.")
    return [x / norm for x in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two unit-length vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def encode_normalised(encoder: TextEncoder, texts: Sequence[str]) -> list[Vector]:
    """Encode ``texts`` and validate the result.

    Raises ``MalformedModelOutputError`` if the encoder returns the wrong number of
    vectors, vectors of different lengths, or non-finite values.
    """
    if not texts:
        return []
    raw = encoder.encode(list(texts))
    if len(raw) != len(texts):
        raise MalformedModelOutputError("The embedding model returned the wrong number of vectors.")
    vectors = [list(map(float, v)) for v in raw]
    width = len(vectors[0])
    for v in vectors:
        if len(v) != width or width == 0 or not all(math.isfinite(x) for x in v):
            raise MalformedModelOutputError("The embedding model returned malformed vectors.")
    return [normalise(v) for v in vectors]


# --- Sentence Transformers implementation -----------------------------------------------

_MODEL_CACHE: dict[tuple[str, str | None], object] = {}
_MODEL_LOCK = threading.Lock()


def _load_model(model_name: str, cache_dir: str | None):
    key = (model_name, cache_dir)
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        require_sentence_transformers()
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, cache_folder=cache_dir or None)
        except Exception as exc:  # noqa: BLE001 - library errors vary (network, disk, format)
            raise ProviderUnavailableError(
                "The local embedding model could not be loaded.",
                hint=(
                    "The model files are downloaded on first use, so an internet connection "
                    "or a pre-filled model cache is needed once. Check the model name in "
                    "HIRELENS_EMBEDDING_MODEL."
                ),
                details=type(exc).__name__,
            ) from exc
        _MODEL_CACHE[key] = model
        return model


class SentenceTransformerEncoder:
    """Sentence Transformers model, loaded on first use and cached per process."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        model = _load_model(self._model_name, self._cache_dir)
        try:
            output = model.encode(  # type: ignore[attr-defined]
                list(texts), normalize_embeddings=True, show_progress_bar=False
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderUnavailableError(
                "The local embedding model failed while processing text.",
                details=type(exc).__name__,
            ) from exc
        return [list(map(float, row)) for row in output]