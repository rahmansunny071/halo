"""Static-embedding embedder for lookup v2 (`LookupConfig.embed`), on model2vec.

A model2vec model is a token-to-vector table: no network at query time, CPU only, and the same
table can be shipped to the demo app. Vectors are unit length and cached per text, since a store's
notes are embedded once and searched many times. Install with the `lookup` extra.
"""

from __future__ import annotations

import numpy as np
from model2vec import StaticModel

DEFAULT_MODEL = "minishlab/potion-base-8M"


def build_embedder(model_name: str = DEFAULT_MODEL):
    """A cached `texts -> unit vectors` callable for `lookup.set_embedder`."""
    model = StaticModel.from_pretrained(model_name)
    cache: dict[str, list[float]] = {}

    def embed(texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            vectors = model.encode(missing)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
            cache.update(zip(missing, vectors.tolist(), strict=True))
        return [cache[t] for t in texts]

    return embed
