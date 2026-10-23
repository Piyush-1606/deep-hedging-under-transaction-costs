"""Reproducible independent random streams for data splits."""

from __future__ import annotations

import numpy as np

_STREAM_IDS = {"train": 0, "val": 1, "test": 2}


def make_rng(seed: int | None, stream: str) -> np.random.Generator:
    """Create an independent, repeatable generator for train, val, or test."""
    try:
        stream_id = _STREAM_IDS[stream]
    except KeyError as exc:
        raise ValueError(f"stream must be one of {tuple(_STREAM_IDS)}") from exc

    if seed is None:
        seed_sequence = np.random.SeedSequence()
        entropy = seed_sequence.entropy
    else:
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer or None")
        entropy = int(seed)
    return np.random.default_rng(np.random.SeedSequence([entropy, stream_id]))
