"""Lazy model loading. The model is heavy; importing this module is not."""
from __future__ import annotations

import random

import numpy as np
import torch

_MODEL = None
_MODEL_NAME: str | None = None

DEFAULT_MODEL = "gpt2-small"


def get_model(name: str = DEFAULT_MODEL):
    """Return a cached HookedTransformer. Loads on first call."""
    global _MODEL, _MODEL_NAME
    if _MODEL is not None and _MODEL_NAME == name:
        return _MODEL

    from transformer_lens import HookedTransformer

    _MODEL = HookedTransformer.from_pretrained(name)
    _MODEL.eval()
    _MODEL_NAME = name
    return _MODEL


def set_seed(seed: int) -> None:
    """Seed every RNG that could affect a trace or a sample."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
