"""Persist a Trace to disk so re-rendering poems doesn't re-run the model.

A cached trace is keyed by (model_name, text, seed). The cache stores the
ActivationCache tensors plus token metadata. On load we reconstruct a Trace
without touching the model — useful for headless re-rendering of specimens.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from florilegia.internals.trace import Token, Trace

CACHE_DIR = Path(".trace_cache")


def _key(model_name: str, text: str, seed: int | None) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode())
    h.update(b"\x00")
    h.update(text.encode())
    h.update(b"\x00")
    h.update(str(seed).encode())
    return h.hexdigest()[:16]


def cache_path(model_name: str, text: str, seed: int | None) -> Path:
    return CACHE_DIR / f"{_key(model_name, text, seed)}.pt"


def save_trace(trace: Trace, cache_dir: Path = CACHE_DIR) -> Path:
    """Serialize a Trace's activations and metadata to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{_key(trace.model_name, trace.text, trace.seed)}.pt"
    tensors = {k: v for k, v in trace.cache.items()}
    payload = {
        "meta": {
            "text": trace.text,
            "model_name": trace.model_name,
            "seed": trace.seed,
            "n_layers": trace.n_layers,
            "n_heads": trace.n_heads,
            "d_model": trace.d_model,
            "tokens": [asdict(t) for t in trace.tokens],
        },
        "cache": tensors,
    }
    torch.save(payload, path)
    return path


def load_trace(
    text: str,
    *,
    model_name: str = "gpt2-small",
    seed: int | None = None,
    cache_dir: Path = CACHE_DIR,
) -> Trace | None:
    """Load a Trace from disk if cached. Returns None on miss."""
    path = cache_dir / f"{_key(model_name, text, seed)}.pt"
    if not path.exists():
        return None
    payload = torch.load(path, weights_only=False)
    meta = payload["meta"]

    from transformer_lens import ActivationCache
    from florilegia.internals.model import get_model

    model = get_model(model_name)
    cache = ActivationCache(payload["cache"], model=model)

    return Trace(
        text=meta["text"],
        model_name=meta["model_name"],
        tokens=[Token(**t) for t in meta["tokens"]],
        cache=cache,
        n_layers=meta["n_layers"],
        n_heads=meta["n_heads"],
        d_model=meta["d_model"],
        seed=meta["seed"],
        _model=model,
    )


def load_or_build(
    text: str,
    *,
    model_name: str = "gpt2-small",
    seed: int | None = None,
    cache_dir: Path = CACHE_DIR,
) -> Trace:
    """Convenience: return the cached Trace, or build and persist a new one."""
    cached = load_trace(text, model_name=model_name, seed=seed, cache_dir=cache_dir)
    if cached is not None:
        return cached
    trace = Trace.build(text, model_name=model_name, seed=seed)
    save_trace(trace, cache_dir=cache_dir)
    return trace
