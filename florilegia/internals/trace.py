"""Trace: one forward pass of one source text, cached, with methods every
poem in the anthology derives from.

The Trace is the seam between `internals/` and `poems/`. Building it is
expensive (one model forward pass). Every method on it is cheap — they
slice the cache rather than re-running the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from florilegia.internals.model import get_model, DEFAULT_MODEL


@dataclass
class Token:
    index: int
    token_str: str
    token_id: int


@dataclass
class Trace:
    """A cached forward pass of one text through one model."""

    text: str
    model_name: str
    tokens: list[Token]
    cache: Any
    n_layers: int
    n_heads: int
    d_model: int
    seed: int | None = None
    _model: Any = field(default=None, repr=False)


    @classmethod
    def build(
        cls,
        text: str,
        *,
        model_name: str = DEFAULT_MODEL,
        seed: int | None = None,
    ) -> "Trace":
        model = get_model(model_name)
        if seed is not None:
            from florilegia.internals.model import set_seed
            set_seed(seed)

        with torch.no_grad():
            tokens_tensor = model.to_tokens(text)
            str_tokens = model.to_str_tokens(text)
            _, cache = model.run_with_cache(tokens_tensor)

        tokens = [
            Token(index=i, token_str=s, token_id=int(tokens_tensor[0, i]))
            for i, s in enumerate(str_tokens)
        ]
        return cls(
            text=text,
            model_name=model_name,
            tokens=tokens,
            cache=cache,
            n_layers=model.cfg.n_layers,
            n_heads=model.cfg.n_heads,
            d_model=model.cfg.d_model,
            seed=seed,
            _model=model,
        )


    def residual(self, layer: int) -> torch.Tensor:
        """Residual stream after `layer`, shape (seq, d_model)."""
        return self.cache["resid_post", layer][0]

    def residual_all_layers(self) -> torch.Tensor:
        """Residual stream across all layers, shape (n_layers, seq, d_model)."""
        return torch.stack(
            [self.cache["resid_post", L][0] for L in range(self.n_layers)], dim=0
        )

    def trajectory_pca(
        self, token_indices: list[int] | None = None
    ) -> tuple[dict[int, list[dict]], list[float]]:
        """Joint 2D PCA of the residual trajectories of given tokens across all
        layers. All tokens share one PCA space, so paths are comparable.

        Returns ({token_index: [{layer, x, y}, ...]}, explained_variance).
        """
        from sklearn.decomposition import PCA

        if token_indices is None:
            token_indices = [t.index for t in self.tokens]

        all_vecs: list[np.ndarray] = []
        labels: list[tuple[int, int]] = []
        for idx in token_indices:
            for layer in range(self.n_layers):
                all_vecs.append(self.residual(layer)[idx].cpu().numpy())
                labels.append((idx, layer))

        matrix = np.array(all_vecs)
        pca = PCA(n_components=2).fit(matrix)
        coords = pca.transform(matrix)

        out: dict[int, list[dict]] = {idx: [] for idx in token_indices}
        for i, (idx, layer) in enumerate(labels):
            out[idx].append({"layer": layer, "x": float(coords[i, 0]), "y": float(coords[i, 1])})
        return out, pca.explained_variance_ratio_.tolist()


    def attention(self, layer: int, head: int | None = None) -> torch.Tensor:
        """Attention pattern at `layer`. Shape (n_heads, seq, seq) or (seq, seq)."""
        pattern = self.cache["pattern", layer][0]
        if head is not None:
            return pattern[head]
        return pattern


    def logit_lens(self, top_k: int = 5) -> np.ndarray:
        """Top-k predictions at every (layer, position).

        Returns array of shape (n_layers, seq, top_k) of dicts:
        {"token": str, "token_id": int, "probability": float}.

        One projection per layer through ln_final + unembed, batched across
        positions — much cheaper than calling per-position.
        """
        model = self._model or get_model(self.model_name)
        seq = len(self.tokens)
        out = np.empty((self.n_layers, seq, top_k), dtype=object)

        with torch.no_grad():
            for layer in range(self.n_layers):
                resid = self.residual(layer)
                logits = model.unembed(model.ln_final(resid))
                probs = torch.softmax(logits, dim=-1)
                top_probs, top_ids = torch.topk(probs, k=top_k, dim=-1)
                for pos in range(seq):
                    for k in range(top_k):
                        tid = int(top_ids[pos, k])
                        out[layer, pos, k] = {
                            "token": model.tokenizer.decode([tid]),
                            "token_id": tid,
                            "probability": float(top_probs[pos, k]),
                        }
        return out

    def logit_lens_at(self, position: int, layer: int, top_k: int = 5) -> list[dict]:
        """Top-k predictions at a single (position, layer)."""
        model = self._model or get_model(self.model_name)
        with torch.no_grad():
            resid = self.residual(layer)[position]
            logits = model.unembed(model.ln_final(resid[None, None, :]))[0, 0]
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, k=top_k)
        return [
            {
                "token": model.tokenizer.decode([int(tid)]),
                "token_id": int(tid),
                "probability": float(p),
            }
            for tid, p in zip(top_ids, top_probs)
        ]


    def next_token_probs(self) -> torch.Tensor:
        """Full softmax over the vocabulary at every position, shape
        (seq, vocab). One projection, derived from the cache so it works on
        a Trace reloaded from disk without a fresh forward pass."""
        model = self._model or get_model(self.model_name)
        with torch.no_grad():
            resid = self.residual(self.n_layers - 1)
            logits = model.unembed(model.ln_final(resid))
            return torch.softmax(logits, dim=-1)

    def predict_at(self, position: int, top_k: int = 5) -> list[dict]:
        """Top-k next-token predictions at one position, from the final
        logits. Each dict carries token, token_id, probability, and rank
        (1 = most likely)."""
        model = self._model or get_model(self.model_name)
        with torch.no_grad():
            resid = self.residual(self.n_layers - 1)[position]
            logits = model.unembed(model.ln_final(resid[None, None, :]))[0, 0]
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, k=top_k)
        return [
            {
                "token": model.tokenizer.decode([int(tid)]),
                "token_id": int(tid),
                "probability": float(p),
                "rank": r + 1,
            }
            for r, (tid, p) in enumerate(zip(top_ids, top_probs))
        ]


def token_embedding(token_id: int, model_name: str = DEFAULT_MODEL) -> torch.Tensor:
    """The raw input embedding vector W_E[token_id], shape (d_model,)."""
    model = get_model(model_name)
    return model.W_E[token_id].detach()


def nearest_tokens(
    vec: torch.Tensor, top_k: int = 5, model_name: str = DEFAULT_MODEL
) -> list[dict]:
    """Find the top-k tokens whose embeddings are nearest `vec` by cosine."""
    model = get_model(model_name)
    W = model.W_E
    v = vec / (vec.norm() + 1e-9)
    Wn = W / (W.norm(dim=-1, keepdim=True) + 1e-9)
    sims = Wn @ v
    top_sims, top_ids = torch.topk(sims, k=top_k)
    return [
        {
            "token": model.tokenizer.decode([int(tid)]),
            "token_id": int(tid),
            "similarity": float(s),
        }
        for tid, s in zip(top_ids, top_sims)
    ]


def sample(
    prompt: str,
    *,
    temperature: float = 1.0,
    top_p: float | None = None,
    top_k: int | None = None,
    max_new_tokens: int = 64,
    seed: int | None = None,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Sample a completion. Used by 'Hotter', 'Top-p poem', etc."""
    if seed is not None:
        from florilegia.internals.model import set_seed
        set_seed(seed)
    model = get_model(model_name)
    out = model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p if top_p is not None else 1.0,
        top_k=top_k if top_k is not None else 0,
        do_sample=temperature > 0,
        verbose=False,
    )
    return out
