"""The drift — the cloud of unknowing, let go of itself.

Where the descent reads successive *ranks* of one forward pass, the drift
*compounds*. Each generation is the previous one fed back through the model:
at every position the model picks the next token given the running text, and
those picks become the next generation, which is fed back in turn. Token count
is preserved (one pick per position), so the columns stay aligned — but the
words walk away from Eliot, each generation re-reading the model's own last
rewrite rather than the original.

  generation 0  the text itself
  generation 1  the model rewriting Eliot
  generation 2  the model rewriting its own generation 1
       ↓        drifting into pure model-voice

In each drifted frame the original word is pinned as a ghost above the line
(and, from generation 2 on, the immediate predecessor nearer the baseline), so
the lineage is visible: where each word came from, and where it has gone.

Two stages: `extract_drift` (one model load, N forward passes) writes the
generations; `build_frames` lays them out — pure geometry, shared with the
cloud and descent via `column_layout`.
"""
from __future__ import annotations

from typing import Any

from florilegia.poems._base import Page, PoemObject
from florilegia.poems.cloud_of_unknowing import _visible, column_layout

SWATCH = "cloud-drift"

_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]


def _label(gen: int, ordinal: int) -> tuple[str, str]:
    roman = _ROMAN[ordinal] if ordinal < len(_ROMAN) else str(ordinal + 1)
    if gen == 0:
        return f"{roman}.  the text", "0-text"
    nth = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
           6: "sixth", 7: "seventh"}.get(gen, f"{gen}th")
    return f"{roman}.  the {nth} rewrite", f"{gen}-gen{gen}"


def extract_drift(
    excerpt: str,
    *,
    generations: int = 6,
    temperature: float = 0.8,
    seed: int = 0,
    suppress_structural: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run the iterative rewrite. The excerpt is treated as a self-contained
    text (BOS + its tokens); each generation is a teacher-forced rewrite of the
    previous — position i+1 takes the model's pick for the token that follows
    the previous generation's prefix through position i. `temperature` 0 is
    greedy (argmax, deterministic, but collapses fast into the model's
    high-frequency attractor); >0 samples (seeded, reproducible) and wanders.
    `suppress_structural` masks newline / end-of-text tokens so the *words*
    drift within the poem's fixed structure instead of dissolving into line
    breaks.

    Returns JSON-serializable {generations, temperature, seed, slots:[...]},
    one slot per rendered word with its text in every generation.
    """
    import torch
    from florilegia.internals.model import DEFAULT_MODEL, get_model, set_seed

    model = get_model(model_name or DEFAULT_MODEL)
    set_seed(seed)

    toks = model.to_tokens(excerpt)
    str_toks = model.to_str_tokens(excerpt)
    if "".join(str_toks[1:]) != excerpt:
        raise ValueError("tokens do not reconstruct the excerpt")
    L = toks.shape[1]

    structural_ids: list[int] = []
    if suppress_structural:
        decoded = model.tokenizer.batch_decode([[i] for i in range(model.cfg.d_vocab)])
        structural_ids = [i for i, d in enumerate(decoded) if d.strip() == ""]
        if model.tokenizer.eos_token_id is not None:
            structural_ids.append(model.tokenizer.eos_token_id)

    slots: list[dict[str, Any]] = []
    cursor = 0
    line = 0
    for i in range(1, L):
        s = str_toks[i]
        cursor += len(s)
        if s.strip() == "":
            line += s.count("\n")
            continue
        slots.append({"pos": i, "line": line, "leading_space": s[:1] == " "})

    mask = torch.tensor(structural_ids, dtype=torch.long) if structural_ids else None

    gens = [toks]
    cur = toks
    with torch.no_grad():
        for _ in range(1, generations):
            logits = model(cur)[0]
            if mask is not None:
                logits[:, mask] = float("-inf")
            if temperature and temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                picks = torch.multinomial(probs, 1).squeeze(-1)
            else:
                picks = logits.argmax(dim=-1)
            nxt = cur.clone()
            nxt[0, 1:] = picks[:-1]
            gens.append(nxt)
            cur = nxt

    for slot in slots:
        p = slot["pos"]
        slot["generations"] = [
            _visible(model.tokenizer.decode([int(g[0, p])])) for g in gens
        ]
    return {"generations": generations, "temperature": temperature, "seed": seed,
            "slots": slots}


def _ghosts(texts: list[str], gen: int) -> list[tuple[str, str]]:
    """The faint words above the line for generation `gen`: the origin (always,
    at the top) and the immediate predecessor (from gen 2, nearer the line).
    Returned baseline-upward as (text, kind)."""
    if gen == 0:
        return []
    origin = texts[0]
    out: list[tuple[str, str]] = []
    if gen >= 2 and texts[gen - 1] != origin:
        out.append((texts[gen - 1], "predecessor"))
    out.append((origin, "origin"))
    return out


def build_frames(
    drift: dict[str, Any],
    *,
    source_text: str = "",
    page: Page | None = None,
    font: str = "hershey-roman",
    size_actual_pt: float = 13.0,
    ghost_sizes_pt: tuple[float, ...] = (8.5, 7.0),
    ghost_offsets_mm: tuple[float, ...] = (5.4, 4.4),
    ghost_opacity: dict[str, float] | None = None,
    line_height_mm: float = 24.0,
    space_frac: float = 0.55,
    captions: bool = True,
) -> list[dict[str, Any]]:
    """Lay the drift out as one frame per generation. Each item is
    {label, slug, generation, poem}. Pure geometry — no model."""
    page = page or Page(width_mm=210.0, height_mm=297.0, margin_mm=18.0)
    ghost_opacity = ghost_opacity or {"origin": 0.32, "predecessor": 0.5}
    slots = drift["slots"]
    n_gen = drift["generations"]

    preds = [{"text": s["generations"][0], "leading_space": s["leading_space"],
              "line": s["line"]} for s in slots]
    width_texts = [s["generations"] for s in slots]

    cone_above = sum(ghost_offsets_mm) + ghost_sizes_pt[-1] * (25.4 / 72.0)
    cols = column_layout(
        preds, page=page, font=font, size_actual_pt=size_actual_pt,
        line_height_mm=line_height_mm, space_frac=space_frac, cone_above_mm=cone_above,
        width_texts=width_texts,
    )

    frames: list[dict[str, Any]] = []
    for g in range(n_gen):
        caption, slug = _label(g, g)
        poem = PoemObject(
            swatch=SWATCH,
            title=f"The drift — {caption.split('.', 1)[1].strip()}",
            source_text=source_text,
            params={"font": font, "generation": g, "of_generations": n_gen,
                    "temperature": drift["temperature"], "seed": drift["seed"]},
            page=page,
        )
        for s, col in zip(slots, cols):
            if not col:
                continue
            poem.add_text(
                s["generations"][g], col["center_x"], col["baseline_y"],
                size_pt=size_actual_pt, opacity=1.0, font=font, anchor="center-baseline",
                annotation={"role": "main", "generation": g},
            )
            y = col["baseline_y"]
            for slot_i, (text, kind) in enumerate(_ghosts(s["generations"], g)):
                y -= ghost_offsets_mm[min(slot_i, len(ghost_offsets_mm) - 1)]
                poem.add_text(
                    text, col["center_x"], y,
                    size_pt=ghost_sizes_pt[min(slot_i, len(ghost_sizes_pt) - 1)],
                    opacity=ghost_opacity.get(kind, 0.32), font=font, anchor="center",
                    annotation={"role": "ghost", "kind": kind},
                )

        if captions:
            poem.add_text(
                caption, page.width_mm / 2.0, page.height_mm - page.margin_mm * 0.6,
                size_pt=8.5, opacity=0.5, font=font, anchor="center",
                annotation={"role": "caption"},
            )
        poem.metadata["generation"] = g
        frames.append({"label": caption, "slug": slug, "generation": g, "poem": poem})
    return frames
