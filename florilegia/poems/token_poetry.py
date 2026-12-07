"""Token poetry — Band 1, Tokens.

The model's first interpretive act: cutting the text into BPE subword units
before it does anything else. This swatch does nothing but make that seam
visible. `unbelievable` is not one thing to the model; it is three:
`un` `believ` `able`. Nothing here is a guess, a probability, or a choice —
every mark is read directly off `trace.tokens`, the tokenizer's own record of
where it cut.

Because the seam is the whole content, this is the simplest swatch in the
anthology: no residual stream, no attention, no logits. `Trace.build()` still
runs a full forward pass (today's cheapest path to a reliable, in-context
token list), but nothing past `trace.tokens` is touched.

Two stages, kept apart so the page can be reworked without the model:

  extract(trace, excerpt)  -> list[dict]   (tokens only; no logits needed)
  build_poem(tokens)       -> PoemObject   (pure layout; no torch)
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from florilegia.poems._base import Page, PoemObject
from florilegia.render.text import measure

if TYPE_CHECKING:
    from florilegia.internals.trace import Trace

SWATCH = "token-poetry"

BOUNDARY_MARK = "\u00b7"


def _visible(token_str: str) -> str:
    """A plottable rendering of a raw token: drop the BPE leading-space
    marker, and make whitespace-only / special tokens legible rather than
    invisible. Hershey fonts are ASCII-only."""
    if "<|endoftext|>" in token_str:
        return "~"
    s = token_str.replace("\n", "/").replace("\t", " ")
    return s if s.strip() else "_"


def extract(trace: "Trace", excerpt: str) -> list[dict[str, Any]]:
    """Walk the tokens of `excerpt` (located within the Trace's full text,
    so the split reflects real context) and record, for each token, its
    surface text, whether it opens a new word (leading space) or continues
    one (a bare BPE continuation — the seam this swatch exists to show),
    and which source line it falls on.

    No model call beyond what building the Trace already required — this
    reads `trace.tokens` only. JSON-serializable; the model need never be
    touched again to rework the page.
    """
    full = trace.text
    start = full.find(excerpt)
    if start < 0:
        raise ValueError("excerpt is not a substring of the trace's text")
    end = start + len(excerpt)

    if "".join(t.token_str for t in trace.tokens[1:]) != full:
        raise ValueError("tokens do not reconstruct the text; span mapping unreliable")

    out: list[dict[str, Any]] = []
    cursor = 0
    word_id = -1
    for tok in trace.tokens:
        if tok.index == 0:
            continue
        s = tok.token_str
        a, b = cursor, cursor + len(s)
        cursor = b
        if not (a >= start and b <= end):
            continue
        if s.strip() == "":
            continue

        leading_space = s[:1] == " "
        if leading_space or not out or out[-1]["line"] != full.count("\n", start, a):
            word_id += 1
        line_idx = full.count("\n", start, a)

        out.append({
            "token_index": tok.index,
            "text": s.lstrip(" ").replace("\n", ""),
            "leading_space": leading_space,
            "continues_word": not leading_space,
            "word_id": word_id,
            "line": line_idx,
        })
    return out


def build_poem(
    tokens: list[dict[str, Any]],
    *,
    source_text: str = "",
    title: str = "Token poetry",
    page: Page | None = None,
    font: str = "hershey-roman",
    size_pt: float = 13.0,
    line_height_mm: float = 24.0,
    space_frac: float = 0.55,
    mark_size_pt: float = 9.0,
    mark_opacity: float = 0.55,
    params: dict[str, Any] | None = None,
) -> PoemObject:
    """Lay tokens out left-to-right, one line at a time, with a boundary
    mark inserted at every BPE seam within a word. Pure geometry — no model,
    no torch — so the page is fast to rework.

    A seam between `un` and `believ` prints as `un·believ·able`: the mark
    sits centered in the gap, at a lighter weight than the letters it
    separates, so it reads as annotation rather than punctuation.
    """
    page = page or Page(width_mm=210.0, height_mm=297.0, margin_mm=18.0)

    poem = PoemObject(
        swatch=SWATCH,
        title=title,
        source_text=source_text,
        params={
            "font": font,
            "size_pt": size_pt,
            "mark": BOUNDARY_MARK,
            **(params or {}),
        },
        page=page,
    )
    if not tokens:
        return poem

    n_lines = max(t["line"] for t in tokens) + 1
    em = size_pt * (25.4 / 72.0)
    space_w = space_frac * em
    mark_w = measure(BOUNDARY_MARK, mark_size_pt, font)["width"]
    descender_pad = em * 0.4
    block_h = max(0, n_lines - 1) * line_height_mm + descender_pad
    baseline0 = (page.height_mm - block_h) / 2.0

    for line_idx in range(n_lines):
        baseline = baseline0 + line_idx * line_height_mm
        cursor = page.margin_mm
        line_tokens = [t for t in tokens if t["line"] == line_idx]
        for i, tok in enumerate(line_tokens):
            if tok["leading_space"]:
                cursor += space_w
            elif i > 0:
                cursor += mark_w * 0.3
                poem.add_text(
                    BOUNDARY_MARK, cursor + mark_w / 2.0, baseline,
                    size_pt=mark_size_pt, opacity=mark_opacity, font=font,
                    anchor="center-baseline",
                    annotation={"role": "boundary"},
                )
                cursor += mark_w + mark_w * 0.3

            text = tok["text"]
            width = measure(text, size_pt, font)["width"]
            poem.add_text(
                text, cursor + width / 2.0, baseline,
                size_pt=size_pt, opacity=1.0, font=font,
                anchor="center-baseline",
                annotation={
                    "role": "token",
                    "word_id": tok["word_id"],
                    "continues_word": tok["continues_word"],
                },
            )
            cursor += width
    return poem


def from_trace(trace: "Trace", excerpt: str, **kw) -> PoemObject:
    """Convenience: one forward pass to a finished page."""
    tokens = extract(trace, excerpt)
    return build_poem(tokens, source_text=excerpt, **kw)
