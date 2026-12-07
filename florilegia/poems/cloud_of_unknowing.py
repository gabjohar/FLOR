"""The cloud of unknowing — Band 5, Probability / Sampling.

Each word of the source is replaced by a tiny vertical stack: the actual
word, written plainly on its line, and above it the model's most-likely
*alternatives* — the words it weighed but did not write — set smaller and
fainter the higher they rise. The eye descends through a cone of possibility
that narrows into the actual text.

The reading of the spec, made explicit:

  - The middle word is the *actual* token of the source. It is what was
    written; it carries full weight.
  - The words above are the highest-probability tokens *other than* the
    actual one, drawn from the model's next-token distribution at that
    position. They are the cloud — the unrealized possibilities.
  - Faintness is probability. An alternative the model nearly chose prints
    nearly as dark as the true word; a long-shot is a whisper. So the cloud
    *thickens where the model was unsure* and thins where it was certain.
    Glyph size also steps down with height, so the cone survives on a
    single-pen plotter that cannot vary ink.

Lineage: *The Cloud of Unknowing* (14th c.); apophatic mysticism, in which
one reaches the real by putting every thinkable thing under a cloud of
forgetting. Here the model's thinkable alternatives hover, forgotten, above
the word that was actually given.

Two stages, kept apart so the page can be reworked without the model:

  extract(trace, excerpt)  -> list[dict]   (one model forward pass)
  build_poem(predictions)  -> PoemObject   (pure layout; no torch)
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from florilegia.poems._base import Page, PoemObject
from florilegia.render.text import measure

if TYPE_CHECKING:
    from florilegia.internals.trace import Trace

SWATCH = "cloud-of-unknowing"


def _visible(token_str: str) -> str:
    """A plottable rendering of a raw token: drop the BPE leading-space
    marker, and make whitespace-only / special tokens legible rather than
    invisible. A candidate that is a line break ('/'), a space ('_'), or the
    model wanting to stop ('~', the end-of-text token) is a real thing the
    model considered, so we show it. Hershey fonts are ASCII-only."""
    if "<|endoftext|>" in token_str:
        return "~"
    s = token_str.replace("\n", "/").replace("\t", " ").lstrip(" ")
    return s if s.strip() else "_"


def extract_ranked(
    trace: Trace,
    excerpt: str,
    *,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Walk the tokens of `excerpt` (located within the Trace's full text, so
    predictions are made in real context) and harvest, for each, the actual
    word plus the model's full top-`top_k` ranked candidates at that position.

    This is the shared substrate. The cloud of unknowing reads the actual word
    as the ground and the candidates (minus the actual) as the cloud; the
    descent reads each rank in turn as a whole poem. JSON-serializable — an
    archival artifact the pages rebuild from without the model.
    """
    full = trace.text
    start = full.find(excerpt)
    if start < 0:
        raise ValueError("excerpt is not a substring of the trace's text")
    end = start + len(excerpt)

    if "".join(t.token_str for t in trace.tokens[1:]) != full:
        raise ValueError("tokens do not reconstruct the text; span mapping unreliable")

    probs = trace.next_token_probs()
    tokenizer = (trace._model or None) and trace._model.tokenizer

    out: list[dict[str, Any]] = []
    cursor = 0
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

        line_idx = full.count("\n", start, a)
        dist = probs[tok.index - 1]

        actual_id = tok.token_id
        actual_p = float(dist[actual_id])
        actual_rank = int((dist > dist[actual_id]).sum()) + 1

        top_p, top_id = dist.topk(top_k)
        candidates = [
            {
                "text": _visible(tokenizer.decode([int(tid)])),
                "token_id": int(tid),
                "probability": float(p),
                "rank": r + 1,
            }
            for r, (p, tid) in enumerate(zip(top_p.tolist(), top_id.tolist()))
        ]

        out.append({
            "token_index": tok.index,
            "text": s.replace("\n", "").lstrip(" "),
            "leading_space": s[:1] == " ",
            "line": line_idx,
            "actual": {"token_id": actual_id, "probability": actual_p, "rank": actual_rank},
            "candidates": candidates,
        })
    return out


def extract(
    trace: Trace,
    excerpt: str,
    *,
    n_alternatives: int = 2,
) -> list[dict[str, Any]]:
    """The cloud of unknowing's view: the actual word plus its top
    `n_alternatives` *excluding* the actual token. Derived from
    `extract_ranked` so the two pieces share one forward pass and one walk."""
    ranked = extract_ranked(trace, excerpt, top_k=n_alternatives + 6)
    out: list[dict[str, Any]] = []
    for p in ranked:
        actual_id = p["actual"]["token_id"]
        alternatives = [c for c in p["candidates"] if c["token_id"] != actual_id][:n_alternatives]
        out.append({
            "token_index": p["token_index"],
            "text": p["text"],
            "leading_space": p["leading_space"],
            "line": p["line"],
            "actual": {"probability": p["actual"]["probability"], "rank": p["actual"]["rank"]},
            "alternatives": alternatives,
        })
    return out


def _alt_opacity(
    p: float, lo: float, hi: float, gamma: float = 0.45,
    clip: tuple[float, float] = (0.10, 0.88),
) -> float:
    """Probability → ink. Concave (gamma < 1) so a faint alternative still
    registers, while a near-miss darkens toward the weight of the real word."""
    o = lo + (hi - lo) * (max(0.0, min(1.0, p)) ** gamma)
    return round(max(clip[0], min(clip[1], o)), 4)


def column_layout(
    predictions: list[dict[str, Any]],
    *,
    page: Page,
    font: str,
    size_actual_pt: float,
    line_height_mm: float,
    space_frac: float,
    cone_above_mm: float,
    width_texts: list[list[str]] | None = None,
    align: str = "left",
) -> list[dict[str, Any]]:
    """Stable column geometry, locked to the text flow: for each prediction,
    its column centre-x and main baseline-y. Shared by the cloud (alternatives
    float above each column) and the descent (each rank is drawn on the
    baseline in the same columns) — so the columns never move when a different
    rank is promoted to the main line. The block is vertically centred,
    reserving `cone_above_mm` above the first baseline for the cloud.

    By default a column is as wide as the actual word. Pass `width_texts` (a
    per-prediction list of candidate strings) to size each column to its widest
    candidate instead — so a promoted rank that is longer than the original
    word still fits without colliding with its neighbours.

    `align` is `"left"` (start at the left margin; the A4 default) or
    `"center"` (each line's ink is centred on the page, so single-line
    pages of unequal length still share a visual scale).
    """
    if align not in ("left", "center"):
        raise ValueError(f"align must be 'left' or 'center', got {align!r}")

    by_line: dict[int, list[tuple[int, dict]]] = {}
    for i, p in enumerate(predictions):
        by_line.setdefault(p["line"], []).append((i, p))
    n_lines = max(by_line) + 1 if by_line else 0

    em = size_actual_pt * (25.4 / 72.0)
    space_w = space_frac * em
    descender_pad = em * 0.4
    block_h = cone_above_mm + max(0, n_lines - 1) * line_height_mm + descender_pad
    baseline0 = (page.height_mm - block_h) / 2.0 + cone_above_mm

    cols: list[dict[str, Any]] = [{} for _ in predictions]
    for line_idx in range(n_lines):
        baseline = baseline0 + line_idx * line_height_mm
        items = by_line.get(line_idx, [])
        measured: list[tuple[int, dict, float]] = []
        line_w = 0.0
        for i, p in items:
            if p["leading_space"]:
                line_w += space_w
            texts = width_texts[i] if width_texts else [p["text"]]
            width = max((measure(t, size_actual_pt, font)["width"] for t in texts), default=0.0)
            measured.append((i, p, width))
            line_w += width
        cursor = (page.width_mm - line_w) / 2.0 if align == "center" else page.margin_mm
        for i, p, width in measured:
            if p["leading_space"]:
                cursor += space_w
            cols[i] = {"center_x": cursor + width / 2.0, "baseline_y": baseline,
                       "width": width, "line": line_idx}
            cursor += width
    return cols


def build_poem(
    predictions: list[dict[str, Any]],
    *,
    source_text: str = "",
    title: str = "The cloud of unknowing",
    page: Page | None = None,
    font: str = "hershey-roman",
    size_actual_pt: float = 13.0,
    alt_sizes_pt: tuple[float, ...] = (9.0, 7.0),
    alt_offsets_mm: tuple[float, ...] = (5.6, 4.6),
    alt_opacity_ranges: tuple[tuple[float, float], ...] = ((0.30, 0.78), (0.20, 0.55)),
    alt_opacity_clip: tuple[float, float] = (0.10, 0.88),
    line_height_mm: float = 24.0,
    space_frac: float = 0.55,
    align: str = "left",
    params: dict[str, Any] | None = None,
) -> PoemObject:
    """Lay the extracted predictions out as a PoemObject. Pure geometry — no
    model, no torch — so the page is fast to rework.

    Actual words flow left-to-right on their line at full weight; each word's
    alternatives float centred above it, stepping down in size and opacity.
    """
    page = page or Page(width_mm=210.0, height_mm=297.0, margin_mm=18.0)
    n_alt = min(len(alt_sizes_pt), len(alt_offsets_mm), len(alt_opacity_ranges))

    poem = PoemObject(
        swatch=SWATCH,
        title=title,
        source_text=source_text,
        params={
            "font": font,
            "size_actual_pt": size_actual_pt,
            "alt_sizes_pt": list(alt_sizes_pt),
            "n_alternatives": n_alt,
            "opacity": "probability-scaled",
            "align": align,
            **(params or {}),
        },
        page=page,
    )
    if not predictions:
        return poem

    cone_above = sum(alt_offsets_mm[:n_alt]) + alt_sizes_pt[n_alt - 1] * (25.4 / 72.0)
    cols = column_layout(
        predictions, page=page, font=font, size_actual_pt=size_actual_pt,
        line_height_mm=line_height_mm, space_frac=space_frac, cone_above_mm=cone_above,
        align=align,
    )

    for p, col in zip(predictions, cols):
        poem.add_text(
            p["text"], col["center_x"], col["baseline_y"],
            size_pt=size_actual_pt, opacity=1.0, font=font,
            anchor="center-baseline",
            annotation={"role": "actual", **p["actual"]},
        )
        y = col["baseline_y"]
        for k in range(min(n_alt, len(p["alternatives"]))):
            alt = p["alternatives"][k]
            y -= alt_offsets_mm[k]
            lo, hi = alt_opacity_ranges[k]
            poem.add_text(
                alt["text"], col["center_x"], y,
                size_pt=alt_sizes_pt[k],
                opacity=_alt_opacity(alt["probability"], lo, hi, clip=alt_opacity_clip),
                font=font,
                anchor="center",
                annotation={
                    "role": "alternative",
                    "above": k + 1,
                    "rank": alt["rank"],
                    "probability": alt["probability"],
                },
            )
    return poem


def from_trace(trace: Trace, excerpt: str, **kw) -> PoemObject:
    """Convenience: one forward pass to a finished page. `kw` flows to
    build_poem; `n_alternatives` (if given) flows to extract."""
    n_alt_extract = kw.pop("n_alternatives", 2)
    predictions = extract(trace, excerpt, n_alternatives=n_alt_extract)
    poem = build_poem(predictions, source_text=excerpt, **kw)
    return poem
