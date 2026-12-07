"""Small-format re-export: an existing PoemObject → a tiny single-pen page.

The anthology's specimens are composed for A4 and a full plotter: 120-160 mm
of ink, three type sizes, opacity carrying probability. A ~100x100 mm pen
plotter has none of that. Scaling an A4 page down by half does not produce a
small print, it produces an illegible one -- the ghosts land near 1 mm cap
height and close up into scribble.

So this module does two things, in this order:

  crop   -- take a contiguous window of verse lines, not the whole page
  refit  -- uniformly scale that window to fill the small page

Cropping first is what buys the scale back. Three verse lines of the cloud
fill a 100 mm square at very close to the original's type size; all six do
not. `auto_fit` picks the largest window that still clears a legibility
floor, so the caller asks for "as much as fits" rather than guessing.

Nothing here mutates the source poem, and nothing here touches a model --
it reads committed specimen JSON and emits geometry. The full-plotter
specimens in `specimens/` are untouched by design.

Single pen means opacity is gone: every stroke draws solid. The cloud's
"lighter / lighter still" then rides entirely on glyph *size*, which the
plotter can still render -- see `render_plot_svg`.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import svgwrite

from florilegia.poems._base import LineElement, Page, PoemObject, TextElement
from florilegia.render.text import MM_PER_PT, text_to_strokes

MAIN_ROLES = ("main", "actual")
CAPTION_ROLES = ("caption",)

MIN_MAIN_PT = 8.0


def _element_strokes(el: Any) -> list[list[tuple[float, float]]]:
    """Every polyline an element will actually put on the page, in mm."""
    if isinstance(el, TextElement):
        return text_to_strokes(
            el.content, el.x_mm, el.y_mm,
            size_pt=el.size_pt, font=el.font, anchor=el.anchor,
        )
    if isinstance(el, LineElement):
        return [[tuple(el.from_mm), tuple(el.to_mm)]]
    return []


def ink_bbox(elements: Iterable[Any]) -> tuple[float, float, float, float]:
    """(min_x, min_y, max_x, max_y) of the real strokes, in mm.

    Not the page box and not the anchor points -- the ink. Anchors sit at
    glyph centres/baselines, so a bbox built from them alone would clip the
    ascenders and the left edge of the first letter.
    """
    xs: list[float] = []
    ys: list[float] = []
    for el in elements:
        for pl in _element_strokes(el):
            for x, y in pl:
                xs.append(x)
                ys.append(y)
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def _role(el: Any) -> str | None:
    return (getattr(el, "annotation", None) or {}).get("role")


def verse_baselines(poem: PoemObject, tol_mm: float = 2.0) -> list[float]:
    """The y of each verse line, read off the main-role elements.

    The specimens don't record a line index, but the main words of a line all
    sit on one baseline, so the baselines *are* the line index. Clustered with
    a tolerance because a few are nudged by a fraction of a millimetre.
    """
    ys = sorted(el.y_mm for el in poem.elements
                if isinstance(el, TextElement) and _role(el) in MAIN_ROLES)
    out: list[float] = []
    for y in ys:
        if not out or y - out[-1] > tol_mm:
            out.append(y)
    return out


def _nearest_line(y: float, baselines: list[float]) -> int:
    return min(range(len(baselines)), key=lambda i: abs(baselines[i] - y))


def crop_lines(
    poem: PoemObject,
    start: int,
    count: int,
    *,
    keep_captions: bool = False,
) -> PoemObject:
    """A copy of `poem` holding only verse lines [start, start+count).

    Ghosts and alternatives have no line of their own -- they float above and
    below the word they belong to -- so each is assigned to the nearest main
    baseline and travels with it.
    """
    baselines = verse_baselines(poem)
    if not baselines:
        raise ValueError(f"no main-role elements found in {poem.swatch!r}")
    wanted = set(range(start, min(start + count, len(baselines))))

    kept: list[Any] = []
    for el in poem.elements:
        role = _role(el)
        if role in CAPTION_ROLES and not keep_captions:
            continue
        y = el.y_mm if isinstance(el, TextElement) else el.from_mm[1]
        if _nearest_line(y, baselines) in wanted:
            kept.append(copy.deepcopy(el))

    out = copy.deepcopy(poem)
    out.elements = kept
    out.params = {**out.params, "cropped_lines": [start, start + len(wanted)]}
    return out


def filter_roles(poem: PoemObject, keep: Iterable[str]) -> PoemObject:
    """A copy holding only elements whose annotation role is in `keep`.

    Dropping the ghost layer entirely is often the right call at 100 mm: the
    ghosts exist to be *almost* not there, and a pen that can only draw one
    darkness turns "almost not there" into "competing with the poem".
    """
    keep = set(keep)
    out = copy.deepcopy(poem)
    out.elements = [copy.deepcopy(el) for el in poem.elements if _role(el) in keep]
    out.params = {**out.params, "kept_roles": sorted(keep)}
    return out


def refit(poem: PoemObject, page: Page, *, max_scale: float | None = None) -> PoemObject:
    """Uniformly scale the poem's ink to fill `page` inside its margins.

    Anchor coordinates and `size_pt` scale by the same factor, which is what
    makes this a true uniform scale: the glyph strokes grow about their own
    anchor, the anchors grow about the ink's top-left. Centred on the page.
    """
    x0, y0, x1, y1 = ink_bbox(poem.elements)
    w, h = x1 - x0, y1 - y0
    avail_w = page.width_mm - 2 * page.margin_mm
    avail_h = page.height_mm - 2 * page.margin_mm
    if w <= 0 or h <= 0:
        raise ValueError("poem has no ink to fit")

    s = min(avail_w / w, avail_h / h)
    if max_scale is not None:
        s = min(s, max_scale)

    off_x = (page.width_mm - w * s) / 2.0
    off_y = (page.height_mm - h * s) / 2.0

    def fx(x: float) -> float:
        return off_x + (x - x0) * s

    def fy(y: float) -> float:
        return off_y + (y - y0) * s

    elements: list[Any] = []
    for el in poem.elements:
        if isinstance(el, TextElement):
            elements.append(replace(el, x_mm=fx(el.x_mm), y_mm=fy(el.y_mm),
                                    size_pt=el.size_pt * s))
        elif isinstance(el, LineElement):
            elements.append(replace(
                el,
                from_mm=(fx(el.from_mm[0]), fy(el.from_mm[1])),
                to_mm=(fx(el.to_mm[0]), fy(el.to_mm[1])),
                weight_mm=el.weight_mm * s,
            ))

    out = copy.deepcopy(poem)
    out.page = page
    out.elements = elements
    out.params = {**out.params, "refit_scale": round(s, 4)}
    return out


def main_size_pt(poem: PoemObject) -> float:
    """The type size of the poem's main line -- the number the legibility
    floor is judged against."""
    sizes = [el.size_pt for el in poem.elements
             if isinstance(el, TextElement) and _role(el) in MAIN_ROLES]
    return max(sizes) if sizes else 0.0


def auto_fit(
    poem: PoemObject,
    page: Page,
    *,
    start: int = 0,
    min_main_pt: float = MIN_MAIN_PT,
    max_scale: float | None = 1.0,
    keep_captions: bool = False,
) -> tuple[PoemObject, int]:
    """Largest contiguous window of verse lines from `start` that still lands
    the main line at >= `min_main_pt` once fitted. Returns (poem, n_lines).

    Falls back to a single line if even that can't clear the floor -- better a
    too-small honest print than a silent failure at plot time.

    Caveat worth knowing: on swatches whose ghosts spread wide (descent,
    drift) the binding constraint is width, not height, so maximising type
    size collapses the window to one verse line and leaves most of a square
    page empty. When the page is square, prefer a fixed window.
    """
    n_total = len(verse_baselines(poem))
    best: tuple[PoemObject, int] | None = None
    for count in range(min(n_total, 12), 0, -1):
        candidate = refit(crop_lines(poem, start, count, keep_captions=keep_captions),
                          page, max_scale=max_scale)
        if main_size_pt(candidate) >= min_main_pt:
            return candidate, count
        best = (candidate, count)
    assert best is not None
    return best


def render_plot_svg(
    poem: PoemObject,
    path: str | Path,
    *,
    stroke_mm: float = 0.25,
    background: bool = False,
    drop_below_pt: float = 0.0,
) -> Path:
    """Plot-ready SVG for a single-pen machine.

    Differs from `render.svg.render_svg` in three ways that matter at the
    machine: no background rectangle (a filled rect gets traced as a big box
    by some toolchains), no stroke-opacity (one pen draws one darkness, so
    asking for 0.3 just misleads the preview), and one constant hairline (the
    pen sets the real width). Page units are mm with a 1:1 viewBox, which is
    what vpype/axicli and most small-plotter front-ends expect.

    `drop_below_pt` discards type too small to survive the pen -- use it to
    strip a ghost layer rather than plot it as fuzz.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = poem.page.width_mm, poem.page.height_mm

    dwg = svgwrite.Drawing(str(path), size=(f"{w}mm", f"{h}mm"),
                           viewBox=f"0 0 {w:g} {h:g}")
    if background:
        dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))

    for el in poem.elements:
        if isinstance(el, TextElement) and el.size_pt < drop_below_pt:
            continue
        for pl in _element_strokes(el):
            if len(pl) < 2:
                continue
            dwg.add(dwg.polyline(
                points=[(round(x, 3), round(y, 3)) for x, y in pl],
                fill="none", stroke="black", stroke_width=stroke_mm,
                stroke_linecap="round", stroke_linejoin="round",
            ))
    dwg.save()
    return path


def report(poem: PoemObject) -> dict[str, Any]:
    """Numbers worth reading before sending a page to the pen: how big the
    smallest type actually is, and whether the ink stays inside the margins."""
    x0, y0, x1, y1 = ink_bbox(poem.elements)
    texts = [el for el in poem.elements if isinstance(el, TextElement)]
    sizes = sorted({round(el.size_pt, 2) for el in texts})
    n_strokes = sum(len(_element_strokes(el)) for el in poem.elements)
    m = poem.page.margin_mm
    return {
        "elements": len(poem.elements),
        "strokes": n_strokes,
        "ink_mm": (round(x1 - x0, 1), round(y1 - y0, 1)),
        "ink_box": tuple(round(v, 1) for v in (x0, y0, x1, y1)),
        "sizes_pt": sizes,
        "main_pt": round(main_size_pt(poem), 2),
        "smallest_cap_mm": round(min(sizes) * MM_PER_PT * (2 / 3), 2) if sizes else 0.0,
        "within_margins": (x0 >= m - 0.05 and y0 >= m - 0.05
                           and x1 <= poem.page.width_mm - m + 0.05
                           and y1 <= poem.page.height_mm - m + 0.05),
    }
