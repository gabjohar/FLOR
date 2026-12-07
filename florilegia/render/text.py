"""Shared text-to-strokes module.

Both render/svg.py and render/lineus.py call into this. Given a string and
an (x, y) anchor in mm, return a list of polylines (each polyline a list of
(x_mm, y_mm) points) that traces the glyphs once. Hershey single-stroke
fonts are the target — outline fonts (TTF/OTF) are wrong for a plotter.

Backed by vpype's bundled Hershey fonts (`futural`, `rowmans`, ...). vpype
gives us single-stroke polylines as complex-number arrays; we convert them
to mm-space (x, y), measure their extent, and re-anchor them to the caller's
point. The y-axis runs *downward* (page/SVG convention); vpype's Hershey
geometry already follows that convention (caps above the baseline are at
negative y, descenders below at positive y), so no flip is needed.

A point size is read as a typographic point and converted to millimetres
(1 pt = 25.4/72 mm); that millimetre value is the font's em. Cap height is
roughly two-thirds of it.
"""
from __future__ import annotations

from functools import lru_cache

import vpype

MM_PER_PT = 25.4 / 72.0

_FONT_ALIASES = {
    "hershey-simplex": "futural",
    "hershey-sans": "futural",
    "hershey-roman": "rowmans",
    "hershey-roman-duplex": "rowmand",
    "hershey-script": "scripts",
    "hershey-gothic": "gothiceng",
}

_ANCHORS = {"left-baseline", "left-center", "center", "center-baseline"}


def _resolve_font(font: str) -> str:
    if font in _FONT_ALIASES:
        return _FONT_ALIASES[font]
    if font in vpype.FONT_NAMES:
        return font
    return "futural"


def _raw_polylines(text: str, size_mm: float, font: str) -> list[list[tuple[float, float]]]:
    """vpype Hershey strokes for `text`, in the font's own placement frame."""
    if not text:
        return []
    lc = vpype.text_line(text, font_name=_resolve_font(font), size=size_mm)
    out: list[list[tuple[float, float]]] = []
    for line in lc:
        out.append([(float(p.real), float(p.imag)) for p in line])
    return out


def _bbox(polylines: list[list[tuple[float, float]]]) -> tuple[float, float, float, float]:
    xs = [p[0] for pl in polylines for p in pl]
    ys = [p[1] for pl in polylines for p in pl]
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), max(xs), min(ys), max(ys))


@lru_cache(maxsize=256)
def _baseline_y(size_mm: float, font: str) -> float:
    """The y of the baseline in vpype's placement frame, taken as the bottom
    of a glyph with no descender (`x`). Constant for a given size/font, so we
    can align the baselines of words that do and don't have descenders."""
    _, _, _, maxy = _bbox(_raw_polylines("x", size_mm, font))
    return maxy


def measure(text: str, size_pt: float = 12.0, font: str = "hershey-simplex") -> dict:
    """Geometry of `text` without placing it: width and extents in mm, plus
    the baseline offset. `width` is the advance to use when flowing text."""
    size_mm = size_pt * MM_PER_PT
    polylines = _raw_polylines(text, size_mm, font)
    minx, maxx, miny, maxy = _bbox(polylines)
    return {
        "width": maxx - minx,
        "min_x": minx,
        "max_x": maxx,
        "min_y": miny,
        "max_y": maxy,
        "baseline": _baseline_y(size_mm, font),
    }


def text_to_strokes(
    text: str,
    x_mm: float,
    y_mm: float,
    size_pt: float = 12.0,
    font: str = "hershey-simplex",
    anchor: str = "left-baseline",
) -> list[list[tuple[float, float]]]:
    """Stroke polylines for `text`, translated so that `anchor` lands on
    (x_mm, y_mm). Returns a list of polylines, each a list of (x, y) in mm."""
    if anchor not in _ANCHORS:
        raise ValueError(f"unknown anchor {anchor!r}; expected one of {sorted(_ANCHORS)}")
    size_mm = size_pt * MM_PER_PT
    polylines = _raw_polylines(text, size_mm, font)
    if not polylines:
        return []

    minx, maxx, miny, maxy = _bbox(polylines)
    if anchor == "left-baseline":
        ref = (minx, _baseline_y(size_mm, font))
    elif anchor == "center-baseline":
        ref = ((minx + maxx) / 2.0, _baseline_y(size_mm, font))
    elif anchor == "left-center":
        ref = (minx, (miny + maxy) / 2.0)
    else:
        ref = ((minx + maxx) / 2.0, (miny + maxy) / 2.0)

    dx, dy = x_mm - ref[0], y_mm - ref[1]
    return [[(px + dx, py + dy) for px, py in pl] for pl in polylines]
