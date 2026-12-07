"""SVG renderer: PoemObject → .svg file.

Used for web preview, archival, and as input to desktop pen plotters
(AxiDraw etc.) via axicli/vpype. Every glyph is drawn as Hershey single
strokes (via render/text.py), never as filled outlines — so what the screen
shows is what the pen will draw.

Opacity is a screen affordance: a single-pen plotter cannot vary ink
darkness, so the cloud's "lighter / lighter still" also rides on glyph
*size*, which the plotter can render. The SVG keeps both.
"""
from __future__ import annotations

from pathlib import Path

import svgwrite

from florilegia.poems import PoemObject
from florilegia.poems._base import LineElement, TextElement
from florilegia.render.text import text_to_strokes


def _stroke_width_mm(size_pt: float) -> float:
    """A hairline that thins with the type size, so the faint upper words of
    the cloud also read as physically lighter, not only paler."""
    return max(0.18, min(0.45, 0.022 * size_pt))


def _fmt(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(round(x, 3), round(y, 3)) for x, y in pts]


def render_svg(poem: PoemObject, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    w, h = poem.page.width_mm, poem.page.height_mm
    dwg = svgwrite.Drawing(
        str(path), size=(f"{w}mm", f"{h}mm"), viewBox=f"0 0 {w} {h}"
    )
    dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))

    for el in poem.elements:
        if isinstance(el, TextElement):
            polylines = text_to_strokes(
                el.content, el.x_mm, el.y_mm,
                size_pt=el.size_pt, font=el.font, anchor=el.anchor,
            )
            sw = _stroke_width_mm(el.size_pt)
            for pl in polylines:
                if len(pl) < 2:
                    continue
                dwg.add(dwg.polyline(
                    points=_fmt(pl),
                    fill="none",
                    stroke="black",
                    stroke_width=sw,
                    stroke_opacity=el.opacity,
                    stroke_linecap="round",
                    stroke_linejoin="round",
                ))
        elif isinstance(el, LineElement):
            dwg.add(dwg.line(
                start=(round(el.from_mm[0], 3), round(el.from_mm[1], 3)),
                end=(round(el.to_mm[0], 3), round(el.to_mm[1], 3)),
                stroke="black",
                stroke_width=el.weight_mm,
                stroke_opacity=el.opacity,
                stroke_linecap="round",
            ))

    dwg.save()
    return path


def _draw_into(dwg, target, poem: PoemObject) -> None:
    """Add a poem's strokes to an svgwrite container (the drawing or a group)."""
    for el in poem.elements:
        if isinstance(el, TextElement):
            sw = _stroke_width_mm(el.size_pt)
            for pl in text_to_strokes(el.content, el.x_mm, el.y_mm,
                                      size_pt=el.size_pt, font=el.font, anchor=el.anchor):
                if len(pl) < 2:
                    continue
                target.add(dwg.polyline(
                    points=_fmt(pl), fill="none", stroke="black", stroke_width=sw,
                    stroke_opacity=el.opacity, stroke_linecap="round", stroke_linejoin="round",
                ))
        elif isinstance(el, LineElement):
            target.add(dwg.line(
                start=(round(el.from_mm[0], 3), round(el.from_mm[1], 3)),
                end=(round(el.to_mm[0], 3), round(el.to_mm[1], 3)),
                stroke="black", stroke_width=el.weight_mm,
                stroke_opacity=el.opacity, stroke_linecap="round",
            ))


def render_frames_animated(
    frames: list[PoemObject], path: str | Path, *, hold_s: float = 1.3
) -> Path:
    """Write a sequence of poem frames into ONE self-contained SVG that cycles
    through them (SMIL, holds each frame `hold_s`). Opens in a browser as the
    regeneration animation; each frame is also a valid static page on its own.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].page.width_mm, frames[0].page.height_mm
    dwg = svgwrite.Drawing(str(path), size=(f"{w}mm", f"{h}mm"), viewBox=f"0 0 {w} {h}")
    dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))

    n = len(frames)
    key_times = ";".join(f"{i / n:.4f}" for i in range(n + 1))
    for i, poem in enumerate(frames):
        g = dwg.g(opacity=0)
        values = [1 if j == i else 0 for j in range(n)] + [1 if i == 0 else 0]
        g.add(svgwrite.animate.Animate(
            attributeName="opacity",
            values=";".join(str(v) for v in values),
            keyTimes=key_times,
            dur=f"{hold_s * n:.3f}s",
            calcMode="discrete",
            repeatCount="indefinite",
        ))
        _draw_into(dwg, g, poem)
        dwg.add(g)

    dwg.save()
    return path
