"""TTF outlines -> the point files Ilan's `Typewriter` streams off the SD card.

This is a Python port of `fonts/fontgen.py` in **stepdance-typewrite**, kept
close enough to the original that the two write byte-comparable files, and
extended in the three places florilegia needs more:

1. **any codepoint**, not just ASCII 32-126 (see `codepage.py` for how a
   French repertoire gets onto a machine that can only name files 32-126);
2. **measurement** — point counts and pen-down path length, so the cost of a
   glyph is visible before it is streamed one line at a time off a card;
3. **layout in Python** — `text_polylines()` reproduces the firmware's advance
   and newline arithmetic, so a page can be previewed, or sent to the iDraw as
   SVG, without a plotter in the room.

The file format, from `Typewriter::stream_from_glyph()` in `lib/interfaces.cpp`:

    start 0.54297 0.0      <- pen goes DOWN here, first point of a contour
    point 0.53958 0.0093   <- pen stays down
    ...
    stop 0.54297 0.0       <- pen goes UP here, last point of a contour

One file per character, named for its decimal code (`65.txt` is `A`), plus an
`advance.txt` of `<code> <width>` lines. **All coordinates are in em units** —
the firmware multiplies them by `character_height_mm`, so an em is the unit of
type size, exactly as in metal.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

ASCII_PRINTABLE = [chr(c) for c in range(32, 127)]

FIRMWARE_SLOTS = range(32, 127)


@dataclass
class Glyph:
    """One character's outline, in em units, flattened to polylines."""

    char: str
    contours: list[list[tuple[float, float]]] = field(default_factory=list)
    advance: float = 0.0
    font_name: str = ""

    @property
    def codepoint(self) -> int:
        return ord(self.char)

    @property
    def num_points(self) -> int:
        return sum(len(c) for c in self.contours)

    @property
    def path_length_em(self) -> float:
        """Pen-*down* travel only — the sum of the contours, not the jumps
        between them. In em; multiply by character height in mm for mm."""
        total = 0.0
        for contour in self.contours:
            for (x0, y0), (x1, y1) in zip(contour, contour[1:]):
                total += math.hypot(x1 - x0, y1 - y0)
        return total

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """(x_min, y_min, x_max, y_max) in em. Empty glyphs give zeros."""
        pts = [p for c in self.contours for p in c]
        if not pts:
            return (0.0, 0.0, 0.0, 0.0)
        xs, ys = zip(*pts)
        return (min(xs), min(ys), max(xs), max(ys))

    def scaled(self, height_mm: float) -> list[list[tuple[float, float]]]:
        """The contours in mm, at the given em height — what the pen does."""
        return [[(x * height_mm, y * height_mm) for x, y in c] for c in self.contours]

    def to_sd_text(self, precision: int = 5) -> str:
        """The exact contents of `<font>/<code>.txt`."""
        lines = []
        for contour in self.contours:
            last = len(contour) - 1
            for i, (x, y) in enumerate(contour):
                kind = "start" if i == 0 else "stop" if i == last else "point"
                lines.append(f"{kind} {round(x, precision)} {round(y, precision)}\n")
        return "".join(lines)

    def __repr__(self) -> str:
        return (
            f"Glyph({self.char!r} u+{self.codepoint:04x} "
            f"{len(self.contours)} contours, {self.num_points} points, "
            f"advance {self.advance:.4f} em)"
        )


class StrokeFont:
    """A TTF, read as polylines a plotter can walk.

    `segment_length` is the flattening tolerance, **in font units** (the same
    knob as fontgen's `segmentLength=20`). Smaller means smoother curves and
    more points; every point is one line read off the SD card and one slot in
    the interpolator queue, so it is a real cost, not a free quality dial.
    Use `density_table()` to see the trade before committing a card.
    """

    def __init__(self, font_file: str | Path, segment_length: float = 20.0,
                 remove_overlaps: bool = True, font_number: int | None = None):
        from fontTools.ttLib import TTFont
        from fontTools.ttLib.removeOverlaps import removeOverlaps

        self.path = Path(font_file)
        self.name = self.path.stem
        self.segment_length = segment_length
        kwargs = {} if font_number is None else {"fontNumber": font_number}
        self._font = TTFont(str(self.path), **kwargs)
        if remove_overlaps:
            removeOverlaps(self._font)
        self._glyph_set = self._font.getGlyphSet()
        self._cmap = self._font.getBestCmap()
        self.units_per_em = self._font["head"].unitsPerEm
        self._cache: dict[str, Glyph] = {}


    def has(self, char: str) -> bool:
        """Does the font actually contain this character?"""
        return ord(char) in self._cmap

    def missing(self, chars) -> list[str]:
        return [c for c in chars if not self.has(c)]

    def glyph(self, char: str) -> Glyph:
        """One character, flattened. Cached — flattening is the slow part."""
        if char in self._cache:
            return self._cache[char]

        from fontTools.pens.recordingPen import DecomposingRecordingPen, RecordingPen
        from fontPens.flattenPen import FlattenPen

        if not self.has(char):
            raise KeyError(
                f"{char!r} (u+{ord(char):04x}) is not in {self.name}. "
                f"Check StrokeFont.missing() before writing a font folder."
            )
        name = self._cmap[ord(char)]

        decomposed = DecomposingRecordingPen(self._glyph_set)
        self._glyph_set[name].draw(decomposed)
        recording = RecordingPen()
        flatten = FlattenPen(
            recording, approximateSegmentLength=self.segment_length, segmentLines=True
        )
        decomposed.replay(flatten)

        glyph = Glyph(char=char, font_name=self.name)
        contour: list[tuple[float, float]] = []
        for op, args in recording.value:
            if op in ("moveTo", "lineTo"):
                contour.append(tuple(self._em(v) for v in args[0]))
            elif op == "closePath":
                if contour:
                    glyph.contours.append(list(contour))
                contour.clear()
        if contour:
            glyph.contours.append(list(contour))
        glyph.advance = self._em(self._glyph_set[name].width)

        self._cache[char] = glyph
        return glyph

    def _em(self, font_units: float) -> float:
        return font_units / self.units_per_em

    def segment_for_mm(self, mm: float, height_mm: float = 10.0) -> float:
        """The `segment_length` that gives segments of about `mm` on paper.

        `segment_length` is in *font units*, so the same number means different
        densities in different fonts — a 1000-upem OTF and a 2048-upem TTF are
        two different rulers. This converts from the only unit that matters,
        which is how far the pen actually travels between points.
        """
        return mm / height_mm * self.units_per_em


    def density_table(self, sample: str = "aeionrstAE", height_mm: float = 10.0,
                      lengths=(5, 10, 20, 40, 80)) -> list[dict]:
        """Points and pen travel per glyph at several flattening tolerances.

        Reads the same characters at each setting so the numbers are
        comparable. Costs a re-flatten per row, so keep `sample` short.
        """
        keep, rows = self.segment_length, []
        try:
            for seg in lengths:
                self.segment_length, self._cache = seg, {}
                glyphs = [self.glyph(c) for c in sample if self.has(c)]
                n = max(len(glyphs), 1)
                rows.append({
                    "segment_length": seg,
                    "mm_per_segment": round(self._em(seg) * height_mm, 4),
                    "points_per_glyph": round(sum(g.num_points for g in glyphs) / n, 1),
                    "mm_per_glyph": round(
                        sum(g.path_length_em for g in glyphs) * height_mm / n, 2),
                })
        finally:
            self.segment_length, self._cache = keep, {}
        return rows


    def text_polylines(self, text: str, height_mm: float = 10.0,
                       line_spacing_fraction: float = 1.2,
                       origin: tuple[float, float] = (0.0, 0.0),
                       codepage=None) -> list[list[tuple[float, float]]]:
        """The pen path for a string, in mm — the firmware's own arithmetic.

        Mirrors `Typewriter::loop()`: each glyph is drawn at the current
        character origin, then the origin advances by that glyph's width;
        `\\n` returns x to the line start and drops y by
        `character_height_mm * line_spacing_fraction`. Y is up, as in the font.

        Pass a `Codepage` to see the page *as the machine will draw it* —
        characters it cannot reach come back missing rather than silently
        correct.
        """
        x0, y0 = origin
        x, y = x0, y0
        out: list[list[tuple[float, float]]] = []
        for ch in text:
            if ch == "\n":
                x, y = x0, y - height_mm * line_spacing_fraction
                continue
            if codepage is not None and ch not in codepage:
                ch = codepage.fallback(ch)
                if ch is None:
                    continue
            if not self.has(ch):
                continue
            g = self.glyph(ch)
            for contour in g.scaled(height_mm):
                out.append([(px + x, py + y) for px, py in contour])
            x += g.advance * height_mm
        return out

    def measure(self, text: str, height_mm: float = 10.0,
                line_spacing_fraction: float = 1.2) -> dict:
        """Width, height, point count and pen-down travel for a string."""
        polys = self.text_polylines(text, height_mm, line_spacing_fraction)
        pts = [p for c in polys for p in c]
        if not pts:
            return {"width_mm": 0.0, "height_mm": 0.0, "points": 0, "pen_down_mm": 0.0}
        xs, ys = zip(*pts)
        travel = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for c in polys for a, b in zip(c, c[1:])
        )
        return {
            "width_mm": round(max(xs) - min(xs), 2),
            "height_mm": round(max(ys) - min(ys), 2),
            "points": len(pts),
            "pen_down_mm": round(travel, 1),
        }


    def write_sd_font(self, out_dir: str | Path, chars=None, codepage=None,
                      precision: int = 5, height_scale: float = 1.0) -> dict:
        """Write a font folder for the SD card. Returns a small report.

        `chars` defaults to printable ASCII, which is what fontgen does.
        With a `Codepage`, each character is filed under the *slot* the
        codepage assigns it rather than its own codepoint — so `é` can live in
        the file the firmware opens for `^`. Where a mapped character and a
        plain ASCII one want the same slot, the mapped one wins and the
        displaced one is named in the report: a font folder must not quietly
        contain a different alphabet than you think it does.

        `height_scale` multiplies every coordinate and advance. Useful when a
        font's cap height sits low in the em and 10 mm of em reads as 7 mm of
        letter; leave it at 1.0 to match fontgen exactly.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        chars = list(chars) if chars is not None else ASCII_PRINTABLE

        claims: dict[int, str] = {}
        skipped, displaced = [], []
        for ch in chars:
            slot = codepage.slot(ch) if codepage is not None else ord(ch)
            if slot not in FIRMWARE_SLOTS:
                skipped.append((ch, f"slot {slot} outside the firmware's 32-126"))
                continue
            if not self.has(ch):
                skipped.append((ch, "not in this font"))
                continue
            held = claims.get(slot)
            if held is not None:
                mapped = codepage is not None and codepage.slot(ch) != ord(ch)
                if mapped:
                    displaced.append((held, slot, ch))
                    claims[slot] = ch
                else:
                    displaced.append((ch, slot, held))
                continue
            claims[slot] = ch

        written, advances = [], []
        for slot, ch in sorted(claims.items()):
            g = self.glyph(ch)
            if height_scale != 1.0:
                g = Glyph(
                    char=ch, font_name=self.name,
                    contours=[[(x * height_scale, y * height_scale) for x, y in c]
                              for c in g.contours],
                    advance=g.advance * height_scale,
                )
            if not g.contours and ch != " ":
                skipped.append((ch, "flattened to zero contours — check the glyph"))
            (out / f"{slot}.txt").write_text(g.to_sd_text(precision))
            advances.append((slot, round(g.advance, precision)))
            written.append((ch, slot, g.num_points))

        (out / "advance.txt").write_text(
            "".join(f"{slot} {adv}\n" for slot, adv in advances)
        )
        return {
            "dir": str(out),
            "written": len(written),
            "skipped": skipped,
            "displaced": displaced,
            "total_points": sum(n for _, _, n in written),
            "bytes": sum(f.stat().st_size for f in out.iterdir() if f.is_file()),
        }


def polylines_to_svg(polylines, path, page_mm=(100.0, 100.0), stroke_mm=0.3,
                     margin_mm=5.0, flip_y=True):
    """Write mm polylines to a plottable SVG (1 user unit = 1 mm).

    Font coordinates run Y-up; SVG runs Y-down, so `flip_y` mirrors them and
    seats the artwork against the top-left margin.
    """
    path = Path(path)
    pts = [p for c in polylines for p in c]
    if not pts:
        raise ValueError("nothing to draw")
    xs, ys = zip(*pts)
    dx = margin_mm - min(xs)
    dy = (margin_mm + max(ys)) if flip_y else (margin_mm - min(ys))
    sy = -1 if flip_y else 1

    w, h = page_mm
    body = []
    for contour in polylines:
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{x + dx:.3f},{sy * y + dy:.3f}"
            for i, (x, y) in enumerate(contour)
        )
        body.append(f'<path d="{d}"/>')
    path.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" '
        f'viewBox="0 0 {w} {h}">\n'
        f'<g fill="none" stroke="black" stroke-width="{stroke_mm}" '
        f'stroke-linecap="round" stroke-linejoin="round">\n'
        + "\n".join(body)
        + "\n</g>\n</svg>\n"
    )
    return path
