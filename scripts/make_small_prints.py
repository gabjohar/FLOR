"""Re-export committed specimens as tiny single-pen prints (~100x100 mm).

Reads the finished PoemObject JSON in `specimens/` and re-fits it for a small
pen plotter. No model, no torch -- pure geometry, runs in seconds.

    python scripts/make_small_prints.py                 # build everything
    python scripts/make_small_prints.py --page 120 90   # different machine
    python scripts/make_small_prints.py --no-preview    # skip the PNGs

Each print is emitted twice:

    <name>.svg          plot-ready -- no background, solid strokes, mm units
    <name>.preview.png  the same page rasterised on white, to check by eye

Three framings of each swatch, because a single pen changes the piece:

    *-full    the whole composition, ghosts kept, filling the square. The
              actual piece, miniaturised -- smallest type, densest page.
    *-detail  the largest fragment that still sets generously. Legible at
              arm's length; gives up the shape of the whole poem.
    *-plain   the whole poem with the ghost layer dropped. The safe one:
              nothing on the page is near the pen's limit.

The A4 originals in `specimens/<swatch>/` are never touched.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from florilegia.poems._base import Page, PoemObject
from florilegia.render.smallformat import (
    MAIN_ROLES, crop_lines, filter_roles, main_size_pt, refit, render_plot_svg,
    report, verse_baselines,
)

OUT_DIR = ROOT / "specimens" / "small-format"

SOURCES = [
    ("cloud-of-unknowing/dry_salvages_v.json",       "cloud-of-unknowing", 0),
    ("cloud-descent/dry_salvages_v.1-rank1.json",    "cloud-descent-rank1", 0),
    ("cloud-drift/dry_salvages_v.1-gen1.json",       "cloud-drift-gen1",    0),
]


DETAIL_LINES = 3
DETAIL_MIN_GAIN = 1.15


def build(src: Path, stem: str, start: int, page: Page, preview: bool) -> list[dict]:
    poem = PoemObject.load(src)
    n_lines = len(verse_baselines(poem))
    plain = filter_roles(poem, MAIN_ROLES)

    n_detail = min(DETAIL_LINES, n_lines)
    full = refit(crop_lines(poem, 0, n_lines), page)
    detail = refit(crop_lines(poem, start, n_detail), page)

    variants = [
        ("full",  full, n_lines),
        ("plain", refit(crop_lines(plain, 0, n_lines), page), n_lines),
    ]
    gain = main_size_pt(detail) / max(main_size_pt(full), 1e-6)
    if gain >= DETAIL_MIN_GAIN:
        variants.insert(1, ("detail", detail, n_detail))
    else:
        print(f"   ({stem}: no detail variant -- cropping to {n_detail} lines "
              f"gains only {gain:.2f}x type size, width is the constraint)")

    rows: list[dict] = []
    for suffix, fitted, used in variants:
        fitted.params = {**fitted.params, "small_format_variant": suffix}
        name = f"{stem}-{suffix}"
        render_plot_svg(fitted, OUT_DIR / f"{name}.svg")
        fitted.save(OUT_DIR / f"{name}.json")

        r = report(fitted)
        r.update(name=name, source=src.name, lines=f"{used}/{n_lines}")
        rows.append(r)

        if preview:
            _write_preview(fitted, OUT_DIR / f"{name}.preview.png", page)
    return rows


def _write_preview(poem: PoemObject, png: Path, page: Page) -> None:
    """Rasterise on white so the page can be checked by eye.

    Uses macOS `qlmanage` rather than cairosvg, to avoid depending on cairo's
    native libraries. qlmanage forces a square thumbnail, which is harmless
    here only because these pages are square -- check the aspect if you ever
    pass a non-square --page.

    Best-effort by design: the plot SVGs are the deliverable, not the PNGs.
    """
    tmp = png.with_name(png.stem + ".bg.svg")
    try:
        render_plot_svg(poem, tmp, background=True)
        out = png.parent / f"{tmp.name}.png"
        subprocess.run(["qlmanage", "-t", "-s", "1000", "-o", str(png.parent), str(tmp)],
                       check=True, capture_output=True, timeout=60)
        out.replace(png)
    except Exception as exc:
        print(f"   (no preview for {png.stem}: {type(exc).__name__}: {exc})",
              file=sys.stderr)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--page", nargs=2, type=float, default=[100.0, 100.0],
                    metavar=("W_MM", "H_MM"), help="drawable area (default 100 100)")
    ap.add_argument("--margin", type=float, default=7.0, help="inset in mm (default 7)")
    ap.add_argument("--no-preview", action="store_true", help="skip the PNG rasters")
    args = ap.parse_args()

    page = Page(width_mm=args.page[0], height_mm=args.page[1], margin_mm=args.margin)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for rel, stem, start in SOURCES:
        src = ROOT / "specimens" / rel
        if not src.exists():
            print(f"!! missing {src}", file=sys.stderr)
            continue
        rows += build(src, stem, start, page, preview=not args.no_preview)

    print(f"\n{page.width_mm:g}x{page.height_mm:g}mm page, {page.margin_mm:g}mm margin\n")
    head = f"{'print':<26}{'lines':>7}{'main pt':>9}{'min cap':>9}{'strokes':>9}{'ink mm':>14}  fits"
    print(head)
    print("-" * len(head))
    for r in rows:
        ink = f"{r['ink_mm'][0]:g}x{r['ink_mm'][1]:g}"
        print(f"{r['name']:<26}{r['lines']:>7}{r['main_pt']:>9.1f}"
              f"{r['smallest_cap_mm']:>8.2f}mm{r['strokes']:>9}{ink:>14}"
              f"  {'yes' if r['within_margins'] else 'NO'}")
    print(f"\n-> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
