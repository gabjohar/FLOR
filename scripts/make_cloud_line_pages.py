"""Mint single-line cloud-of-unknowing pages from a cached predictions file.

No model, no torch. Filters an existing <slug>.predictions.json by `"line"`
and rebuilds each excerpt line as its own small-format page — same Page
size, larger alternatives, content centred.

    python scripts/make_cloud_line_pages.py
        # unattended L0 / L1 / L2 at the small-plotter defaults
    python scripts/make_cloud_line_pages.py \\
        --predictions specimens/cloud-of-unknowing/dry_salvages_v-unattended.predictions.json \\
        --page 148 105 --margin 10 \\
        --size-actual 16.5 --alt-sizes 13 10.5

Writes sibling files next to the predictions (or --out-dir):

    <stem>-L0.svg  +  <stem>-L0.json
    <stem>-L1.svg  +  <stem>-L1.json
    ...

Never writes the source <stem>.* files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from florilegia.poems import cloud_of_unknowing as cou
from florilegia.poems._base import Page
from florilegia.render.svg import render_svg

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREDICTIONS = (
    ROOT / "specimens" / "cloud-of-unknowing" / "dry_salvages_v-unattended.predictions.json"
)

DEFAULT_PAGE_MM = (148.0, 105.0)
DEFAULT_MARGIN_MM = 10.0
DEFAULT_SIZE_ACTUAL = 16.5
DEFAULT_ALT_SIZES = (13.0, 10.5)
DEFAULT_ALT_OFFSETS = (6.8, 5.6)
DEFAULT_ALT_OPACITY = ((0.62, 0.94), (0.52, 0.80))
DEFAULT_ALT_CLIP = (0.50, 0.96)


def _line_text(stacks: list[dict]) -> str:
    return "".join((" " if p["leading_space"] else "") + p["text"] for p in stacks)


def _as_single_line(stacks: list[dict]) -> list[dict]:
    """Copy stacks and remake `"line"` to 0 so column_layout treats them as
    one vertically-centred row (a raw `"line": 2` filter would reserve empty
    rows above)."""
    out = []
    for p in stacks:
        q = dict(p)
        q["line"] = 0
        out.append(q)
    return out


def mint_line(
    *,
    predictions: list[dict],
    line: int,
    stem: str,
    out_dir: Path,
    page: Page,
    size_actual_pt: float,
    alt_sizes_pt: tuple[float, ...],
    alt_offsets_mm: tuple[float, ...],
    alt_opacity_ranges: tuple[tuple[float, float], ...],
    alt_opacity_clip: tuple[float, float],
    source_name: str,
    seed: int = 0,
) -> tuple[Path, Path]:
    stacks = [p for p in predictions if p["line"] == line]
    if not stacks:
        raise SystemExit(f"no prediction stacks with line={line}")

    source_text = _line_text(stacks)
    poem = cou.build_poem(
        _as_single_line(stacks),
        source_text=source_text,
        page=page,
        size_actual_pt=size_actual_pt,
        alt_sizes_pt=alt_sizes_pt,
        alt_offsets_mm=alt_offsets_mm,
        alt_opacity_ranges=alt_opacity_ranges,
        alt_opacity_clip=alt_opacity_clip,
        align="center",
        params={
            "alt_offsets_mm": list(alt_offsets_mm),
            "alt_opacity_ranges": [list(r) for r in alt_opacity_ranges],
            "alt_opacity_clip": list(alt_opacity_clip),
            "source_line": line,
            "format": "single-line",
        },
    )
    slug = f"{stem}-L{line}"
    poem.stamp(model_name="gpt2-small", seed=seed, source=source_name, slug=slug)

    json_path = out_dir / f"{slug}.json"
    svg_path = out_dir / f"{slug}.svg"
    poem.save(json_path)
    render_svg(poem, svg_path)

    n_text = sum(1 for e in poem.elements if e.type == "text")
    n_actual = sum(1 for e in poem.elements if (e.annotation or {}).get("role") == "actual")
    print(
        f"L{line}: {n_actual} stacks, {n_text} glyph runs on "
        f"{page.width_mm:g}×{page.height_mm:g}mm  {source_text!r}"
    )
    print(f"  {json_path}")
    print(f"  {svg_path}")
    return json_path, svg_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--predictions", metavar="PATH", default=str(DEFAULT_PREDICTIONS),
        help="cached prediction stacks (default: unattended specimen)",
    )
    ap.add_argument(
        "--out-dir", metavar="DIR",
        help="output directory (default: next to the predictions file)",
    )
    ap.add_argument(
        "--stem", metavar="SLUG",
        help="output stem before -L<n> (default: predictions filename minus .predictions)",
    )
    ap.add_argument(
        "--line", type=int, action="append", dest="lines",
        help="excerpt line index to mint; repeatable. Default: every line present",
    )
    ap.add_argument(
        "--page", nargs=2, type=float, default=list(DEFAULT_PAGE_MM),
        metavar=("W_MM", "H_MM"),
        help=f"shared page size (default {DEFAULT_PAGE_MM[0]:g} {DEFAULT_PAGE_MM[1]:g} — A6 landscape)",
    )
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN_MM, help="inset in mm")
    ap.add_argument("--size-actual", type=float, default=DEFAULT_SIZE_ACTUAL, dest="size_actual")
    ap.add_argument(
        "--alt-sizes", nargs=2, type=float, default=list(DEFAULT_ALT_SIZES),
        metavar=("NEAR_PT", "FAR_PT"),
    )
    ap.add_argument(
        "--alt-offsets", nargs=2, type=float, default=list(DEFAULT_ALT_OFFSETS),
        metavar=("NEAR_MM", "FAR_MM"),
    )
    args = ap.parse_args()

    pred_path = Path(args.predictions)
    if not pred_path.is_absolute():
        pred_path = ROOT / pred_path
    if not pred_path.exists():
        raise SystemExit(f"predictions not found: {pred_path} (will not call the model)")

    predictions = json.loads(pred_path.read_text(encoding="utf-8"))
    present = sorted({int(p["line"]) for p in predictions})
    lines = args.lines if args.lines else present
    unknown = [n for n in lines if n not in present]
    if unknown:
        raise SystemExit(f"line(s) {unknown} not in {pred_path.name}; have {present}")

    stem = args.stem or pred_path.name.removesuffix(".predictions.json")
    out_dir = Path(args.out_dir) if args.out_dir else pred_path.parent
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    page = Page(width_mm=args.page[0], height_mm=args.page[1], margin_mm=args.margin)
    print(
        f"loaded {len(predictions)} stacks from {pred_path} (no model)\n"
        f"page {page.width_mm:g}×{page.height_mm:g}mm  margin {page.margin_mm:g}mm  "
        f"actual {args.size_actual:g}pt  alts {args.alt_sizes[0]:g}/{args.alt_sizes[1]:g}pt"
    )

    for line in lines:
        mint_line(
            predictions=predictions,
            line=line,
            stem=stem,
            out_dir=out_dir,
            page=page,
            size_actual_pt=args.size_actual,
            alt_sizes_pt=tuple(args.alt_sizes),
            alt_offsets_mm=tuple(args.alt_offsets),
            alt_opacity_ranges=DEFAULT_ALT_OPACITY,
            alt_opacity_clip=DEFAULT_ALT_CLIP,
            source_name=pred_path.name,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
