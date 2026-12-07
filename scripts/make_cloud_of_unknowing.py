"""Produce 'cloud of unknowing' specimens end to end.

  model forward pass  →  <slug>.predictions.json  →  PoemObject (.json)  →  .svg

The model is touched once per missing predictions file (the Trace itself is
cached by load_or_build). After that the page is rebuilt from predictions
alone — no torch, no model — so layout can be reworked in seconds.
Pass --refresh to re-run the model for the selected slug(s).

    python scripts/make_cloud_of_unknowing.py
        # rebuild the original dry_salvages_v page from cache
    python scripts/make_cloud_of_unknowing.py --refresh
        # re-run the model for that specimen
    python scripts/make_cloud_of_unknowing.py --name dry_salvages_v-occupation
        # mint (or rebuild) a named catalog specimen
    python scripts/make_cloud_of_unknowing.py --all
        # mint every catalog specimen other than the original
    python scripts/make_cloud_of_unknowing.py \\
        --source source_texts/dry_salvages_v.txt \\
        --excerpt "..." --name my-slug

Named specimens live as sibling files in specimens/cloud-of-unknowing/:

    <name>.predictions.json
    <name>.json
    <name>.svg

The original dry_salvages_v files are never written by --all. Rebuilding
that slug takes an explicit --name dry_salvages_v (the default).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from florilegia.poems import cloud_of_unknowing as cou
from florilegia.render.svg import render_svg

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "source_texts" / "dry_salvages_v.txt"
DEFAULT_OUT_DIR = ROOT / "specimens" / "cloud-of-unknowing"
ORIGINAL_SLUG = "dry_salvages_v"
SEED = 0

EXCERPT_HINTS = (
    "The wild thyme unseen, or the winter lightning\n"
    "Or the waterfall, or music heard so deeply\n"
    "That it is not heard at all, but you are the music\n"
    "While the music lasts. These are only hints and guesses,\n"
    "Hints followed by guesses; and the rest\n"
    "Is prayer, observance, discipline, thought and action."
)

EXCERPT_OCCUPATION = (
    "Men's curiosity searches past and future\n"
    "And clings to that dimension. But to apprehend\n"
    "The point of intersection of the timeless\n"
    "With time, is an occupation for the saint—\n"
    "No occupation either, but something given\n"
    "And taken, in a lifetime's death in love,\n"
    "Ardour and selflessness and self-surrender."
)

EXCERPT_UNATTENDED = (
    "For most of us, there is only the unattended\n"
    "Moment, the moment in and out of time,\n"
    "The distraction fit, lost in a shaft of sunlight,"
)

EXCERPT_INCARNATION = (
    "The hint half guessed, the gift half understood, is Incarnation."
)

CATALOG: dict[str, dict[str, str]] = {
    ORIGINAL_SLUG: {
        "source": "source_texts/dry_salvages_v.txt",
        "excerpt": EXCERPT_HINTS,
        "note": "hints and guesses — the original specimen",
    },
    "dry_salvages_v-occupation": {
        "source": "source_texts/dry_salvages_v.txt",
        "excerpt": EXCERPT_OCCUPATION,
        "note": "the saint; occupation / self-surrender",
    },
    "dry_salvages_v-unattended": {
        "source": "source_texts/dry_salvages_v.txt",
        "excerpt": EXCERPT_UNATTENDED,
        "note": "the unattended moment",
    },
    "dry_salvages_v-incarnation": {
        "source": "source_texts/dry_salvages_v.txt",
        "excerpt": EXCERPT_INCARNATION,
        "note": "the closing line — hint / gift / Incarnation",
    },
}


def _resolve_source(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def harvest_predictions(
    path: Path,
    *,
    source: Path,
    excerpt: str,
    seed: int = SEED,
    trace=None,
) -> list[dict]:
    """One forward pass: build (or reuse) the Trace on the full text, extract
    the per-token prediction stacks for the excerpt, and cache them."""
    if trace is None:
        from florilegia.internals.persist import load_or_build

        print("building trace (cold model import is slow)...", flush=True)
        trace = load_or_build(source.read_text(encoding="utf-8"), seed=seed)
        print(f"trace ready: {len(trace.tokens)} tokens", flush=True)

    predictions = cou.extract(trace, excerpt, n_alternatives=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(predictions)} prediction stacks → {path}", flush=True)
    return predictions


def mint(
    *,
    name: str,
    source: Path,
    excerpt: str,
    out_dir: Path,
    refresh: bool,
    seed: int = SEED,
    trace=None,
) -> None:
    """Write <name>.predictions.json / .json / .svg under out_dir."""
    pred_path = out_dir / f"{name}.predictions.json"
    if refresh or not pred_path.exists():
        predictions = harvest_predictions(
            pred_path, source=source, excerpt=excerpt, seed=seed, trace=trace,
        )
    else:
        predictions = json.loads(pred_path.read_text(encoding="utf-8"))
        print(f"loaded {len(predictions)} cached prediction stacks (no model)", flush=True)

    poem = cou.build_poem(predictions, source_text=excerpt)
    poem.stamp(model_name="gpt2-small", seed=seed, source=source.name, slug=name)

    json_path = out_dir / f"{name}.json"
    svg_path = out_dir / f"{name}.svg"
    poem.save(json_path)
    render_svg(poem, svg_path)

    n_text = sum(1 for e in poem.elements if e.type == "text")
    print(f"poem: {n_text} glyph runs on {poem.page.width_mm:g}×{poem.page.height_mm:g}mm")
    print(f"  {json_path}")
    print(f"  {svg_path}")


def _jobs_from_args(args: argparse.Namespace) -> list[dict]:
    """Turn CLI flags into a list of mint jobs."""
    out_dir = _resolve_source(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR

    if args.all:
        names = [n for n in CATALOG if n != ORIGINAL_SLUG]
    elif args.name:
        names = [args.name]
    else:
        names = [ORIGINAL_SLUG]

    jobs = []
    for name in names:
        spec = CATALOG.get(name)
        if args.excerpt is not None:
            excerpt = args.excerpt.replace("\\n", "\n")
        elif spec:
            excerpt = spec["excerpt"]
        else:
            raise SystemExit(
                f"unknown specimen {name!r}: pass --excerpt, or choose one of: "
                + ", ".join(CATALOG)
            )

        if args.source is not None:
            source = _resolve_source(args.source)
        elif spec:
            source = _resolve_source(spec["source"])
        else:
            source = DEFAULT_SOURCE

        jobs.append({
            "name": name,
            "source": source,
            "excerpt": excerpt,
            "out_dir": out_dir,
        })
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-run the model")
    ap.add_argument(
        "--name", metavar="SLUG",
        help=f"output stem (default: {ORIGINAL_SLUG}). Catalog: "
             + ", ".join(CATALOG),
    )
    ap.add_argument(
        "--source", metavar="PATH",
        help="source text the Trace is built on (default: from catalog / dry_salvages_v.txt)",
    )
    ap.add_argument(
        "--excerpt", metavar="TEXT",
        help="contiguous span to render; use \\n for line breaks. Default: catalog excerpt for --name",
    )
    ap.add_argument(
        "--out-dir", metavar="DIR",
        help=f"directory for the three output files (default: {DEFAULT_OUT_DIR.relative_to(ROOT)})",
    )
    ap.add_argument(
        "--all", action="store_true",
        help=f"mint every catalog specimen except {ORIGINAL_SLUG}",
    )
    ap.add_argument(
        "--list", action="store_true",
        help="print the catalog and exit",
    )
    args = ap.parse_args()

    if args.list:
        for name, spec in CATALOG.items():
            mark = " (original)" if name == ORIGINAL_SLUG else ""
            print(f"{name}{mark}")
            print(f"  {spec['note']}")
            print(f"  source: {spec['source']}")
            print(f"  {len(spec['excerpt'].splitlines())} line(s)")
        return 0

    jobs = _jobs_from_args(args)

    traces: dict[Path, object] = {}
    need_model = args.refresh or any(
        not (job["out_dir"] / f"{job['name']}.predictions.json").exists()
        for job in jobs
    )
    if need_model:
        from florilegia.internals.persist import load_or_build

        print("building trace (cold model import is slow)...", flush=True)
        for source in {job["source"] for job in jobs}:
            traces[source] = load_or_build(source.read_text(encoding="utf-8"), seed=SEED)
            print(f"trace ready ({source.name}): {len(traces[source].tokens)} tokens", flush=True)

    for job in jobs:
        print(f"\n— {job['name']} —", flush=True)
        mint(
            name=job["name"],
            source=job["source"],
            excerpt=job["excerpt"],
            out_dir=job["out_dir"],
            refresh=args.refresh,
            seed=SEED,
            trace=traces.get(job["source"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
