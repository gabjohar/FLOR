"""Produce 'the descent' — the cloud of unknowing read by rank, as a flipbook
of frames plus one animated SVG.

  model forward pass  →  ranked-predictions.json  →  N frame SVGs + animated SVG

Like the cloud runner: the model is touched once to write the ranked
predictions; the frames rebuild from that file alone. --refresh re-runs it.

    python scripts/make_cloud_descent.py            # (re)build frames from cache
    python scripts/make_cloud_descent.py --refresh  # re-run the model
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

from florilegia.poems import cloud_descent, cloud_of_unknowing
from florilegia.render.svg import render_svg, render_frames_animated

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source_texts" / "dry_salvages_v.txt"
OUT_DIR = ROOT / "specimens" / "cloud-descent"
SEED = 0
TOP_K = 6
LEVELS = ["text", 1, 2, 3]

EXCERPT = (
    "The wild thyme unseen, or the winter lightning\n"
    "Or the waterfall, or music heard so deeply\n"
    "That it is not heard at all, but you are the music\n"
    "While the music lasts. These are only hints and guesses,\n"
    "Hints followed by guesses; and the rest\n"
    "Is prayer, observance, discipline, thought and action."
)


def harvest_ranked(path: Path) -> list[dict]:
    from florilegia.internals.persist import load_or_build

    print("building trace (cold model import is slow)...", flush=True)
    trace = load_or_build(SOURCE.read_text(encoding="utf-8"), seed=SEED)
    print(f"trace ready: {len(trace.tokens)} tokens", flush=True)

    ranked = cloud_of_unknowing.extract_ranked(trace, EXCERPT, top_k=TOP_K)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ranked, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(ranked)} ranked stacks (top-{TOP_K}) → {path}", flush=True)
    return ranked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="re-run the model")
    args = ap.parse_args()

    pred_path = OUT_DIR / "dry_salvages_v.predictions.json"
    if args.refresh or not pred_path.exists():
        ranked = harvest_ranked(pred_path)
    else:
        ranked = json.loads(pred_path.read_text(encoding="utf-8"))
        print(f"loaded {len(ranked)} cached ranked stacks (no model)", flush=True)

    frames = cloud_descent.build_frames(ranked, levels=LEVELS, source_text=EXCERPT)

    poems = []
    for fr in frames:
        poem = fr["poem"]
        poem.stamp(model_name="gpt2-small", seed=SEED, source="dry_salvages_v.txt")
        stem = f"dry_salvages_v.{fr['slug']}"
        poem.save(OUT_DIR / f"{stem}.json")
        render_svg(poem, OUT_DIR / f"{stem}.svg")
        poems.append(poem)
        print(f"  frame {fr['slug']:10} — {fr['label']}")

    anim = OUT_DIR / "dry_salvages_v.animated.svg"
    render_frames_animated(poems, anim, hold_s=1.4)
    print(f"animated ({len(poems)} frames) → {anim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
