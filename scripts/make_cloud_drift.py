"""Produce 'the drift' — the cloud of unknowing fed back through itself, as a
flipbook of generations plus one animated SVG.

  N model forward passes  →  drift.json  →  frame SVGs + animated SVG

The model is touched once (loaded once, then one forward pass per generation);
the frames rebuild from drift.json alone. --refresh re-runs the model.

    python scripts/make_cloud_drift.py            # (re)build frames from cache
    python scripts/make_cloud_drift.py --refresh  # re-run the model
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

from florilegia.poems import cloud_drift
from florilegia.render.svg import render_svg, render_frames_animated

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source_texts" / "dry_salvages_v.txt"
OUT_DIR = ROOT / "specimens" / "cloud-drift"
SEED = 0
GENERATIONS = 6
TEMPERATURE = 0.8

EXCERPT = (
    "The wild thyme unseen, or the winter lightning\n"
    "Or the waterfall, or music heard so deeply\n"
    "That it is not heard at all, but you are the music\n"
    "While the music lasts. These are only hints and guesses,\n"
    "Hints followed by guesses; and the rest\n"
    "Is prayer, observance, discipline, thought and action."
)


def harvest_drift(path: Path) -> dict:
    print("loading model + running the drift (cold import is slow)...", flush=True)
    drift = cloud_drift.extract_drift(
        EXCERPT, generations=GENERATIONS, temperature=TEMPERATURE, seed=SEED
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(drift, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {GENERATIONS} generations over {len(drift['slots'])} words → {path}", flush=True)
    return drift


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="re-run the model")
    args = ap.parse_args()

    pred_path = OUT_DIR / "dry_salvages_v.drift.json"
    if args.refresh or not pred_path.exists():
        drift = harvest_drift(pred_path)
    else:
        drift = json.loads(pred_path.read_text(encoding="utf-8"))
        print(f"loaded cached drift ({drift['generations']} generations, no model)", flush=True)

    frames = cloud_drift.build_frames(drift, source_text=EXCERPT)

    poems = []
    for fr in frames:
        poem = fr["poem"]
        poem.stamp(model_name="gpt2-small", seed=SEED, source="dry_salvages_v.txt")
        stem = f"dry_salvages_v.{fr['slug']}"
        poem.save(OUT_DIR / f"{stem}.json")
        render_svg(poem, OUT_DIR / f"{stem}.svg")
        poems.append(poem)
        print(f"  {fr['slug']:9} — {fr['label']}")

    anim = OUT_DIR / "dry_salvages_v.animated.svg"
    render_frames_animated(poems, anim, hold_s=1.6)
    print(f"animated ({len(poems)} frames) → {anim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
