"""Produce the 'token poetry' specimen end to end.

  model forward pass (tokens only)  ->  tokens.json  ->  PoemObject (.json)  ->  .svg

The model is touched once, purely to get a reliable, in-context token split
(`Trace.build()`). After that the page is rebuilt from `tokens.json` alone --
no torch, no model -- so layout can be reworked in seconds.
Pass --refresh to re-run the tokenizer pass.

    python scripts/make_token_poetry.py            # build / rebuild page
    python scripts/make_token_poetry.py --refresh   # re-run the tokenizer pass

The forward pass imports the full transformer stack, which is slow to import
cold (minutes, mostly one-time OS code-signature verification on first run)
but cheap once warm.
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

from florilegia.poems import token_poetry as tp
from florilegia.render.svg import render_svg

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source_texts" / "dry_salvages_v.txt"
OUT_DIR = ROOT / "specimens" / "token-poetry"
SEED = 0

EXCERPT = (
    "The wild thyme unseen, or the winter lightning\n"
    "Or the waterfall, or music heard so deeply\n"
    "That it is not heard at all, but you are the music\n"
    "While the music lasts. These are only hints and guesses,\n"
    "Hints followed by guesses; and the rest\n"
    "Is prayer, observance, discipline, thought and action."
)


def harvest_tokens(path: Path) -> list[dict]:
    """One forward pass (for a reliable in-context token split): build the
    Trace on the full text, extract the per-token boundary records for the
    excerpt, and cache them to `path`."""
    from florilegia.internals.persist import load_or_build

    print("building trace (cold model import is slow the first time)...", flush=True)
    trace = load_or_build(SOURCE.read_text(encoding="utf-8"), seed=SEED)
    print(f"trace ready: {len(trace.tokens)} tokens", flush=True)

    tokens = tp.extract(trace, EXCERPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tokens, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(tokens)} token records -> {path}", flush=True)
    return tokens


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="re-run the tokenizer pass")
    args = ap.parse_args()

    tok_path = OUT_DIR / "dry_salvages_v.tokens.json"
    if args.refresh or not tok_path.exists():
        tokens = harvest_tokens(tok_path)
    else:
        tokens = json.loads(tok_path.read_text(encoding="utf-8"))
        print(f"loaded {len(tokens)} cached token records (no model)", flush=True)

    n_words = len({t["word_id"] for t in tokens})
    n_seams = sum(1 for t in tokens if t["continues_word"])
    print(f"  {n_words} words, {n_seams} internal BPE seam(s) marked", flush=True)

    poem = tp.build_poem(tokens, source_text=EXCERPT)
    poem.stamp(model_name="gpt2-small", seed=SEED, source="dry_salvages_v.txt")

    json_path = OUT_DIR / "dry_salvages_v.json"
    svg_path = OUT_DIR / "dry_salvages_v.svg"
    poem.save(json_path)
    render_svg(poem, svg_path)

    n_text = sum(1 for e in poem.elements if e.type == "text")
    print(f"poem: {n_text} glyph runs on {poem.page.width_mm:g}x{poem.page.height_mm:g}mm")
    print(f"  {json_path}")
    print(f"  {svg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
