"""The descent — the cloud of unknowing, read by rank instead of by word.

The cloud of unknowing stacks each word vertically: the actual word, its
alternatives fading up. This is the transpose. Hold a *rank* fixed and let it
run horizontally as a whole poem, then step through the ranks as a sequence of
frames:

  frame 0  the text itself — every word as Eliot wrote it
  frame 1  the model's first choice at each position
  frame 2  the second choice
  frame 3  the third
       ↓   each frame descends further into the cloud of possibility

In each frame one rank is the clear main line; the others — including the
actual text, pinned as a persistent ghost — recede into the cloud above. The
columns are locked to the original text's flow (see `column_layout`), so
flipping the frames reads as the main line morphing in place while the cloud
shimmers around it: the regeneration, animated.

Built from the same `extract_ranked` output as the cloud — one forward pass
feeds both pieces.
"""
from __future__ import annotations

from typing import Any

from florilegia.poems._base import Page, PoemObject
from florilegia.poems.cloud_of_unknowing import _alt_opacity, column_layout

SWATCH = "cloud-descent"

_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]


def _level_label(level: "str | int", ordinal: int) -> tuple[str, str]:
    """(caption, filename-slug) for a frame at `level`."""
    roman = _ROMAN[ordinal] if ordinal < len(_ROMAN) else str(ordinal + 1)
    if level == "text":
        return f"{roman}.  the text", "0-text"
    names = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}
    word = names.get(level, f"{level}th")
    return f"{roman}.  the model's {word} choice", f"{level}-rank{level}"


def _focused(pred: dict, level: "str | int") -> dict | None:
    """The word that is the clear main line for this column in this frame."""
    if level == "text":
        return {"text": pred["text"], "rank": pred["actual"]["rank"],
                "probability": pred["actual"]["probability"]}
    idx = int(level) - 1
    cands = pred["candidates"]
    if idx >= len(cands):
        return None
    c = cands[idx]
    return {"text": c["text"], "rank": c["rank"], "probability": c["probability"]}


def _cloud(pred: dict, level: "str | int", cloud_size: int, pin_actual: bool) -> list[dict]:
    """The faint words above the main line: other candidates by rank, with the
    actual text pinned as the highest (and persistent) ghost. Ordered from the
    baseline upward."""
    actual_text = pred["text"]
    actual_is_focused = level == "text"
    focused_idx = None if level == "text" else int(level) - 1

    items: list[dict] = []
    for i, c in enumerate(pred["candidates"]):
        if i == focused_idx:
            continue
        if pin_actual and not actual_is_focused and c["text"] == actual_text:
            continue
        items.append({"text": c["text"], "probability": c["probability"], "kind": "candidate"})

    reserve = 1 if (pin_actual and not actual_is_focused) else 0
    items = items[: max(0, cloud_size - reserve)]
    if reserve:
        items.append({"text": actual_text, "probability": None, "kind": "actual"})
    return items


def build_frames(
    ranked: list[dict[str, Any]],
    *,
    levels: list | None = None,
    source_text: str = "",
    page: Page | None = None,
    font: str = "hershey-roman",
    size_actual_pt: float = 13.0,
    cloud_sizes_pt: tuple[float, ...] = (8.5, 7.0),
    cloud_offsets_mm: tuple[float, ...] = (5.4, 4.4),
    cloud_opacity_ranges: tuple[tuple[float, float], ...] = ((0.24, 0.62), (0.18, 0.45)),
    actual_ghost_opacity: float = 0.34,
    line_height_mm: float = 24.0,
    space_frac: float = 0.55,
    pin_actual: bool = True,
    captions: bool = True,
) -> list[dict[str, Any]]:
    """Build the descent as a list of frames. Each item is
    {label, slug, level, poem}. Pure geometry — no model.
    """
    levels = levels if levels is not None else ["text", 1, 2, 3]
    page = page or Page(width_mm=210.0, height_mm=297.0, margin_mm=18.0)
    cloud_size = min(len(cloud_sizes_pt), len(cloud_offsets_mm))

    int_levels = [int(l) for l in levels if l != "text"]
    max_level = max(int_levels) if int_levels else 0
    width_texts = [
        [p["text"]] + [c["text"] for c in p["candidates"][:max_level]]
        for p in ranked
    ]

    cone_above = sum(cloud_offsets_mm[:cloud_size]) + cloud_sizes_pt[cloud_size - 1] * (25.4 / 72.0)
    cols = column_layout(
        ranked, page=page, font=font, size_actual_pt=size_actual_pt,
        line_height_mm=line_height_mm, space_frac=space_frac, cone_above_mm=cone_above,
        width_texts=width_texts,
    )

    frames: list[dict[str, Any]] = []
    for ordinal, level in enumerate(levels):
        caption, slug = _level_label(level, ordinal)
        poem = PoemObject(
            swatch=SWATCH,
            title=f"The descent — {caption.split('.', 1)[1].strip()}",
            source_text=source_text,
            params={"font": font, "level": level, "frame": ordinal,
                    "of_frames": len(levels), "opacity": "probability-scaled"},
            page=page,
        )

        for pred, col in zip(ranked, cols):
            focus = _focused(pred, level)
            if focus is None or not col:
                continue
            poem.add_text(
                focus["text"], col["center_x"], col["baseline_y"],
                size_pt=size_actual_pt, opacity=1.0, font=font, anchor="center-baseline",
                annotation={"role": "main", "level": level,
                            "rank": focus["rank"], "probability": focus["probability"]},
            )
            y = col["baseline_y"]
            for slot, item in enumerate(_cloud(pred, level, cloud_size, pin_actual)):
                y -= cloud_offsets_mm[slot]
                if item["kind"] == "actual":
                    opacity = actual_ghost_opacity
                else:
                    lo, hi = cloud_opacity_ranges[min(slot, len(cloud_opacity_ranges) - 1)]
                    opacity = _alt_opacity(item["probability"], lo, hi)
                poem.add_text(
                    item["text"], col["center_x"], y,
                    size_pt=cloud_sizes_pt[slot], opacity=opacity, font=font, anchor="center",
                    annotation={"role": "ghost", "kind": item["kind"]},
                )

        if captions:
            poem.add_text(
                caption, page.width_mm / 2.0, page.height_mm - page.margin_mm * 0.6,
                size_pt=8.5, opacity=0.5, font=font, anchor="center",
                annotation={"role": "caption"},
            )

        poem.metadata["level"] = level
        frames.append({"label": caption, "slug": slug, "level": level, "poem": poem})
    return frames
