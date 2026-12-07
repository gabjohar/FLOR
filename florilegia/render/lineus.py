"""Line-us renderer: PoemObject → G-code over TCP via the `lineus` Python
module. Does NOT route through SVG.

Coordinate transform: machine_units = mm * 20 (100 units ≈ 5 mm). Origin is
the center of the servo shafts; home is (1000, 1000). Pen down: Z=0, up:
Z=1000. Reachable envelope is an arc — see Documentation/LineUsDrawingArea
in the official Line-us repo. Strokes outside the envelope must be clipped
or refused; the device silently clips and lifts the pen otherwise.

Before sending, sort strokes for minimum pen-up travel (naive ordering can
quintuple drawing time).

TODO: implement once render/text.py is wired and we have the device in hand.
"""
from __future__ import annotations

from florilegia.poems import PoemObject

MM_TO_MACHINE = 20.0
HOME = (1000, 1000)
PEN_UP_Z = 1000
PEN_DOWN_Z = 0


def render_lineus(poem: PoemObject, host: str = "line-us.local") -> None:
    raise NotImplementedError("lands with the first specimen")


def in_envelope(x_mm: float, y_mm: float) -> bool:
    """Envelope check — returns True if (x_mm, y_mm) is reachable."""
    raise NotImplementedError("model the arc envelope from the Line-us docs")
