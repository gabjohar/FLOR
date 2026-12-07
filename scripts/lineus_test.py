"""Connect to a Line-us on the local network and draw a small test square.

A small square (10 mm side) at the home position, well inside the reachable
envelope. Verifies discovery, connection, pen up/down, and coordinate scale.
"""
from __future__ import annotations

import sys
import time

from lineus import LineUs

PEN_UP = 1000
PEN_DOWN = -200


def main() -> int:
    lu = LineUs()
    print("searching for line-us...")
    time.sleep(2)
    if not lu.connect(timeout=30):
        print("could not connect to a Line-us on the local network", file=sys.stderr)
        return 1
    print("connected:", lu.get_hello_string())

    cx, cy = 0, 1400
    half = 200
    settle = 0.2

    corners = [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
        (cx - half, cy - half),
    ]

    print("approaching start point with pen up...")
    lu.g01(*corners[0], PEN_UP)
    time.sleep(settle)

    print("drawing test square...")
    lu.g01(z=PEN_DOWN)
    time.sleep(settle)
    for x, y in corners[1:]:
        lu.g01(x, y, PEN_DOWN)
        time.sleep(settle)
    lu.g01(z=PEN_UP)

    lu.disconnect()
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
