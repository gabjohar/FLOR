"""Minimal Line-us test: pen down, draw one line to the left, pen up.

Stripped to the smallest possible motion so we can diagnose pen contact
vs. envelope clipping in isolation. Long pauses so each step is observable.
"""
from __future__ import annotations

import time

from lineus import LineUs

PEN_UP = 1000
PEN_DOWN = 0


def main() -> int:
    lu = LineUs()
    print("searching for line-us...")
    time.sleep(2)
    if not lu.connect(timeout=30):
        print("could not connect")
        return 1
    print("connected.")

    start = (400, 1400)
    end = (-400, 1400)

    print(f"moving to start {start} with pen UP...")
    lu.g01(*start, PEN_UP)
    time.sleep(1.0)

    print(f"pen DOWN at {start}...")
    lu.g01(z=PEN_DOWN)
    time.sleep(1.0)

    print(f"drawing line to {end}...")
    lu.g01(*end, PEN_DOWN)
    time.sleep(1.0)

    print("pen UP.")
    lu.g01(z=PEN_UP)
    time.sleep(0.5)

    lu.disconnect()
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
