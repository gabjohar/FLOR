"""Being the thing that types.

The firmware's main loop is two lines:

    if((Serial.available()>0) && typewriter.is_idle()){
      typewriter.write(Serial.read());
    }

which means: one byte per pass, taken only when the previous character has
finished drawing, and **no acknowledgement of any kind comes back**. Bytes
that arrive while the machine is busy wait in the Teensy's USB receive buffer;
bytes that arrive after that buffer fills are gone, silently.

So the pacing here is open-loop, computed rather than observed: how long each
glyph *should* take at the current write speed, from the same font this
package generated the card from. When the firmware learns to say something
back — a byte on the debug port at the end of each character would do it —
this becomes a closed loop and the estimate becomes a fallback.

Which port: the sketch reads the primary `Serial`, and the Teensy is set to
Dual Serial, so that is the first of the two enumerated ports — the same one
`florilegia.plotter.telemetry` calls "ebb". The debug port is the second.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from florilegia.plotter.telemetry import find_ports

DEFAULT_BAUD = 115200


@dataclass
class Pacing:
    """Everything that decides how long a character takes.

    Defaults match `fonts/typewriter_test/typewriter_test.ino` — except that
    on that sketch the orange knob is mapped to `write_speed_mm_per_sec` and
    the purple to `character_height_mm`, so both can be turned under your hand
    mid-poem. If they are, the estimate here drifts; hold them still, or turn
    them and accept that pacing is now a guess about a moving target.
    """

    height_mm: float = 10.0
    write_speed_mm_per_sec: float = 20.0
    lift_speed_mm_per_sec: float = 10.0
    pen_up_mm: float = 3.0
    pen_down_mm: float = 0.0
    line_spacing_fraction: float = 1.2
    safety_factor: float = 1.35


class Typist:
    """Types text on the plotter, at the speed the plotter can take it.

    Usage mirrors `KnobListener` — a context manager, because a serial port is
    exclusive and holding it blocks Inkscape, axicli, and the other notebook.

        with Typist(font=font, codepage=FRENCH) as t:
            t.type("Ondée")
    """

    def __init__(self, port: str | None = None, font=None, codepage=None,
                 pacing: Pacing | None = None, baud: int = DEFAULT_BAUD):
        self.port = port or find_ports().get("ebb")
        self.font = font
        self.codepage = codepage
        self.pacing = pacing or Pacing()
        self.baud = baud
        self._serial = None


    def seconds_for(self, char: str) -> float:
        """How long one character should take. Needs a font to be honest; with
        none, falls back to a flat guess."""
        p = self.pacing
        if char == "\n":
            return (p.height_mm * p.line_spacing_fraction) / p.write_speed_mm_per_sec
        if self.font is None or not self.font.has(char):
            return 0.5
        g = self.font.glyph(char)
        draw = g.path_length_em * p.height_mm / p.write_speed_mm_per_sec
        lifts = 2 * len(g.contours) * abs(p.pen_up_mm - p.pen_down_mm) / p.lift_speed_mm_per_sec
        advance = g.advance * p.height_mm / p.write_speed_mm_per_sec
        return (draw + lifts + advance) * p.safety_factor

    def estimate(self, text: str) -> dict:
        """Total time and pen travel for a passage, before committing paper."""
        seconds = sum(self.seconds_for(c) for c in text)
        stats = (self.font.measure(text, self.pacing.height_mm,
                                   self.pacing.line_spacing_fraction)
                 if self.font is not None else {})
        return {"seconds": round(seconds, 1),
                "minutes": round(seconds / 60, 1),
                "characters": len(text), **stats}


    def open(self):
        import serial

        if self.port is None:
            raise RuntimeError(
                "No plotter found. Plug it in, or pass port= explicitly "
                "(the typewriter sketch listens on the *first* of the two ports)."
            )
        self._serial = serial.Serial(self.port, self.baud, timeout=1)
        time.sleep(0.2)
        return self

    def close(self):
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def type(self, text: str, dry_run: bool = False, on_char=None) -> dict:
        """Send `text`, one character at a time, waiting out each glyph.

        `dry_run=True` does the whole thing except the writing — same timing,
        same callbacks, no bytes and no ink. Use it to watch a poem's rhythm
        before spending a page on it.
        """
        payload = (self.codepage.encode(text) if self.codepage is not None
                   else text.encode("ascii", "replace"))
        if not dry_run and self._serial is None:
            raise RuntimeError("Not open. Use `with Typist(...) as t:`")

        started = time.time()
        for byte, char in zip(payload, self._chars_for(text, payload)):
            if not dry_run:
                self._serial.write(bytes([byte]))
                self._serial.flush()
            wait = self.seconds_for(char)
            if on_char is not None:
                on_char(char, wait)
            time.sleep(wait)
        return {"characters": len(payload),
                "elapsed_seconds": round(time.time() - started, 1),
                "dry_run": dry_run}

    def _chars_for(self, text: str, payload: bytes) -> list[str]:
        """Line the sent bytes back up with the characters they stand for, so
        the pacing uses the accented glyph's real path length rather than the
        length of whatever ASCII character is lending it a slot."""
        import unicodedata

        chars = []
        for ch in unicodedata.normalize("NFC", text):
            if ch in ("\r",):
                continue
            if self.codepage is not None and ch not in self.codepage:
                sub = self.codepage.fallback(ch)
                if sub is None:
                    continue
                chars.extend(sub)
            else:
                chars.append(ch)
        if len(chars) != len(payload):
            return list(payload.decode("ascii", "replace"))
        return chars
