"""Talking to the tiny plotter in its other language.

The machine understands two things, and which one depends on the sketch that
is flashed:

* **characters** — the typewriter (`florilegia.typewrite.typist`)
* **EBB commands** — this module: it pretends to be an EiBotBoard, the
  AxiDraw's controller, so Inkscape and `axicli` can drive it. That emulator
  lives in `stepdance/lib/interfaces.cpp`, class `Eibotboard`.

Everything here was read out of that file rather than out of the EBB protocol
documentation, because the emulator implements **eight commands** and invents
plausible answers for some of them. What the real EiBotBoard does is not
what this one does.

Four facts that shape the whole module:

1. **Every unrecognised command returns `OK`.** `command_generic()` prints
   `OK\\r\\n` and nothing else (`interfaces.cpp:370`). So `OK` means "a line
   arrived", never "I understood you". There is no way to detect a typo.
2. **Commands end with a carriage return**, `\\r` — not a newline
   (`process_character()` triggers on character 13).
3. **`SM` moves motors, not axes.** The CoreXY transform is hardcoded:
   `x = (m1 + m2)/2`, `y = (m1 - m2)/2`. To go right, turn both motors the
   same way; to go up, turn them opposite ways.
4. **`OK` for a move means "queued", not "finished".** `SM` returns as soon as
   the block is accepted by the interpolator, so the pen is still travelling
   after Python has moved on.

Set `dry_run=True` — the default — and nothing is opened and nothing is sent:
every command is recorded and printed instead. The geometry, the arithmetic
and the preview all work with the machine in its case.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from florilegia.plotter.telemetry import find_ports

STEPS_PER_MM = 2874.0 / 25.4

ENVELOPE_MM = (127.0, 152.4)

IMPLEMENTED = {
    "SM": "step motors: SM,duration_ms,motor1_steps,motor2_steps",
    "SP": "set pen: SP,0 = down, SP,1 = up, optional delay ms",
    "V": "version string",
    "SC": "configure: SC,4/5 = pen up/down servo position, SC,10/11/12 = rates",
    "QC": "query current — returns the constant 0800,0800",
    "QB": "query button — returns the constant 0",
    "QL": "query layer — returns the constant 000",
    "QP": "query pen — returns the constant 1, whatever the pen is doing",
}


@dataclass
class Segment:
    """One planned move, in mm, with the pen state it happened under."""

    x0: float
    y0: float
    x1: float
    y1: float
    pen_down: bool
    seconds: float


class EBB:
    """A connection to the plotter's EiBotBoard emulation.

        with EBB(dry_run=False) as bot:
            bot.pen_up()
            bot.move_mm(20, 0)

    In `dry_run` (the default) nothing is opened and nothing is sent; the
    commands are recorded so you can read them, and the path is accumulated so
    you can draw it.
    """

    def __init__(self, port: str | None = None, dry_run: bool = True,
                 baud: int = 115200, max_move_mm: float = 60.0,
                 verbose: bool = True):
        self.port = port or find_ports().get("ebb")
        self.dry_run = dry_run
        self.baud = baud
        self.max_move_mm = max_move_mm
        self.verbose = verbose
        self._serial = None

        self.x = 0.0
        self.y = 0.0
        self.pen_is_down = False
        self.log: list[str] = []
        self.path: list[Segment] = []


    def open(self):
        if self.dry_run:
            return self
        import serial

        if self.port is None:
            raise RuntimeError(
                "No plotter found. Plug it in, or pass port=. Nothing was sent."
            )
        self._serial = serial.Serial(self.port, self.baud, timeout=2)
        time.sleep(0.2)
        self._serial.reset_input_buffer()
        return self

    def close(self):
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        try:
            if not self.dry_run and self._serial is not None:
                self.pen_up()
        finally:
            self.close()

    def command(self, text: str, read_reply: bool = True) -> str:
        """Send one EBB command and return its reply.

        The command is terminated with `\\r`, as the firmware requires. The
        reply is whatever arrives before the port goes quiet — usually `OK`,
        sometimes a value line and then `OK`.
        """
        self.log.append(text)
        if self.verbose:
            print(f"→ {text}")
        if self.dry_run:
            return "OK (dry run — nothing sent)"

        self._serial.write((text + "\r").encode("ascii"))
        self._serial.flush()
        if not read_reply:
            return ""
        reply, deadline = [], time.time() + 2.0
        while time.time() < deadline:
            line = self._serial.readline().decode("ascii", "replace").strip()
            if line:
                reply.append(line)
                if line.startswith("OK") or line.startswith("!"):
                    break
        out = " / ".join(reply) or "(no reply)"
        if self.verbose:
            print(f"← {out}")
        return out


    def version(self) -> str:
        """`V`. On the EBB sketch this returns a firmware string. On the
        *typewriter* sketch there is no EBB interface at all — the byte `V`
        is a letter, and the machine will draw one."""
        return self.command("V")

    def identify(self) -> str:
        """Which sketch is loaded? Ask for the version and read the answer.

        Take the pen out of the holder before running this on an unknown
        machine: if the typewriter sketch is loaded, `V` draws a V.
        """
        reply = self.version()
        if "EBB" in reply or "Firmware" in reply:
            return "EBB emulation — this module can drive it"
        if self.dry_run:
            return "dry run — nothing was asked"
        return ("no EBB reply. Either the typewriter sketch is loaded (in "
                "which case it just drew a V), or the port is wrong.")


    def set_pen_positions(self, up_mm: float = 6.0, down_mm: float = 0.5) -> None:
        """Teach the emulator where 'up' and 'down' are. **Do this first.**

        `servo_pen_up_position_steps` and `servo_pen_down_position_steps` both
        default to **0** (`interfaces.hpp:169-170`). So on a freshly powered
        machine `SP` computes a delta of zero, decides it is "already in
        position", prints `OK`, and moves nothing. That — not motor enabling —
        is why a bare `SP` looks dead while Inkscape works: Inkscape sends
        `SC,4` and `SC,5` at the start of every plot.

        The conversion is the firmware's own, run backwards: an `SC` value is a
        servo pulse in units of 83.3 ns, the emulator turns it into
        `pulse_µs − 1500` servo steps, and `z_conversion_mm_per_step = 1/50`
        turns those into millimetres of pen lift.

        Defaults here mirror the sketch's own `pen_up()` / `pen_down()`
        (6 mm and 0.5 mm). **Unverified against the machine** — check with the
        pen out of the holder before trusting them.
        """
        self.command(f"SC,4,{self._mm_to_sc(up_mm)}")
        self.command(f"SC,5,{self._mm_to_sc(down_mm)}")

    @staticmethod
    def _mm_to_sc(z_mm: float) -> int:
        servo_steps = z_mm * 50.0
        pulse_us = servo_steps + 1500.0
        return int(round(pulse_us / 0.0833))

    def pen_up(self, delay_ms: int = 0) -> None:
        self.command(f"SP,1,{delay_ms}" if delay_ms else "SP,1")
        self.pen_is_down = False

    def pen_down(self, delay_ms: int = 0) -> None:
        self.command(f"SP,0,{delay_ms}" if delay_ms else "SP,0")
        self.pen_is_down = True


    def move_steps(self, motor_1: int, motor_2: int, duration_ms: int) -> None:
        """`SM` — the raw command. Two *motors*, and a time to take.

        The firmware turns these into a displacement with a hardcoded CoreXY
        transform (`interfaces.cpp:339-341`):

            x = (motor_1 + motor_2) / 2 × mm_per_step
            y = (motor_1 − motor_2) / 2 × mm_per_step

        So equal-and-same is pure X, equal-and-opposite is pure Y, and one
        motor alone is a 45° diagonal.
        """
        mm_per_step = 1.0 / STEPS_PER_MM
        dx = 0.5 * (motor_1 + motor_2) * mm_per_step
        dy = 0.5 * (motor_1 - motor_2) * mm_per_step
        seconds = duration_ms / 1000.0

        self.path.append(Segment(self.x, self.y, self.x + dx, self.y + dy,
                                 self.pen_is_down, seconds))
        self.x += dx
        self.y += dy
        self.command(f"SM,{int(duration_ms)},{int(motor_1)},{int(motor_2)}")

    def move_mm(self, dx: float, dy: float, speed_mm_per_s: float = 20.0) -> None:
        """Move by (dx, dy) millimetres — the CoreXY arithmetic, inverted.

        Solving the transform above for the motors gives `m1 = x + y` and
        `m2 = x − y`, in steps.
        """
        distance = math.hypot(dx, dy)
        if distance == 0:
            return
        if distance > self.max_move_mm:
            raise ValueError(
                f"{distance:.1f} mm is past the {self.max_move_mm} mm guard. "
                f"This machine has no limit switches and no idea where it is — "
                f"raise max_move_mm deliberately if you mean it."
            )
        motor_1 = round((dx + dy) * STEPS_PER_MM)
        motor_2 = round((dx - dy) * STEPS_PER_MM)
        duration_ms = max(round(distance / speed_mm_per_s * 1000), 30)
        self.move_steps(motor_1, motor_2, duration_ms)

    def draw(self, points, speed_mm_per_s: float = 20.0) -> None:
        """Pen up, travel to the first point, pen down, follow the rest.

        `points` are absolute mm in this object's dead-reckoned frame, whose
        origin is wherever the pen happened to be when the session started.
        """
        if not points:
            return
        first, rest = points[0], points[1:]
        self.pen_up()
        self.move_mm(first[0] - self.x, first[1] - self.y, speed_mm_per_s)
        self.pen_down()
        for x, y in rest:
            self.move_mm(x - self.x, y - self.y, speed_mm_per_s)
        self.pen_up()

    def wait(self) -> None:
        """Sleep for as long as the queued moves should take.

        Needed because `OK` means *queued*. There is no "are you done?" — `QM`
        isn't implemented, and `QP` returns the constant 1 — so waiting is the
        only synchronisation available.
        """
        total = sum(s.seconds for s in self.path)
        if not self.dry_run:
            time.sleep(min(total, 120))


    def polylines(self, pen_down_only: bool = True):
        """The path so far, as polylines in mm — for plotting on screen."""
        lines, current = [], []
        for seg in self.path:
            if pen_down_only and not seg.pen_down:
                if current:
                    lines.append(current)
                    current = []
                continue
            if not current:
                current = [(seg.x0, seg.y0)]
            current.append((seg.x1, seg.y1))
        if current:
            lines.append(current)
        return lines

    def summary(self) -> dict:
        drawn = sum(math.hypot(s.x1 - s.x0, s.y1 - s.y0) for s in self.path if s.pen_down)
        moved = sum(math.hypot(s.x1 - s.x0, s.y1 - s.y0) for s in self.path)
        xs = [v for s in self.path for v in (s.x0, s.x1)] or [0]
        ys = [v for s in self.path for v in (s.y0, s.y1)] or [0]
        return {
            "commands": len(self.log),
            "moves": len(self.path),
            "pen_down_mm": round(drawn, 1),
            "total_mm": round(moved, 1),
            "seconds": round(sum(s.seconds for s in self.path), 1),
            "extent_mm": (round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)),
            "fits_envelope": (max(xs) - min(xs) <= ENVELOPE_MM[0]
                              and max(ys) - min(ys) <= ENVELOPE_MM[1]),
        }
