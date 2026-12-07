"""Listening to the pocket plotter's debug channel.

Ilan's pocket plotter enumerates as *two* USB serial ports, because the Teensy
is configured Dual Serial:

    /dev/cu.usbmodemEiBot1   the EBB emulation  — commands go here
    /dev/cu.usbmodemEiBot3   a debug channel    — the machine talks here

Nothing normally listens to the second one. This module does.

What the debug channel currently emits (measured 2026-08-20):

    PURPLE KNOB REFRESH: 3467.1Hz
    PURPLE KNOB INTERRUPT: 0.298uS
    ORANGE KNOB REFRESH: 3467.1Hz
    ORANGE KNOB INTERRUPT: 0.297uS

That is **timing diagnostics, not knob positions** — how fast each pot is being
polled, and how long its interrupt takes. The values themselves are not
broadcast by the firmware build currently on the machine, and the stepdance RPC
interpreter does not answer on either port at either baud rate. Reading actual
knob positions needs a firmware change; see `read_knob_values_note()`.

The parser below is therefore deliberately generic: it takes any
`LABEL: <number><unit>` line and files it under that label. When the firmware
starts emitting `PURPLE KNOB VALUE: 512` it will be picked up with no changes
here.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

_LINE = re.compile(r"^([A-Z][A-Z0-9 _]*?):\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$")

DEBUG_PORT_HINT = "EiBot3"
EBB_PORT_HINT = "EiBot1"


def find_ports() -> dict[str, str]:
    """Locate the plotter's two serial ports. Returns {"ebb": ..., "debug": ...},
    omitting whichever isn't present."""
    from serial.tools import list_ports

    found: dict[str, str] = {}
    for p in list_ports.comports():
        if EBB_PORT_HINT in p.device:
            found["ebb"] = p.device
        elif DEBUG_PORT_HINT in p.device:
            found["debug"] = p.device
    return found


@dataclass
class Reading:
    """The latest value seen for one label, and how fresh it is."""

    label: str
    value: float
    unit: str
    at: float = field(default_factory=time.time)

    @property
    def age_s(self) -> float:
        return time.time() - self.at


class KnobListener:
    """Reads the debug channel on a background thread and keeps the most recent
    value for every label it has seen.

    The plotter talks continuously whether or not anyone is reading, so a
    listener that blocks the notebook would be useless — this one runs in a
    thread and you sample `.latest` whenever you want to draw a frame.

        with KnobListener() as k:
            time.sleep(1)
            print(k.latest)

    Not opened lazily: a serial port is exclusive, so holding it open blocks
    axicli and Inkscape from using it. Use the context manager and let it go.
    """

    def __init__(self, port: str | None = None, baud: int = 115200) -> None:
        self.port = port or find_ports().get("debug", "")
        if not self.port:
            raise RuntimeError(
                "No debug port found. Is the pocket plotter plugged in? "
                "Expected a device matching '*EiBot3'."
            )
        self.baud = baud
        self.latest: dict[str, Reading] = {}
        self.unparsed: list[str] = []
        self.line_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._serial = None


    def start(self) -> "KnobListener":
        import serial

        self._serial = serial.Serial(self.port, self.baud, timeout=0.2)
        self._serial.reset_input_buffer()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)
        if self._serial:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> "KnobListener":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._serial.readline()
            except Exception:
                break
            if not raw:
                continue
            line = raw.decode(errors="replace").strip()
            if not line:
                continue
            self.line_count += 1
            m = _LINE.match(line)
            if m:
                label, value, unit = m.group(1), float(m.group(2)), m.group(3)
                self.latest[label] = Reading(label, value, unit)
            else:
                self.unparsed.append(line)
                del self.unparsed[:-40]


    def labels(self) -> list[str]:
        return sorted(self.latest)

    def knobs(self) -> dict[str, dict[str, float]]:
        """Group readings by knob colour: {"PURPLE": {"REFRESH": 3467.1, ...}}."""
        out: dict[str, dict[str, float]] = {}
        for label, r in self.latest.items():
            parts = label.split()
            if len(parts) >= 3 and parts[1] == "KNOB":
                out.setdefault(parts[0], {})[" ".join(parts[2:])] = r.value
        return out


def read_knob_values_note() -> str:
    """Why you cannot read knob *positions* yet, and what would fix it."""
    return (
        "Measured 2026-08-20. The debug channel emits only REFRESH (Hz) and\n"
        "INTERRUPT (uS) per knob — polling diagnostics, not positions. The\n"
        "stepdance RPC interpreter (stepdance/rpc/rpc.py, JSON over serial)\n"
        "does not answer on either port at 9600, 115200 or 4000000 baud, so the\n"
        "firmware build on the machine does not have it enabled.\n"
        "\n"
        "Two ways forward, both firmware-side:\n"
        "  1. Flash a sketch that enables the RPC interpreter — see\n"
        "     stepdance/lib/examples/axidraw_examples/remote_procedure_call/.\n"
        "     This is the better option: rpc.py then proxies *every* live\n"
        "     firmware object, not just the knobs.\n"
        "  2. Add a Serial.println of the pot values to the existing debug\n"
        "     output. Cruder, but the parser here would pick it up unchanged.\n"
        "\n"
        "Ask Ilan which sketch is actually on the board first — it is NOT the\n"
        "axidraw_interface example in the repo, which prints no knob telemetry."
    )
