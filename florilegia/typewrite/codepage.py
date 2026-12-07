"""Getting French onto a machine that can only count to 126.

The tiny plotter's `Typewriter` opens `<font>/<decimal code>.txt` for each
character it receives, and looks its width up in `advance_table[code - 32]`,
an array of exactly 95 entries. Both facts are firmware
(`lib/interfaces.cpp`, `lib/interfaces.hpp:467`), and both stop at ASCII 126.
`é` cannot arrive: in UTF-8 it is two bytes, 0xC3 0xA9, and each is rejected by
the `>= 32 && <= 126` test in `load_glyph_from_buffer()`.

Yesterday's log found the same wall in vpype's Hershey fonts. There it was
fatal — the glyph table *is* 96 ASCII entries and there is nothing else in the
file. Here it isn't, because the firmware never asks what a character *means*.
It reads a number, opens that file, and draws whatever polylines are inside.

So: put `é` in the file named `94.txt`, the one the firmware opens for `^`,
and send the byte `^`. The machine types an acute e and is none the wiser. A
codepage — the same trick as every 8-bit codepage ever shipped, at a smaller
scale, against a plotter instead of a terminal.

The cost is honest and worth stating: a font folder built this way is
**French-only**. Its `^` slot no longer holds a circumflex, and the mapping
lives in this file rather than on the card. Send the card to someone else and
they get gibberish. That is the trade for not reflashing Ilan's firmware.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

SACRIFICIAL_SLOTS = "@#$%&*+<=>\\^_`{|}~"

FRENCH_PRIORITY = "éèêàâîôûùçëïüœ’«»—"


@dataclass
class Codepage:
    """A char -> ASCII-slot mapping, and the encoder that goes with it."""

    mapping: dict[str, int] = field(default_factory=dict)
    name: str = "codepage"


    @classmethod
    def build(cls, chars: str = FRENCH_PRIORITY, slots: str = SACRIFICIAL_SLOTS,
              name: str = "french") -> "Codepage":
        """Assign `chars` to `slots`, in order, until one runs out."""
        if len(chars) > len(slots):
            raise ValueError(
                f"{len(chars)} characters but only {len(slots)} slots. "
                f"Drop some, or free more ASCII (the digits are 10 more, if "
                f"the poem has no numbers in it)."
            )
        return cls({c: ord(s) for c, s in zip(chars, slots)}, name=name)


    def __contains__(self, char: str) -> bool:
        return char in self.mapping or 32 <= ord(char) <= 126

    def slot(self, char: str) -> int:
        """The decimal file name this character should be written under."""
        return self.mapping.get(char, ord(char))

    def fallback(self, char: str) -> str | None:
        """Best ASCII stand-in for an unreachable character: the base letter
        with its accent dropped, or None if there isn't one. A visible
        compromise — `imm diate` was the invisible one."""
        stripped = "".join(
            c for c in unicodedata.normalize("NFD", char)
            if not unicodedata.combining(c)
        )
        return stripped if stripped and stripped.isascii() else None

    def encode(self, text: str, strict: bool = True) -> bytes:
        """The bytes to send down the wire so the plotter draws `text`.

        Normalises to NFC first — `e` + combining acute and `é` are the same
        character to a reader and different integers to a lookup table.
        """
        text = unicodedata.normalize("NFC", text)
        out, unmapped = bytearray(), []
        for ch in text:
            if ch in ("\n", "\r"):
                out.append(ord("\n"))
            elif ch in self.mapping:
                out.append(self.mapping[ch])
            elif 32 <= ord(ch) <= 126:
                out.append(ord(ch))
            else:
                sub = self.fallback(ch)
                if sub is None or not sub.isascii():
                    unmapped.append(ch)
                    continue
                out.extend(sub.encode("ascii"))
        if unmapped and strict:
            raise ValueError(
                f"no slot and no fallback for: {' '.join(sorted(set(unmapped)))}. "
                f"Add them to the codepage, or pass strict=False to drop them."
            )
        return bytes(out)

    def report(self) -> list[dict]:
        """What each sacrificed slot now holds — the table you need taped to
        the card, because the card itself doesn't carry it."""
        return [
            {"character": ch, "slot": slot, "was": chr(slot),
             "send_this_byte": chr(slot)}
            for ch, slot in sorted(self.mapping.items(), key=lambda kv: kv[1])
        ]

    def coverage(self, text: str) -> dict:
        """Which characters of a real text this codepage can and cannot draw."""
        text = unicodedata.normalize("NFC", text)
        direct, mapped, substituted, lost = set(), set(), set(), set()
        for ch in text:
            if ch in "\n\r":
                continue
            if ch in self.mapping:
                mapped.add(ch)
            elif 32 <= ord(ch) <= 126:
                direct.add(ch)
            elif self.fallback(ch):
                substituted.add(ch)
            else:
                lost.add(ch)
        return {
            "direct": "".join(sorted(direct)),
            "mapped": "".join(sorted(mapped)),
            "substituted": "".join(sorted(substituted)),
            "lost": "".join(sorted(lost)),
        }


FRENCH = Codepage.build()
