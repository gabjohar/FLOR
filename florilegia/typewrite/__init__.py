"""Typing on the tiny plotter.

Ilan's `stepdance-typewrite` branch turns the pocket plotter into a
typewriter: a `Typewriter` plugin in the firmware reads glyph outlines off an
SD card and draws them one character at a time, fed either by a USB keyboard
or by bytes arriving on the serial port. This package is the Python half —
making the font it reads, and being the thing that types.

    font.py       TTF -> the point files the firmware streams
    codepage.py   how French reaches a machine that stops at ASCII 126
    typist.py     sending text down the wire, paced so nothing is dropped
"""
from florilegia.typewrite.font import Glyph, StrokeFont, polylines_to_svg
from florilegia.typewrite.codepage import Codepage, FRENCH

__all__ = ["Glyph", "StrokeFont", "polylines_to_svg", "Codepage", "FRENCH"]
