"""The PoemObject: the durable artifact between `poems/` and `render/`.

A PoemObject is a JSON-serializable description of what to draw on a page.
Coordinates are in millimetres. The poem is device-agnostic: the same object
can render to SVG, to a Line-us, or to a larger plotter.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


@dataclass
class Page:
    width_mm: float = 148.0
    height_mm: float = 210.0
    margin_mm: float = 15.0


@dataclass
class TextElement:
    type: Literal["text"]
    content: str
    x_mm: float
    y_mm: float
    size_pt: float = 12.0
    opacity: float = 1.0
    font: str = "hershey-simplex"
    anchor: str = "left-baseline"
    annotation: dict[str, Any] | None = None


@dataclass
class LineElement:
    type: Literal["line"]
    from_mm: tuple[float, float]
    to_mm: tuple[float, float]
    weight_mm: float = 0.2
    opacity: float = 1.0


Element = TextElement | LineElement


@dataclass
class PoemObject:
    swatch: str
    title: str
    source_text: str
    params: dict[str, Any] = field(default_factory=dict)
    page: Page = field(default_factory=Page)
    elements: list[Element] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


    def add_text(self, content: str, x_mm: float, y_mm: float, **kw) -> TextElement:
        el = TextElement(type="text", content=content, x_mm=x_mm, y_mm=y_mm, **kw)
        self.elements.append(el)
        return el

    def add_line(
        self,
        from_mm: tuple[float, float],
        to_mm: tuple[float, float],
        **kw,
    ) -> LineElement:
        el = LineElement(type="line", from_mm=from_mm, to_mm=to_mm, **kw)
        self.elements.append(el)
        return el

    def stamp(self, model_name: str, seed: int | None = None, **extra) -> None:
        self.metadata.update(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model": model_name,
                "seed": seed,
                **extra,
            }
        )


    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PoemObject":
        page = Page(**d.get("page", {}))
        elements: list[Element] = []
        for e in d.get("elements", []):
            t = e.get("type")
            if t == "text":
                elements.append(TextElement(**e))
            elif t == "line":
                e = {**e, "from_mm": tuple(e["from_mm"]), "to_mm": tuple(e["to_mm"])}
                elements.append(LineElement(**e))
            else:
                raise ValueError(f"unknown element type: {t}")
        return cls(
            swatch=d["swatch"],
            title=d["title"],
            source_text=d["source_text"],
            params=d.get("params", {}),
            page=page,
            elements=elements,
            metadata=d.get("metadata", {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PoemObject":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
