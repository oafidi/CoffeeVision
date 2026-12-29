"""One YOLO annotation and the rules that make it valid."""

import math
import re
from collections.abc import Iterator
from dataclasses import astuple, dataclass

DEFAULT_TOLERANCE = 1e-6
MAX_EDGE_OVERSHOOT = 0.0001


class BoxError(ValueError):
    """A label row that cannot be read as a box."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class Box:
    """A labelled drink: its class, center and size, with coordinates from 0 to 1."""

    class_id: int
    x: float
    y: float
    w: float
    h: float

    @classmethod
    def parse(cls, row: str) -> "Box":
        """Read a label row, or raise BoxError with the reason it is malformed."""
        fields = row.split()
        if len(fields) != 5:
            raise BoxError(
                "invalid_row_format", f"Expected 5 fields, found {len(fields)}"
            )
        try:
            values = [float(field) for field in fields]
        except ValueError:
            raise BoxError(
                "non_numeric_value", "All five fields must be numeric"
            ) from None
        if not all(map(math.isfinite, values)):
            raise BoxError(
                "non_finite_value", "NaN and infinity are not valid YOLO values"
            )
        if not re.fullmatch(r"[0-9]+", fields[0]):
            raise BoxError(
                "invalid_class_id",
                f"Expected a defined integer class ID, got {fields[0]}",
            )
        return cls(int(fields[0]), *values[1:])

    @property
    def edges(self) -> tuple[float, float, float, float]:
        """Left, right, top and bottom."""
        return (
            self.x - self.w / 2,
            self.x + self.w / 2,
            self.y - self.h / 2,
            self.y + self.h / 2,
        )

    def problems(
        self, tolerance: float = DEFAULT_TOLERANCE
    ) -> Iterator[tuple[str, str]]:
        """Yield the category and message of each problem with the coordinates."""
        values = (self.x, self.y, self.w, self.h)
        if not all(0 <= value <= 1 for value in values):
            yield (
                "invalid_coordinates",
                f"Expected normalized x, y, width, height, got {values}",
            )
        if self.w <= 0 or self.h <= 0:
            yield (
                "invalid_box_dimensions",
                f"Width and height must be positive, got {(self.w, self.h)}",
            )
            return
        left, right, top, bottom = self.edges
        if not (
            -tolerance <= left < right <= 1 + tolerance
            and -tolerance <= top < bottom <= 1 + tolerance
        ):
            bounds = f"x=[{left:.10g}, {right:.10g}], y=[{top:.10g}, {bottom:.10g}]"
            yield "box_out_of_bounds", f"Invalid box boundaries: {bounds}"

    @property
    def is_valid(self) -> bool:
        return not any(self.problems())

    def clip(self) -> "Box | None":
        """Cut a tiny overshoot at the image edge, or return None if it is too big."""
        if not (0 <= self.x <= 1 and 0 <= self.y <= 1):
            return None
        if not (0 < self.w <= 1 and 0 < self.h <= 1):
            return None
        left, right, top, bottom = self.edges
        if max(-left, right - 1, -top, bottom - 1) > MAX_EDGE_OVERSHOOT:
            return None
        left, right = max(0.0, left), min(1.0, right)
        top, bottom = max(0.0, top), min(1.0, bottom)
        clipped = Box(
            self.class_id,
            (left + right) / 2,
            (top + bottom) / 2,
            right - left,
            bottom - top,
        )
        return clipped if clipped.is_valid else None

    def to_row(self) -> str:
        class_id, *values = astuple(self)
        return " ".join([str(class_id), *(format(value, ".17g") for value in values)])
