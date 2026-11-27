"""Shared deterministic rendering and bounding-box utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import ImageFont

from factory.schemas import BoundingBox


def get_dejavu_font_path(bold: bool = False) -> str:
    """Return path to bundled DejaVuSans font from matplotlib for cross-platform consistency."""
    data_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidate = data_dir / filename
    if candidate.exists():
        return str(candidate)
    # Fallback to Windows Arial or default
    win_font = Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf")
    if win_font.exists():
        return str(win_font)
    return ""


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = get_dejavu_font_path(bold=bold)
    if path and os.path.exists(path):
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def extract_mpl_text_bboxes(
    fig: plt.Figure,
    artists: Iterable[tuple[str, object, str, bool]],
    img_width: int,
    img_height: int,
    pad: float = 0.0,
) -> list[BoundingBox]:
    """Convert matplotlib artist window extents into top-left image pixel BoundingBoxes.

    Args:
        fig: Drawn matplotlib Figure.
        artists: Iterable of (label, artist, kind, check_overlap).
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        pad: Optional shrink/expand padding in pixels.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: list[BoundingBox] = []
    for label, artist, kind, check_overlap in artists:
        if artist is None:
            continue
        try:
            ext = artist.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if ext.width <= 0 or ext.height <= 0:
            continue
        x0 = float(ext.x0) - pad
        x1 = float(ext.x1) + pad
        # Matplotlib window coordinates have origin at bottom-left; convert to top-left
        y0 = float(img_height - ext.y1) - pad
        y1 = float(img_height - ext.y0) + pad
        boxes.append(
            BoundingBox(
                label=label,
                x0=round(x0, 2),
                y0=round(y0, 2),
                x1=round(x1, 2),
                y1=round(y1, 2),
                kind=kind,
                check_overlap=check_overlap,
            )
        )
    return boxes


def measure_pil_text_bbox(
    draw,
    label: str,
    xy: tuple[float, float],
    text: str,
    font,
    anchor: str = "lt",
    kind: str = "text",
    check_overlap: bool = True,
    pad: float = 0.0,
) -> BoundingBox:
    """Measure a Pillow text element in top-left image pixel coordinates."""
    box = draw.textbbox(xy, text, font=font, anchor=anchor)
    return BoundingBox(
        label=label,
        x0=round(float(box[0]) - pad, 2),
        y0=round(float(box[1]) - pad, 2),
        x1=round(float(box[2]) + pad, 2),
        y1=round(float(box[3]) + pad, 2),
        kind=kind,
        check_overlap=check_overlap,
    )


def register_rect_bbox(
    label: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kind: str = "symbol",
    check_overlap: bool = True,
) -> BoundingBox:
    """Create a normalized BoundingBox from top-left pixel coordinates."""
    return BoundingBox(
        label=label,
        x0=round(float(x0), 2),
        y0=round(float(y0), 2),
        x1=round(float(x1), 2),
        y1=round(float(y1), 2),
        kind=kind,
        check_overlap=check_overlap,
    )
