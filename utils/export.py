from __future__ import annotations

from pathlib import Path
from typing import Iterable


def save_plotly(
    fig,
    out_base: str | Path,
    *,
    width: int = 1600,
    height: int = 900,
    scale: int | float = 2,
    formats: Iterable[str] = ("pdf", "png"),
) -> None:
    """Save a Plotly figure to multiple formats.

    - fig: a plotly.graph_objects.Figure
    - out_base: path without extension (e.g., "path/to/figure")
    - formats: e.g., ("pdf", "png")

    Any export error will propagate instead of being silently ignored.
    """
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out_path = base.with_suffix("." + fmt)
        # plotly handles format from extension; keep explicit width/height/scale
        fig.write_image(str(out_path), width=width, height=height, scale=scale)
