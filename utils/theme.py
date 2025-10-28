from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio


def marimo_theme(mo, default: str = "light") -> str:
    """Return the active marimo theme.

    Removed silent fallback; callers outside marimo should supply a theme
    explicitly instead of relying on a default.
    """
    return mo.app_meta().theme


def apply_plotly_theme(mo):
    """Set plotly theme based on the current marimo theme."""
    template_map = {"dark": "plotly_dark", "light": "plotly_white"}
    template = template_map[marimo_theme(mo)]
    pio.templates.default = template
    return template


def center_legend(
    *,
    x: float = 0.5,
    y: float = 1.02,
    orientation: str = "h",
    xanchor: str = "center",
    yanchor: str = "bottom",
    bgcolor: str = "rgba(0,0,0,0)",
    borderwidth: float = 0,
    entrywidthmode: str | None = "fraction",
    entrywidth: float | None = None,
    **overrides,
) -> dict:
    """Return a Plotly legend layout centered horizontally.

    Parameters mirror Plotly's layout.legend options but default to a centered,
    horizontal legend. Callers can override any field via keyword arguments.
    """

    base = {
        "orientation": orientation,
        "xanchor": xanchor,
        "x": x,
        "yanchor": yanchor,
        "y": y,
        "bgcolor": bgcolor,
        "borderwidth": borderwidth,
    }
    if entrywidthmode is not None:
        base["entrywidthmode"] = entrywidthmode
    if entrywidth is not None:
        base["entrywidth"] = entrywidth
    base.update(overrides)
    return base




def bottom_legend(
    *,
    x: float = 0.5,
    y: float = -0.3,
    orientation: str = "h",
    xanchor: str = "center",
    yanchor: str = "top",
    entrywidthmode: str | None = "fraction",
    entrywidth: float | None = None,
    **overrides,
) -> dict:
    """Return a Plotly legend layout centered beneath the figure."""

    return center_legend(
        x=x,
        y=y,
        orientation=orientation,
        xanchor=xanchor,
        yanchor=yanchor,
        entrywidthmode=entrywidthmode,
        entrywidth=entrywidth,
        **overrides,
    )

def enable_vertical_gridlines(fig: go.Figure, *, log_dtick: float = 1.0) -> None:
    """Ensure vertical grid lines across every x-axis and set log dticks."""

    fig.update_xaxes(showgrid=True)

    def _set_dtick(axis):  # axis is a plotly.graph_objs.layout.XAxis
        if getattr(axis, "type", None) == "log":
            axis.update(dtick=log_dtick)

    fig.for_each_xaxis(_set_dtick)
