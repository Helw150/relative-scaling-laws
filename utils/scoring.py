import math
from copy import deepcopy
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .isoflops import (
    AXIS_TITLE_FONT_SIZE,
    LEGEND_FONT_SIZE,
    MARKERS,
    PALETTE,
    TICK_FONT_SIZE,
    TITLE_FONT_SIZE,
    _legend_top,
)
from .theme import enable_vertical_gridlines

__all__ = [
    "prepare_loss_points",
    "plot_loss_regressions",
    "plot_loss_compute_grid",
    "plot_accuracy_comparison",
    "combine_loss_sigmoid_panels",
]


def prepare_loss_points(
    final_df: pd.DataFrame,
    loss_tasks: Sequence[str],
) -> pd.DataFrame:
    """Reshape loss metrics into tidy points for scatter overlays."""

    if final_df is None or len(final_df) == 0:
        return pd.DataFrame()

    tasks = [task for task in loss_tasks if task in final_df.columns]
    if not tasks or "total_flops" not in final_df.columns:
        return pd.DataFrame()

    id_vars = ["total_flops"]
    optional_ids = ["Run Name", "num_tokens", "num_tokens_billions", "data"]
    for col in optional_ids:
        if col in final_df.columns and col not in id_vars:
            id_vars.append(col)

    tidy = final_df[id_vars + tasks].copy()
    tidy["total_flops"] = pd.to_numeric(tidy["total_flops"], errors="coerce")
    tidy = tidy.dropna(subset=["total_flops"])

    long_df = tidy.melt(
        id_vars=id_vars,
        value_vars=tasks,
        var_name="task",
        value_name="metric_value",
    )
    long_df["metric_value"] = pd.to_numeric(long_df["metric_value"], errors="coerce")
    long_df = long_df.dropna(subset=["metric_value"])

    if "Run Name" in long_df.columns:
        long_df = long_df.rename(columns={"Run Name": "run_name"})
    return long_df


def _fit_r2_logC(xC: np.ndarray, y: np.ndarray) -> float:
    """Return R^2 of linear fit of y ~ a*log10(C) + b."""
    x = np.log10(np.asarray(xC, dtype=float))
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float("nan")

    b1, b0 = np.polyfit(x, y, 1)
    y_hat = b1 * x + b0
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) or np.nan
    if not np.isfinite(ss_tot) or ss_tot == 0.0:
        return float("nan")

    r2 = 1.0 - ss_res / ss_tot
    return float(max(min(r2, 1.0), -1.0))


def plot_loss_regressions(
    raw_points: pd.DataFrame | None = None,
    label_map: dict[str, str] | None = None,
    template: str | dict | None = None,
    title: str = "Loss Scaling vs Compute",
) -> go.Figure:
    """Plot compute-optimal loss vs compute with linear regressions per prompt type."""

    label_map = label_map or {}
    raw_points = raw_points if raw_points is not None and len(raw_points) > 0 else None
    raw_present = raw_points is not None

    task_series: list[str] = []
    if raw_present:
        task_series.extend(raw_points.get("task", pd.Series([], dtype=str)).dropna().tolist())

    seen: set[str] = set()
    tasks: list[str] = []
    for task in task_series:
        if task not in seen:
            tasks.append(task)
            seen.add(task)

    preferred = [
        "Our Modified MCQ Prompt",
        "Continuation Prompt",
        "Traditional MCQ Prompt",
    ]
    labels = [label_map.get(t, str(t)) for t in tasks]
    order = [lab for lab in preferred if lab in labels] + [
        lab for lab in labels if lab not in preferred
    ]

    color_map = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(order)}
    marker_map = {lab: MARKERS[i % len(MARKERS)] for i, lab in enumerate(order)}

    fig = go.Figure()
    annotation_info: dict[str, dict[str, str | float]] = {}

    for task in tasks:
        display = label_map.get(task, str(task))

        raw_sub = None
        if raw_present:
            raw_sub = raw_points[raw_points["task"] == task].copy()
            if len(raw_sub) > 0:
                raw_sub["total_flops"] = pd.to_numeric(raw_sub["total_flops"], errors="coerce")
                raw_sub["metric_value"] = pd.to_numeric(raw_sub["metric_value"], errors="coerce")
                raw_sub = raw_sub.dropna(subset=["total_flops", "metric_value"])
                raw_sub = raw_sub[raw_sub["total_flops"] > 0]
                raw_sub = raw_sub.sort_values("total_flops")
                if len(raw_sub) == 0:
                    raw_sub = None
            else:
                raw_sub = None

        sub = pd.DataFrame()

        fit_df: pd.DataFrame | None = None
        if raw_sub is not None and len(raw_sub) >= 2:
            fit_df = raw_sub
        elif len(sub) >= 2:
            fit_df = sub
        else:
            fit_df = None

        r2 = float("nan")
        has_fit = False
        line_x_vals: list[float] | None = None
        line_y_vals: list[float] | None = None
        if fit_df is not None:
            x_fit = fit_df["total_flops"].to_numpy(dtype=float)
            y_fit = fit_df["metric_value"].to_numpy(dtype=float)
            log_x_fit = np.log10(x_fit)
            r2 = _fit_r2_logC(x_fit, y_fit)
            has_fit = (
                len(x_fit) >= 2 and np.isfinite(r2) and not np.allclose(log_x_fit, log_x_fit[0])
            )
            if has_fit:
                m, b = np.polyfit(log_x_fit, y_fit, 1)
                x_fit_line = np.linspace(log_x_fit.min(), log_x_fit.max(), 200)
                y_fit_line = (m * x_fit_line + b).astype(float)
                line_x_vals = (10**x_fit_line).astype(float).tolist()
                line_y_vals = y_fit_line.tolist()

        if raw_sub is not None and len(raw_sub) > 0:
            hover_lines = ["Compute FLOPs: %{x:.2e}", "Loss: %{y:.3f}"]
            custom_fields: list[np.ndarray] = []
            column_order: list[str] = []
            if "run_name" in raw_sub.columns:
                custom_fields.append(raw_sub["run_name"].astype(str).to_numpy())
                column_order.append("run_name")
            if "num_tokens_billions" in raw_sub.columns:
                custom_fields.append(
                    pd.to_numeric(raw_sub["num_tokens_billions"], errors="coerce").to_numpy()
                )
                column_order.append("num_tokens_billions")

            customdata = np.column_stack(custom_fields) if custom_fields else None

            hover_parts: list[str] = []
            if "run_name" in column_order:
                hover_parts.append("Run: %{customdata[0]}")
            if "num_tokens_billions" in column_order:
                idx = column_order.index("num_tokens_billions")
                hover_parts.append(f"Tokens (B): %{{customdata[{idx}]:.1f}}")
            hover_parts.extend(hover_lines)
            hover_template = "<br>".join(hover_parts) + "<extra></extra>"

            fig.add_trace(
                go.Scatter(
                    x=raw_sub["total_flops"].tolist(),
                    y=raw_sub["metric_value"].tolist(),
                    mode="markers",
                    marker=dict(
                        color=color_map.get(display, PALETTE[0]),
                        symbol=marker_map.get(display, "circle"),
                        size=6,
                        opacity=0.28,
                        line=dict(width=0.8, color=color_map.get(display, PALETTE[0])),
                    ),
                    name=display,
                    legendgroup=display,
                    showlegend=False,
                    customdata=customdata,
                    hovertemplate=hover_template,
                    meta="raw_points",
                )
            )

        if len(sub) > 0:
            x_vals = sub["total_flops"].to_numpy(dtype=float)
            y_vals = sub["metric_value"].to_numpy(dtype=float)
            fig.add_trace(
                go.Scatter(
                    x=x_vals.tolist(),
                    y=y_vals.tolist(),
                    mode="markers",
                    marker=dict(
                        color=color_map.get(display, PALETTE[0]),
                        symbol=marker_map.get(display, "circle"),
                        size=9,
                        opacity=0.7,
                        line=dict(width=1.2, color=color_map.get(display, PALETTE[0])),
                    ),
                    name=display,
                    legendgroup=display,
                )
            )

        if has_fit and line_x_vals is not None and line_y_vals is not None:
            fig.add_trace(
                go.Scatter(
                    x=line_x_vals,
                    y=line_y_vals,
                    mode="lines",
                    line=dict(color=color_map.get(display, PALETTE[0]), width=2.5, dash="dash"),
                    name=display,
                    legendgroup=display,
                    showlegend=False,
                )
            )

        text = f"R<sup>2</sup>={r2:0.2f}" if has_fit else "R^2=NA"

        annotation_info[display] = {
            "text": text,
            "color": color_map.get(display, PALETTE[0]),
            "val": np.log10(line_y_vals[0]) + 0.1,
        }

    fig.update_layout(
        template=template or "plotly_white",
        title=title,
        title_font_size=TITLE_FONT_SIZE,
        font=dict(size=TICK_FONT_SIZE),
        xaxis_title="Compute FLOPs (C)",
        yaxis_title="Loss (↓ better)",
        legend=_legend_top(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.1,
            yanchor="bottom",
            traceorder="grouped",
            entrywidthmode=None,
            entrywidth=None,
            font=dict(size=LEGEND_FONT_SIZE),
        ),
    )
    fig.update_xaxes(
        type="log",
        dtick=1,
        title_font_size=AXIS_TITLE_FONT_SIZE,
        tickfont=dict(size=TICK_FONT_SIZE),
    )
    fig.update_yaxes(
        title_font_size=AXIS_TITLE_FONT_SIZE, tickfont=dict(size=TICK_FONT_SIZE), type="log"
    )

    preference_stack = [
        "Our Modified MCQ Prompt",
        "Continuation Prompt",
        "Traditional MCQ Prompt",
    ]
    stacked_labels: list[str] = [lab for lab in preference_stack if lab in annotation_info]
    for lab in annotation_info:
        if lab not in stacked_labels:
            stacked_labels.append(lab)

    if stacked_labels:
        for idx, label in enumerate(stacked_labels):
            info = annotation_info[label]
            y_loc = info["val"]
            fig.add_annotation(
                x=18.45,
                y=y_loc,
                xref="x",
                yref="y",
                text=info["text"],
                showarrow=False,
                xanchor="right",
                yanchor="middle",
                align="right",
                font=dict(size=18, color=info["color"]),
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0)",
            )

    enable_vertical_gridlines(fig)
    return fig


def plot_loss_compute_grid(
    df: pd.DataFrame,
    tasks: Sequence[str],
    *,
    template: str | dict | None = None,
    n_cols: int = 3,
    title: str = "Compute vs Loss by Task",
) -> tuple[go.Figure, int]:
    """Return a subplot grid showing compute vs loss regressions by task."""

    template = template or "plotly_white"
    if df is None or len(df) == 0 or not tasks:
        empty = go.Figure()
        empty.update_layout(title="No loss data to plot", template=template)
        enable_vertical_gridlines(empty)
        return empty, 1

    n_cols = max(1, int(n_cols))
    n_rows = max(1, math.ceil(len(tasks) / n_cols))
    subplot_titles = [task.replace("_", " ").title() for task in tasks]

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )

    base_color = PALETTE[0]

    for idx, task in enumerate(tasks):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        metric_key = f"lm_eval/{task}/choice_logprob"
        color = base_color
        marker_symbol = MARKERS[idx % len(MARKERS)]
        x_title = "Compute FLOPs (C)" if row == n_rows else ""
        y_title = "Loss (↓ better)" if col == 1 else ""

        loss_points = prepare_loss_points(df, [metric_key])
        if len(loss_points) == 0:
            axis_index = idx + 1
            suffix = "" if axis_index == 1 else str(axis_index)
            fig.add_annotation(
                text="No data",
                x=0.5,
                y=0.5,
                xref=f"x{suffix} domain",
                yref=f"y{suffix} domain",
                showarrow=False,
                font=dict(size=12, color="#666"),
            )
            fig.update_xaxes(type="log", title_text=x_title, row=row, col=col)
            fig.update_yaxes(type="log", title_text=y_title, row=row, col=col)
            continue

        series = loss_points.copy()
        series["total_flops"] = pd.to_numeric(series["total_flops"], errors="coerce")
        series["metric_value"] = pd.to_numeric(series["metric_value"], errors="coerce")
        series = series.dropna(subset=["total_flops", "metric_value"])
        series = series[series["total_flops"] > 0]
        if len(series) == 0:
            fig.update_xaxes(type="log", title_text=x_title, row=row, col=col)
            fig.update_yaxes(type="log", title_text=y_title, row=row, col=col)
            continue

        series = series.sort_values("total_flops")
        x_vals = series["total_flops"].to_numpy(dtype=float)
        y_vals = series["metric_value"].to_numpy(dtype=float)

        fig.add_trace(
            go.Scatter(
                x=x_vals.tolist(),
                y=y_vals.tolist(),
                mode="markers",
                marker=dict(
                    color=color,
                    symbol=marker_symbol,
                    size=7,
                    opacity=0.65,
                    line=dict(color=color, width=1.0),
                ),
                showlegend=False,
                hovertemplate="Compute FLOPs: %{x:.2e}<br>Loss: %{y:.3f}<extra></extra>",
                name=task,
            ),
            row=row,
            col=col,
        )

        r2 = _fit_r2_logC(x_vals, y_vals)
        log_x = np.log10(x_vals)
        if len(x_vals) >= 2 and np.isfinite(r2) and not np.allclose(log_x, log_x[0]):
            m, b = np.polyfit(log_x, y_vals, 1)
            x_line = np.linspace(log_x.min(), log_x.max(), 200)
            y_line = (m * x_line + b).astype(float)
            fig.add_trace(
                go.Scatter(
                    x=(10**x_line).tolist(),
                    y=y_line.tolist(),
                    mode="lines",
                    line=dict(color=color, width=2.0, dash="dash"),
                    showlegend=False,
                    name=f"{task}-fit",
                ),
                row=row,
                col=col,
            )
            annotation_text = f"R²={r2:0.2f}"
        else:
            annotation_text = "R²=N/A"

        axis_index = idx + 1
        suffix = "" if axis_index == 1 else str(axis_index)
        fig.add_annotation(
            text=annotation_text,
            x=0.03,
            y=0.1,
            xref=f"x{suffix} domain",
            yref=f"y{suffix} domain",
            showarrow=False,
            xanchor="left",
            font=dict(size=12, color=color),
        )

        fig.update_xaxes(type="log", title_text=x_title, row=row, col=col)
        fig.update_yaxes(type="log", title_text=y_title, row=row, col=col)

    total_slots = n_rows * n_cols
    if total_slots > len(tasks):
        for pad_idx in range(len(tasks), total_slots):
            row = pad_idx // n_cols + 1
            col = pad_idx % n_cols + 1
            fig.update_xaxes(visible=False, row=row, col=col)
            fig.update_yaxes(visible=False, row=row, col=col)

    fig.update_layout(
        template=template,
        title=title,
        height=340 * n_rows,
        width=1180,
        showlegend=False,
    )
    enable_vertical_gridlines(fig)
    return fig, n_rows


def plot_accuracy_comparison(
    df: pd.DataFrame,
    acc_tasks: Sequence[str],
    *,
    label_map: dict[str, str] | None = None,
    template: str | dict | None = None,
    title: str = "Relative Prompt Accuracy",
    base_task: str | None = None,
) -> go.Figure:
    """Compare prompt variants by plotting accuracy vs. a baseline accuracy."""

    label_map = label_map or {}
    fig = go.Figure()

    if df is None or len(df) == 0 or not acc_tasks:
        fig.update_layout(title="No accuracy data to plot", template=template or "plotly_white")
        enable_vertical_gridlines(fig)
        return fig

    acc_columns = [col for col in acc_tasks if col in df.columns]
    if not acc_columns:
        fig.update_layout(title="No accuracy data to plot", template=template or "plotly_white")
        enable_vertical_gridlines(fig)
        return fig

    base_task = base_task or acc_columns[0]
    if base_task not in df.columns:
        fig.update_layout(
            title="Baseline accuracy column not found",
            template=template or "plotly_white",
        )
        enable_vertical_gridlines(fig)
        return fig

    base_label = label_map.get(base_task, str(base_task))

    preferred = [
        "Our Modified MCQ Prompt",
        "Continuation Prompt",
        "Traditional MCQ Prompt",
    ]
    variant_cols = [col for col in acc_columns if col != base_task]
    if not variant_cols:
        fig.update_layout(
            title="Need at least one alternate prompt accuracy",
            template=template or "plotly_white",
        )
        enable_vertical_gridlines(fig)
        return fig

    labels = [label_map.get(col, str(col)) for col in variant_cols]
    order = [lab for lab in preferred if lab in labels] + [
        lab for lab in labels if lab not in preferred
    ]

    color_map = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(order)}
    marker_map = {lab: MARKERS[i % len(MARKERS)] for i, lab in enumerate(order)}

    x_base = pd.to_numeric(df[base_task], errors="coerce")
    x_base = x_base.where(x_base > 0)

    y_all: list[float] = []
    for col in variant_cols:
        display = label_map.get(col, str(col))
        y_series = pd.to_numeric(df[col], errors="coerce")
        mask = x_base.notna() & y_series.notna()
        if not mask.any():
            continue
        x_vals = x_base[mask].to_numpy(dtype=float)
        y_vals = y_series[mask].to_numpy(dtype=float) - x_vals
        base_color = color_map.get(display, PALETTE[0])
        fig.add_trace(
            go.Scatter(
                x=(x_vals).tolist(),
                y=y_vals.tolist(),
                mode="markers",
                marker=dict(
                    color=base_color,
                    symbol=marker_map.get(display, "circle"),
                    size=9,
                    opacity=0.7,
                    line=dict(width=1.2, color=base_color),
                ),
                name=display,
                legendgroup=display,
                hovertemplate=(
                    f"{base_label}: %{{x:.1%}}<br>"
                    f"{display}: %{{y:.1%}}<br>Δ: %{{customdata[0]:+.1f}} pts<extra></extra>"
                ),
                customdata=((y_vals - x_vals) * 100.0)[:, None],
            )
        )
        y_all.extend(y_vals.tolist())

    parity_x = [0.2, 0.9]
    fig.add_trace(
        go.Scatter(
            x=parity_x,
            y=[0, 0],
            mode="lines",
            line=dict(color="rgba(120,120,120,0.6)", width=2, dash="dash"),
            name="Parity",
            hoverinfo="skip",
            showlegend=True,
        )
    )

    fig.update_layout(
        template=template or "plotly_white",
        title=title,
        title_font_size=TITLE_FONT_SIZE,
        font=dict(size=TICK_FONT_SIZE),
        legend=_legend_top(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="bottom",
            traceorder="grouped",
            entrywidthmode="fraction",
            entrywidth=0.32,
            font=dict(size=LEGEND_FONT_SIZE),
        ),
    )

    fig.update_xaxes(
        title=f"{base_label} accuracy",
        type="log",
        tickmode="array",
        range=parity_x,
        tickformat=".0%",
        title_font_size=AXIS_TITLE_FONT_SIZE,
        tickfont=dict(size=TICK_FONT_SIZE),
    )
    fig.update_yaxes(
        title="Change in Accuracy",
        tickformat=".0%",
        type="log",
        # range=[-0., 0.1],
        title_font_size=AXIS_TITLE_FONT_SIZE,
        tickfont=dict(size=TICK_FONT_SIZE),
    )

    enable_vertical_gridlines(fig)

    return fig


def combine_loss_sigmoid_panels(
    fig_reg: go.Figure,
    fig_sig: go.Figure,
    *,
    template: str | dict | None = None,
    height: int = 500,
    width: int = 1120,
    horizontal_spacing: float = 0.08,
    column_widths: tuple[float, float] = (0.5, 0.5),
    right_axis_mode: str = "loss_to_accuracy",
) -> go.Figure:
    """Arrange loss regressions and a second panel side-by-side."""

    title_left = fig_reg.layout.title.text if fig_reg.layout.title else "Loss Scaling vs Compute"
    title_right = fig_sig.layout.title.text if fig_sig.layout.title else "Loss Predicts Accuracy"

    combo = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=horizontal_spacing,
        column_widths=column_widths,
        subplot_titles=(title_left, title_right),
    )

    n_cols = 2

    def _add_traces(fig_src: go.Figure, row: int, col: int, *, hide_legend: bool = False) -> None:
        for tr in fig_src.data:
            trace_dict = tr.to_plotly_json()
            if hide_legend:
                trace_dict["showlegend"] = False
            trace_obj = go.Figure(data=[trace_dict]).data[0]
            combo.add_trace(trace_obj, row=row, col=col)

    _add_traces(fig_reg, 1, 1, hide_legend=False)
    _add_traces(fig_sig, 1, 2, hide_legend=True)

    def _copy_annotations(fig_src: go.Figure, row: int, col: int) -> None:
        ann_list = getattr(fig_src.layout, "annotations", None) or []
        axis_index = (row - 1) * n_cols + col
        for ann in ann_list:
            if hasattr(ann, "to_plotly_json"):
                ann_dict = ann.to_plotly_json()
            else:
                ann_dict = deepcopy(ann)
            xref = ann_dict.get("xref")
            yref = ann_dict.get("yref")
            if isinstance(xref, str) and xref != "paper":
                base_x = "x" if axis_index == 1 else f"x{axis_index}"
                if xref.endswith(" domain"):
                    ann_dict["xref"] = f"{base_x} domain"
                else:
                    ann_dict["xref"] = base_x
            if isinstance(yref, str) and yref != "paper":
                base_y = "y" if axis_index == 1 else f"y{axis_index}"
                if yref.endswith(" domain"):
                    ann_dict["yref"] = f"{base_y} domain"
                else:
                    ann_dict["yref"] = base_y
            combo.add_annotation(ann_dict)

    _copy_annotations(fig_reg, 1, 1)
    _copy_annotations(fig_sig, 1, 2)

    combo.update_xaxes(
        type="log",
        title_text="Compute FLOPs (C)",
        dtick=1,
        title_font_size=AXIS_TITLE_FONT_SIZE,
        tickfont=dict(size=TICK_FONT_SIZE),
        row=1,
        col=1,
    )
    combo.update_yaxes(
        title_text="Loss (↓ better)",
        type="log",
        title_font_size=AXIS_TITLE_FONT_SIZE,
        tickfont=dict(size=TICK_FONT_SIZE),
        row=1,
        col=1,
    )
    if right_axis_mode == "loss_to_accuracy":
        combo.update_xaxes(
            autorange="reversed",
            title_text="Loss (− choice log-prob)",
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            row=1,
            col=2,
        )
        combo.update_yaxes(
            title_text="Accuracy (%)",
            range=[0.20, 1.0],
            tickformat=".0%",
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            row=1,
            col=2,
        )
    elif right_axis_mode == "accuracy_vs_compute":
        combo.update_xaxes(
            type="log",
            dtick=1,
            title_text="Compute FLOPs (C)",
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            row=1,
            col=2,
        )
        combo.update_yaxes(
            title_text="Accuracy (%)",
            tickformat=".0%",
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            row=1,
            col=2,
        )
    elif right_axis_mode == "accuracy_vs_accuracy":
        src_xaxis = getattr(fig_sig.layout, "xaxis", None)
        src_yaxis = getattr(fig_sig.layout, "yaxis", None)

        x_kwargs: dict[str, object] = {
            "row": 1,
            "col": 2,
            "tickfont": dict(size=TICK_FONT_SIZE),
            "title_font_size": AXIS_TITLE_FONT_SIZE,
        }
        y_kwargs: dict[str, object] = {
            "row": 1,
            "col": 2,
            "tickfont": dict(size=TICK_FONT_SIZE),
            "title_font_size": AXIS_TITLE_FONT_SIZE,
        }

        if src_xaxis is not None:
            title_obj = getattr(src_xaxis, "title", None)
            if title_obj is not None:
                x_kwargs["title_text"] = getattr(title_obj, "text", None)
            if getattr(src_xaxis, "tickformat", None) is not None:
                x_kwargs["tickformat"] = getattr(src_xaxis, "tickformat", None)
            if getattr(src_xaxis, "range", None) is not None:
                x_kwargs["range"] = getattr(src_xaxis, "range", None)
            if getattr(src_xaxis, "constrain", None) is not None:
                x_kwargs["constrain"] = getattr(src_xaxis, "constrain", None)
        else:
            x_kwargs.update(
                {"title_text": "Baseline accuracy", "tickformat": ".0%", "range": [0.2, 1.0]}
            )

        axis_index = (1 - 1) * n_cols + 2

        if src_yaxis is not None:
            title_obj = getattr(src_yaxis, "title", None)
            if title_obj is not None:
                y_kwargs["title_text"] = getattr(title_obj, "text", None)
            if getattr(src_yaxis, "tickformat", None) is not None:
                y_kwargs["tickformat"] = getattr(src_yaxis, "tickformat", None)
            if getattr(src_yaxis, "range", None) is not None:
                y_kwargs["range"] = getattr(src_yaxis, "range", None)
            if getattr(src_yaxis, "scaleanchor", None) is not None:
                y_kwargs["scaleanchor"] = f"x{axis_index}"
            if getattr(src_yaxis, "scaleratio", None) is not None:
                y_kwargs["scaleratio"] = getattr(src_yaxis, "scaleratio", None)
        else:
            y_kwargs.update(
                {
                    "title_text": "Prompt accuracy",
                    "tickformat": ".0%",
                    "range": [0.2, 1.0],
                    "scaleanchor": f"x{axis_index}",
                    "scaleratio": 1.0,
                }
            )

        combo.update_xaxes(**x_kwargs)
        combo.update_yaxes(**y_kwargs)
    else:
        combo.update_xaxes(row=1, col=2)
        combo.update_yaxes(row=1, col=2)

    combo.update_layout(
        template=template or fig_reg.layout.template or fig_sig.layout.template or "plotly_white",
        legend=_legend_top(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.12,
            yanchor="bottom",
            traceorder="grouped",
            entrywidthmode="fraction",
            entrywidth=0.3,
            font=dict(size=LEGEND_FONT_SIZE),
        ),
        font=dict(size=TICK_FONT_SIZE),
        height=height,
        width=width,
    )

    for ann in combo.layout.annotations or []:
        text = getattr(ann, "text", "")
        if text == title_left or text == title_right:
            ann.update(font=dict(size=LEGEND_FONT_SIZE + 5))
            current_y = getattr(ann, "y", 1.0)
            ann.update(y=min(current_y + 0.02, 1.08))

    enable_vertical_gridlines(combo)
    return combo
