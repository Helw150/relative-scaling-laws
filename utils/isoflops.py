from __future__ import annotations
import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.theme import center_legend, enable_vertical_gridlines
from utils.flops import flops_per_token_gqa


PALETTE = [
    "#1877F2",
    "#F0701A",
    "#5A24C7",
    "#E42C97",
    "#00487C",
    "#0EAC96",
    "#AB76FF",
    "#B50550",
    "#0099E6",
    "#22085F",
    "#783301",
]
ORANGE = "#F0701A"
GREY = "#888888"
MARKERS = ["circle", "square", "diamond", "triangle-up", "triangle-down", "x"]

FORECAST_MAX_C: float = 1e21

TITLE_FONT_SIZE = 32
SUBPLOT_TITLE_FONT_SIZE = 22
AXIS_TITLE_FONT_SIZE = 22
TICK_FONT_SIZE = 18
LEGEND_FONT_SIZE = 18
ANNOTATE = False

RIBBON_FILL_ALPHA: float = 0.35


def _legend_top(**overrides) -> dict:
    """Return a shared legend layout positioned above the figure."""

    base = center_legend(y=1.18, entrywidth=0.18, bgcolor="rgba(0,0,0,0)", borderwidth=0)
    base.update(overrides)
    return base


def display_dataset_name(name: str) -> str:
    """Human-friendly display names for datasets used in figures.

    Mapping requested for figure labels:
      - comma -> CommonPile
      - dclm  -> DCLM Baseline
      - nemo  -> Nemotron

    Applies a case-insensitive, prefix-based mapping to cover variants like
    "nemo-wider-depth-adapt" while preserving unknown names as-is.
    """
    s = str(name)
    sl = s.lower()
    if sl.startswith("comma"):
        return "CommonPile"
    if sl.startswith("dclm"):
        return "DCLM Baseline"
    if sl.startswith("nemo"):
        return "Nemotron"
    return s


def _rgba(hex_color: str, alpha: float = 0.25) -> str:
    """Convert a hex color to rgba string with alpha; passthrough on parsing failure."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    return f"rgba({r},{g},{b},{alpha})"


def build_country_color_map(
    countries: Iterable[str], *, priority: Iterable[str] | None = None
) -> dict[str, str]:
    """Stable mapping: label -> color using PALETTE order.

    When ``priority`` is provided, those labels are forced to the front (in the
    order supplied) so the first entry receives the canonical blue. This keeps
    baseline series visually consistent across figures.
    """

    ordered = list(countries)
    if priority:
        # Preserve first occurrence for each priority label and keep remaining
        # labels in their original order to avoid reshuffling legends.
        priority_list = []
        seen = set()
        for label in priority:
            if label in ordered and label not in seen:
                priority_list.append(label)
                seen.add(label)
        remainder = [c for c in ordered if c not in seen]
        ordered = priority_list + remainder
    return {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(ordered)}


def build_dataset_style_map(datasets: Iterable[str]) -> dict[str, dict]:
    """Stable mapping: Dataset -> marker (line style fixed as dashed)."""

    datasets = list(datasets)
    style: dict[str, dict] = {}
    for i, d in enumerate(datasets):
        style[d] = {
            "marker": MARKERS[i % len(MARKERS)],
            "dash": "dash",
        }
    return style


def build_dataset_color_map(datasets: Iterable[str]) -> dict[str, str]:
    """Stable mapping: Dataset -> color using PALETTE order.

    Kept separate from country color map to make intent explicit.
    """
    ds = list(datasets)
    return {d: PALETTE[i % len(PALETTE)] for i, d in enumerate(ds)}


def _one_sided_p_positive(r: float | None, p_two_sided: float | None) -> float:
    """Convert two-sided Pearson p-value to one-sided p-value for H1: r > 0.

    If r is positive, p+ = p_two/2; else p+ = 1 - p_two/2. Returns NaN on invalid inputs.
    """
    if r is None or p_two_sided is None or not (np.isfinite(r) and np.isfinite(p_two_sided)):
        return np.nan
    p_two = float(p_two_sided)
    if r >= 0:
        p_pos = p_two / 2.0
    else:
        p_pos = 1.0 - (p_two / 2.0)
    if not np.isfinite(p_pos):
        return np.nan
    return float(max(0.0, min(1.0, p_pos)))


def _format_p_value_compact(p: float) -> str:
    """Compact P-value: "P<0.001" or "P=0.012" with no spaces."""
    if not np.isfinite(p):
        return "P=—"
    if p < 0.001:
        return "P<0.001"
    return f"P={p:.3f}"


def _format_corr_annotation_pearson(r: float | None, p_two_sided: float | None) -> str:
    """Return: "Pearson R = X (P=Y)" with one-sided P for H1: r > 0.

    - R shown to 2 decimals when finite; otherwise em dash.
    - P formatted as compact (no spaces), 3 decimals, or <0.001.
    """
    r_txt = "—" if (r is None or not np.isfinite(r)) else f"{r:.2f}"
    p_pos = _one_sided_p_positive(r, p_two_sided)
    p_txt = _format_p_value_compact(p_pos)
    return f"Pearson R = {r_txt} ({p_txt})"


def _ensure_structural_columns(
    df: pd.DataFrame, required: Iterable[str] = ("data", "total_flops", "num_tokens")
) -> pd.DataFrame:
    """Ensure required structural columns exist, deriving from 'Run Name' when needed.

    Mutates and returns the original DataFrame for convenience.
    """
    missing = [c for c in required if c not in df.columns]
    if not missing:
        return df
    if "Run Name" not in df.columns:
        raise KeyError(f"Missing columns {missing} and cannot derive without 'Run Name' present")
    parsed = df["Run Name"].apply(lambda x: pd.Series(parse_model_name(str(x))))
    parsed = parsed.rename(columns={"tokens": "num_tokens", "flops": "total_flops"})
    for col in required:
        if col not in df.columns and col in parsed.columns:
            df[col] = parsed[col]
    return df


def _bootstrap_pi_linear(
    x: np.ndarray,
    y: np.ndarray,
    x_fit: np.ndarray,
    *,
    B: int,
    lo_q: float,
    hi_q: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap prediction interval for linear fit y = b1*x + b0.

    Returns (y_lo, y_hi) arrays aligned to x_fit.
    """
    n = len(x)
    preds = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        xb = x[idx]
        yb = y[idx]
        if np.var(xb) == 0:
            continue
        b1b, b0b = np.polyfit(xb, yb, 1)
        resid = yb - (b1b * xb + b0b)
        dof = max(n - 2, 1)
        sigma_b = float(np.sqrt(max((resid**2).sum() / dof, 1e-12)))
        xbar = float(xb.mean())
        Sxx = float(((xb - xbar) ** 2).sum()) or 1.0
        v_pred = 1.0 + 1.0 / n + ((x_fit - xbar) ** 2) / Sxx
        z = rng.standard_normal()
        preds.append((b1b * x_fit + b0b) + z * sigma_b * np.sqrt(v_pred))
    if preds:
        pred = np.vstack(preds)
        lo = np.percentile(pred, lo_q, axis=0)
        hi = np.percentile(pred, hi_q, axis=0)
    else:
        lo = np.full_like(x_fit, np.nan)
        hi = np.full_like(x_fit, np.nan)
    return lo, hi


def _bootstrap_fit_linear(
    x: np.ndarray,
    y: np.ndarray,
    x_fit: np.ndarray,
    *,
    B: int,
    lo_q: float,
    hi_q: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Bootstrap predictions and slope stats for linear fit y = b1*x + b0.

    Returns (y_lo, y_hi, slope_lo_approx, slope_hi_approx, slope_mean, slope_std).
    - y_lo/y_hi are percentile bands at [lo_q, hi_q].
    - slope_* use a normal approximation at 99.9% when requested by caller
      (caller can derive bounds via mean ± z*std).
    """
    n = len(x)
    preds = []
    slopes = []
    y_lo = [float(min(y))]
    y_hi = [float(max(y))]
    for _ in range(B):
        idx = rng.integers(0, n, n)
        xb = x[idx]
        yb = y[idx]
        if np.var(xb) == 0:
            continue
        b1b, b0b = np.polyfit(xb, yb, 1)
        slopes.append(float(b1b))
        resid = yb - (b1b * xb + b0b)
        dof = max(n - 2, 1)
        sigma_b = float(np.sqrt(max((resid**2).sum() / dof, 1e-12)))
        xbar = float(xb.mean())
        Sxx = float(((xb - xbar) ** 2).sum()) or 1.0
        v_pred = 1.0 + 1.0 / n + ((x_fit - xbar) ** 2) / Sxx
        z = rng.standard_normal()
        preds.append((b1b * x_fit + b0b) + z * sigma_b * np.sqrt(v_pred))
    if preds and False:
        pred = np.vstack(preds)
        y_lo = np.percentile(pred, lo_q, axis=0)
        y_hi = np.percentile(pred, hi_q, axis=0)
    else:
        y_lo = np.full_like(x_fit, np.nan)
        y_hi = np.full_like(x_fit, np.nan)
    if slopes:
        slope_mean = float(np.mean(slopes))
        slope_std = float(np.std(slopes, ddof=1)) if len(slopes) > 1 else 0.0
        # Return placeholders for CI; caller can compute mean ± z*std
        z999 = 1.96
        slo_lo = float(slope_mean - z999 * slope_std)
        slo_hi = float(slope_mean + z999 * slope_std)
    else:
        slo_lo = slo_hi = slope_mean = slope_std = float("nan")
    return y_lo, y_hi, slo_lo, slo_hi, slope_mean, slope_std


def parse_model_name(run_name: str) -> dict:
    """Extract attributes from a run name.

    Supports formats like:
      - marin-<data>-<flops>C-<width>W-<depth>D-<tokens>T
      - isoflop-<flops>-d<width>-L<depth>-B<batch>-<steps>_...

    Returns keys: width, depth, sequence_length, flops, tokens, data,
    and when available: batch_size, steps.
    """
    import re

    s = str(run_name)

    width = depth = None
    batch_size = steps = None
    flops = tokens = None
    data = None
    sequence_length = 4096

    domain_gemstone = re.search(r"--([A-Za-z0-9_]+)-(\d+)x(\d+)_cooldown", s)
    if domain_gemstone:
        data = domain_gemstone.group(1).replace("_", "-")
        width = int(domain_gemstone.group(2))
        depth = int(domain_gemstone.group(3))
        sequence_length = 4096

        step_match = re.search(r"step_(\d+)_cooldown_(\d+)", s)
        cooldown_match = re.search(r"cooldown_(\d+)", s)
        # Prefer the final cooldown step count; fall back if missing
        if step_match:
            steps = int(step_match.group(2))
        elif cooldown_match:
            steps = int(cooldown_match.group(1))

        tokens = flops = None
        if steps:
            tokens_per_step = 2_000_000_000 / 477.0
            tokens = float(steps) * tokens_per_step
            try:
                flops_per_token = flops_per_token_gqa(width, depth, seq_len=sequence_length)
                flops = flops_per_token * tokens
            except Exception:
                flops = None
        out = {
            "width": width,
            "depth": depth,
            "sequence_length": sequence_length,
            "flops": flops,
            "tokens": tokens,
            "data": data,
        }
        if steps is not None:
            out["steps"] = steps
        return out

    if re.search(r"\bisoflop-", s, re.I):
        flop_match = re.search(r"isoflop-([0-9]+(?:\.\d+)?(?:e[+-]?\d+)?)(?=-|_)", s, re.I)
        if flop_match:
            flops = float(flop_match.group(1))
        m = re.search(r"\bd(\d+)\b", s, re.I)
        width = int(m.group(1)) if m else None
        m = re.search(r"\bL(\d+)\b", s)
        depth = int(m.group(1)) if m else None
        m = re.search(r"\bB(\d+)\b", s)
        batch_size = int(m.group(1)) if m else None
        m = re.search(r"-(\d+)_", s)
        steps = int(m.group(1)) if m else None
        m = re.search(r"^(?:[^-]+-){5}([^-]+(?:-[^-]+)*)-[0-9a-f]+-", s)
        data = m.group(1) if m else None
        if batch_size is not None and steps is not None:
            tokens = float(batch_size) * float(steps) * float(sequence_length)
    else:
        flop_match = re.search(r"marin-[a-z0-9]+-([0-9]+(?:\.\d+)?(?:e[+-]?\d+)?)C(?=-|_)", s, re.I)
        flops = float(flop_match.group(1)) if flop_match else None
        width_match = re.search(r"\b(\d+)W\b", s)
        width = int(width_match.group(1)) if width_match else None
        depth_match = re.search(r"\b(\d+)D\b", s)
        depth = int(depth_match.group(1)) if depth_match else None
        token_match = re.search(r"\b(\d+)T\b", s)
        tokens = float(token_match.group(1)) if token_match else None
        data_match = re.search(r"^marin-([A-Za-z0-9]+)-\d+e", s)
        data = str(data_match.group(1)) if data_match else None

    out = {
        "width": width,
        "depth": depth,
        "sequence_length": sequence_length,
        "flops": flops,
        "tokens": tokens,
        "data": data,
    }
    if batch_size is not None:
        out["batch_size"] = batch_size
    if steps is not None:
        out["steps"] = steps
    return out


def _robust_quad_logx(x: np.ndarray, y: np.ndarray):
    """Robust convex quadratic fit in log10(x).

    Enforces a U-shaped parabola by constraining the quadratic coefficient
    to be non-negative. Uses jaxopt if available; falls back to NumPy.

    Returns (a, b, c, mse) with a >= 0.
    """
    try:
        import jax.numpy as jnp  # type: ignore
        from jaxopt import ScipyMinimize  # type: ignore
    except ImportError:
        L = np.log10(np.asarray(x))
        if len(L) >= 3:
            a, b, c = np.polyfit(L, y, 2)
            if a < 0:
                a = 0.0
                b, c = np.polyfit(L, y, 1)
        else:
            b, c = np.polyfit(L, y, 1)
            a = 0.0
        pred = a * L**2 + b * L + c
        err = float(np.mean((np.asarray(y) - pred) ** 2))
        return float(a), float(b), float(c), err

    L = jnp.log10(jnp.asarray(x))
    y = jnp.asarray(y)
    delta = 1.0

    def huber(residual):
        abs_r = jnp.abs(residual)
        quad = 0.5 * residual**2
        linear = delta * (abs_r - 0.5 * delta)
        return jnp.where(abs_r <= delta, quad, linear)

    def objective(params):
        theta, b, c = params
        a = theta**2
        pred = a * L**2 + b * L + c
        residuals = y - pred
        return jnp.sum(huber(residuals))

    def mse(params):
        theta, b, c = params
        a = theta**2
        pred = a * L**2 + b * L + c
        residuals = y - pred
        return jnp.mean((residuals) ** 2)

    optimizer = ScipyMinimize(fun=objective, method="BFGS", value_and_grad=False)
    if len(L) >= 3:
        a0, b0, c0 = jnp.polyfit(L, y, 2)
        theta0 = jnp.sqrt(jnp.maximum(a0, 0.0))
        init = jnp.array([theta0, b0, c0])
    else:
        b0, c0 = jnp.polyfit(L, y, 1)
        init = jnp.array([0.0, b0, c0])
    result = optimizer.run(init_params=init)
    theta_hat, b_hat, c_hat = result.params
    a_hat = float((theta_hat**2))
    return float(a_hat), float(b_hat), float(c_hat), float(mse(result.params))


def iso_plot_from_df(
    df: pd.DataFrame,
    task: str,
    *,
    palette: Iterable[str] = PALETTE,
    markers: Iterable[str] = MARKERS,
    min_C: float = 2e18,
    err_max: float | None = None,
) -> go.Figure:
    """Create an ISO-FLOP style plot for a given task column.

    Expects columns: task, num_tokens, total_flops, data
    """
    if df is None or len(df) == 0 or task not in df.columns:
        fig = go.Figure()
        fig.update_layout(title=f"No data for {task}")
        enable_vertical_gridlines(fig)
        return fig
    _ensure_structural_columns(df, required=("num_tokens", "total_flops", "data"))

    buckets = sorted(df["total_flops"].dropna().unique())
    datasets = sorted(df["data"].dropna().unique())
    # Color by FLOPs bucket so each ISO-FLOPs curve has a distinct color
    cmap = {f: list(palette)[i % len(list(palette))] for i, f in enumerate(buckets)}
    # All points use 'x' markers per request; keep per-FLOPs colors
    mmap = {d: "x" for d in datasets}

    fig = go.Figure()

    minima_by_data = {d: [] for d in datasets}
    all_y_vals: list[float] = []
    flip = "truthfulqa_mc2/likelihood" in task

    # Ensure legend has one entry per FLOPs bucket only (not per dataset)
    seen_legend_flops: set[float] = set()

    flop_rank = 0

    for data in datasets:
        for C in buckets:
            sub = df[(df.total_flops == C) & (df.data == data)].sort_values("num_tokens")
            if float(C) < float(min_C) or len(sub) == 0:
                continue
            x_vals = sub["num_tokens"].to_numpy()
            y_vals = sub[task].to_numpy()
            if flip:
                y_vals = -1.0 * y_vals

            color = cmap[C]
            marker = mmap[data]

            show_leg = C not in seen_legend_flops
            legend_rank = flop_rank if show_leg else None
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers",
                    marker=dict(
                        symbol=marker,
                        color=color,
                        size=6,  # slightly larger for visibility as 'x'
                        opacity=0.7,
                        line=dict(width=1.2, color=color),
                    ),
                    # Legend shows FLOPs bucket only, one entry per C
                    name=f"{C:.2e} FLOPs",
                    legendgroup=f"flops-{C:.2e}",
                    showlegend=show_leg,
                    legendrank=legend_rank,
                    hovertemplate=(
                        "FLOPs=%{text:.2e}<br>tokens=%{x:.2e}<br>loss=%{y:.4f}<extra></extra>"
                    ),
                    text=[C] * len(sub),
                )
            )
            if show_leg:
                seen_legend_flops.add(C)
                flop_rank += 1
            all_y_vals.extend([float(v) for v in y_vals if np.isfinite(v)])
            # Quadratic fit + minima require at least two points in the bucket
            if len(sub) < 2:
                continue

            a, b, c, err = _robust_quad_logx(x_vals, y_vals)
            if err_max is not None and err > float(err_max):
                continue
            if a == 0 and b == 0:
                continue
            L_opt = -b / (2 * a) if a != 0 else np.log10(x_vals).mean()
            x_opt = float(10**L_opt)
            y_opt = float(a * L_opt**2 + b * L_opt + c)
            minima_by_data[data].append((C, x_opt, y_opt))

            fig.add_trace(
                go.Scatter(
                    x=[x_opt],
                    y=[y_opt],
                    mode="markers",
                    marker=dict(
                        symbol="x",
                        size=12,
                        color="#000000",
                        opacity=0.7,
                        line=dict(width=2.0, color="#000000"),
                    ),
                    showlegend=False,
                    text=[C],
                    legendgroup=f"flops-{C:.2e}",
                    hovertemplate=(
                        "<b>N*</b><br>FLOPs=%{text:.2e}<br>tokens=%{x:.2e}<br>loss=%{y:.4f}<extra></extra>"
                    ),
                )
            )

            Ls = np.linspace(np.log10(x_vals.min()), np.log10(x_vals.max()), 200)
            xs = 10**Ls
            ys = a * Ls**2 + b * Ls + c
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(dash="dot", width=1.4, color=color),
                    legendgroup=f"flops-{C:.2e}",
                    name=f"fit {C:.2e}",
                    showlegend=False,
                )
            )

    # Add subtle vertical guide lines at each N* (as traces so they carry into subplots)
    nstar_xs = sorted({float(x_opt) for v in minima_by_data.values() for (_C, x_opt, _y_opt) in v})
    if nstar_xs:
        if all_y_vals:
            y_min = float(min(all_y_vals))
            y_max = float(max(all_y_vals))
        else:
            y_min, y_max = 0.0, 1.0
        pad = 0.02 * (y_max - y_min + 1e-9)
        y0 = y_min - pad
        y1 = y_max + pad
        for xv in nstar_xs:
            fig.add_trace(
                go.Scatter(
                    x=[xv, xv],
                    y=[y0, y1],
                    mode="lines",
                    line=dict(color="rgba(0,0,0,0.15)", width=1, dash="dot"),
                    hoverinfo="skip",
                    name="N* guide",
                    showlegend=False,
                )
            )

    fig.update_layout(
        template="plotly_white",
        xaxis_type="log",
        xaxis_title="Tokens",
        yaxis_title=f"{task} (\u2193 better)",
        title=f"ISO-FLOPs plot — {task}",
        width=1000,
        height=600,
        legend=_legend_top(font=dict(size=LEGEND_FONT_SIZE)),
    )
    enable_vertical_gridlines(fig)
    return fig


# simplified: removed plot_minima_overlay (unused)


def plot_loss_vs_accuracy_sigmoid(
    df: pd.DataFrame,
    *,
    loss_col: str,
    acc_regex: str = r"^lm_eval/mmlu_sl_verb_.*_5_shot/acc$",
    title: str = "Loss predicts Accuracy (sigmoid)",
    template: str | dict | None = None,
    supp_df: pd.DataFrame | None = None,
    extra_df: pd.DataFrame | None = None,
    extra_label: str = "Held-out",
    highlight_points: tuple[np.ndarray, np.ndarray] | None = None,
    highlight_name: str = "Compute-optimal",
    label_highlight_accuracy: bool = False,
    # label supplemental points (e.g., non-OLMo) with accuracy
    show_supp_points: bool = False,
    label_supp_points: bool = False,
    color_by_dataset: bool = False,
    dataset_order: list[str] | None = None,
    highlight_color: str | None = None,
    ci: float = 0.95,
    B: int = 300,
    seed: int = 0,
    top_axis_anchors: int | None = 5,
    L: float = 0.25,
    yrange: list[float] = [0.2, 1],
) -> go.Figure:
    """Plot loss (NLL-like) vs accuracy with a fitted sigmoid curve.

    - loss_col: column name for loss-like metric (e.g., choice_logprob; we will use -1*value)
    - acc_regex: regex to find accuracy columns; values across matches are averaged per row
    """
    fig = go.Figure()
    if df is None or len(df) == 0 or loss_col not in df.columns:
        fig.update_layout(title="No data for loss/accuracy", template=template or "plotly_white")
        enable_vertical_gridlines(fig)
        return fig

    import re as _re
    from scipy.optimize import curve_fit as _curve_fit

    # Collect accuracy columns
    acc_cols = [c for c in df.columns if _re.match(acc_regex, str(c))]
    if not acc_cols:
        # try common exact key for STEM
        fallback = "lm_eval/mmlu_sl_verb_stem_5_shot/acc"
        if fallback in df.columns:
            acc_cols = [fallback]
    if not acc_cols:
        fig.update_layout(title="No accuracy columns found", template=template or "plotly_white")
        enable_vertical_gridlines(fig)
        return fig

    # Build vectors
    def _extract_pair(_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # Accept either raw choice_logprob (negative) or already-converted loss (positive)
        series = pd.to_numeric(_df[loss_col], errors="coerce")
        s_valid = series.replace([np.inf, -np.inf], np.nan).dropna()
        if len(s_valid) and float(s_valid.mean()) < 0:
            # Looks like log-prob: invert to make a loss-like value
            nllv = (-1.0 * series).to_numpy()
        else:
            # Already loss-like (positive)
            nllv = series.to_numpy()
        accv = _df[acc_cols].astype(float).mean(axis=1).to_numpy()
        return nllv, accv

    nll, acc = _extract_pair(df)
    # Fit points: include supplemental (non-OLMo) if provided
    if supp_df is not None and not supp_df.empty and loss_col in supp_df.columns:
        # Use same acc columns if available in supp_df; else re-scan
        acc_cols_supp = [c for c in supp_df.columns if _re.match(acc_regex, str(c))]
        if acc_cols_supp:
            acc_cols = acc_cols_supp
        nll_s, acc_s = _extract_pair(supp_df)
        nll = np.concatenate([nll, nll_s])
        acc = np.concatenate([acc, acc_s])
    # Extra (held-out) points: plotted but excluded from fit
    nll_extra = np.array([])
    acc_extra = np.array([])
    if extra_df is not None and not extra_df.empty and loss_col in extra_df.columns:
        acc_cols_extra = [c for c in extra_df.columns if _re.match(acc_regex, str(c))]
        if acc_cols_extra:
            # keep original acc_cols for df/supp_df fit; use dedicated cols for extra plotting
            pass
        nll_e, acc_e = _extract_pair(extra_df)
        nll_extra = nll_e
        acc_extra = acc_e

    mask = np.isfinite(nll) & np.isfinite(acc)
    nll = nll[mask]
    acc = acc[mask]
    if len(nll) < 4:
        fig.update_layout(
            title="Insufficient points for sigmoid fit", template=template or "plotly_white"
        )
        enable_vertical_gridlines(fig)
        return fig

    # Sigmoid: high accuracy at low loss
    # Allow the upper asymptote to be <= 1 (fit), not forced to 1.
    def _sigmoid(x, k, x0, a):
        # Lower asymptote fixed at random‑guess rate (0.25 for 4‑way MMLU)
        # Upper asymptote "a" is fitted with bounds (<= 1) and we also cap for safety.
        y = L + (a - L) / (1.0 + np.exp(k * (x - x0)))
        return np.minimum(y, 1.0)

    # Fit with reasonable initial guesses
    x0_init = float(np.median(nll)) if np.isfinite(nll).any() else 0.0
    # Initialize upper asymptote near the observed max accuracy, but <= 1
    a_init = float(min(1.0, max(0.8, np.nanmax(acc)))) if acc.size else 0.95
    p0 = [5.0, x0_init, a_init]
    # Constrain k>=0 (monotone: lower loss -> higher acc) and upper asymptote <= 1
    params, _ = _curve_fit(
        _sigmoid,
        nll,
        acc,
        p0=p0,
        bounds=([0.0, -np.inf, 0.25], [np.inf, np.inf, 1.0]),
        maxfev=20000,
    )

    # Draw scatter and fitted curve (x=loss, y=accuracy)
    order = np.argsort(nll)
    nll_sorted = nll[order]
    acc_sorted = acc[order]
    # Extend fit across the union of fit-points and extra (held-out) points
    all_xmin = (
        float(min(nll_sorted.min(), nll_extra.min())) if nll_extra.size else float(nll_sorted.min())
    )
    all_xmax = (
        float(max(nll_sorted.max(), nll_extra.max())) if nll_extra.size else float(nll_sorted.max())
    )
    x_fit = np.linspace(all_xmin, all_xmax, 500)
    y_fit = _sigmoid(x_fit, *params)

    # Optionally compute bootstrap CI for the sigmoid
    compute_ci = bool(ci) and float(ci) > 0.0
    if compute_ci:
        lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
        rng = np.random.default_rng(seed)

        def _boot_once(idx):
            xb = nll[idx]
            yb = acc[idx]
            if len(xb) < 4 or np.var(xb) == 0:
                return None
            from scipy.optimize import curve_fit as _cf

            x0i = float(np.median(xb)) if np.isfinite(xb).any() else 0.0
            ai = float(min(1.0, max(0.8, np.nanmax(yb)))) if yb.size else 0.95
            p0i = [5.0, x0i, ai]
            pb, _ = _cf(
                _sigmoid,
                xb,
                yb,
                p0=p0i,
                bounds=([0.0, -np.inf, 0.25], [np.inf, np.inf, 1.0]),
                maxfev=10000,
            )
            return _sigmoid(x_fit, *pb)

        preds = []
        n = len(nll)
        for _ in range(int(max(50, B))):
            idx = rng.integers(0, n, n)
            yb = _boot_once(idx)
            if yb is not None:
                preds.append(yb)
            if len(preds) >= B:
                break
        if preds:
            pred = np.vstack(preds)
            y_lo = np.percentile(pred, lo_q, axis=0)
            y_hi = np.percentile(pred, hi_q, axis=0)
        else:
            # Fallback: use center fit, then widen slightly so the ribbon is visible
            y_lo = y_fit.copy()
            y_hi = y_fit.copy()
        # Ensure the CI band does not collapse entirely over the range
        band_span = float(np.nanmax(y_hi - y_lo)) if np.isfinite(y_hi - y_lo).any() else 0.0
        if not np.isfinite(band_span) or band_span < 1e-6:
            eps = 0.01  # 1% absolute accuracy band
            y_lo = np.clip(y_fit - 0.5 * eps, 0.0, 1.0)
            y_hi = np.clip(y_fit + 0.5 * eps, 0.0, 1.0)
    else:
        y_lo = None
        y_hi = None

    # Defer adding points until after CI so points aren't hidden by the ribbon.
    internal_points_spec = None
    dataset_points_specs = []
    external_points_spec = None
    legendrank_compute_optimal = 100
    legendrank_suite = 200
    legendrank_supp = 300
    legendrank_external = 400
    if color_by_dataset and ("data" in df.columns):
        present = list(sorted(df["data"].dropna().unique()))
        if dataset_order is None:
            datasets = present
        else:
            used: set[str] = set()
            datasets: list[str] = []
            for key in dataset_order:
                key_l = str(key).lower()
                for d in present:
                    if d in used:
                        continue
                    if str(d).lower().startswith(key_l):
                        datasets.append(d)
                        used.add(d)
            for d in present:
                if d not in used:
                    datasets.append(d)
        cmap = build_dataset_color_map(datasets)
        dstyle = build_dataset_style_map(datasets)
        for d in datasets:
            sub = df[df["data"] == d]
            if sub.empty or loss_col not in sub.columns:
                continue
            xn, yn = _extract_pair(sub)
            msk = np.isfinite(xn) & np.isfinite(yn)
            if not msk.any():
                continue
            dataset_points_specs.append(
                dict(
                    x=xn[msk],
                    y=yn[msk],
                    marker=dict(
                        color=cmap[d],
                        symbol=dstyle[d]["marker"],
                        size=8,
                        opacity=0.7,
                        line=dict(width=1.2, color=cmap[d]),
                    ),
                    name=display_dataset_name(d),
                )
            )
    else:
        internal_points_spec = dict(
            x=nll_sorted,
            y=acc_sorted,
            marker=dict(
                color=ORANGE,
                size=6,
                opacity=0.7,
                line=dict(width=1.2, color=ORANGE),
            ),
            name="Scaling Law Suite",
            legendgroup="runs",
            legendrank=legendrank_suite,
            showlegend=True,
        )
    if nll_extra.size and acc_extra.size:
        msk_e = np.isfinite(nll_extra) & np.isfinite(acc_extra)
        if msk_e.any():
            xe = nll_extra[msk_e]
            ye = acc_extra[msk_e]
            external_points_spec = dict(
                x=xe,
                y=ye,
                marker=dict(
                    color="#1877F2",
                    size=8,
                    symbol="circle",
                    opacity=0.7,
                    line=dict(width=1.2, color="#1877F2"),
                ),
                name=extra_label,
                legendgroup="external",
                legendrank=legendrank_external,
                showlegend=True,
            )
    # CI ribbon (single legend item) — only when enabled
    if compute_ci and y_lo is not None and y_hi is not None:
        fig.add_trace(
            go.Scatter(
                x=x_fit,
                y=y_hi,
                mode="lines",
                line=dict(width=0),
                showlegend=True,
                name=f"{int(ci * 100)}% CI",
                legendgroup="fit",
                legendrank=20,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_fit,
                y=y_lo,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=_rgba(ORANGE, RIBBON_FILL_ALPHA),
                showlegend=False,
                hoverinfo="skip",
                legendgroup="fit",
            )
        )
    # Central fit line (draw before points so points overlay it)
    if compute_ci and y_lo is not None and y_hi is not None:
        fig.add_trace(
            go.Scatter(
                x=x_fit,
                y=y_fit,
                mode="lines",
                line=dict(color=ORANGE, width=3.2, dash="dash"),
                name="Sigmoid fit",
                legendgroup="fit",
                legendrank=10,
                showlegend=False,
                customdata=np.vstack([y_lo, y_hi]).T,
                hovertemplate=(
                    "Loss=%{x:.3f}<br>Pred acc=%{y:.3f}<br>CI%{customdata[0]:.3f}–%{customdata[1]:.3f}<extra></extra>"
                ),
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_fit,
                y=y_fit,
                mode="lines",
                line=dict(color=ORANGE, width=3.2, dash="dash"),
                name="Sigmoid fit",
                legendgroup="fit",
                legendrank=10,
                showlegend=False,
                hovertemplate=("Loss=%{x:.3f}<br>Pred acc=%{y:.3f}<extra></extra>"),
            )
        )

    # Add points after the line so they appear in front
    if external_points_spec is not None:
        fig.add_trace(
            go.Scatter(
                x=external_points_spec["x"],
                y=external_points_spec["y"],
                mode="markers",
                marker=external_points_spec["marker"],
                name=external_points_spec["name"],
                legendgroup=external_points_spec.get("legendgroup", None),
                legendrank=external_points_spec.get("legendrank", None),
                showlegend=external_points_spec.get("showlegend", True),
                hovertemplate="Loss=%{x:.3f}<br>Acc=%{y:.3f}<extra></extra>",
            )
        )
    if color_by_dataset and dataset_points_specs:
        for spec in dataset_points_specs:
            fig.add_trace(
                go.Scatter(
                    x=spec["x"],
                    y=spec["y"],
                    mode="markers",
                    marker=spec["marker"],
                    name=spec["name"],
                    hovertemplate="Loss=%{x:.3f}<br>Acc=%{y:.3f}<extra></extra>",
                )
            )
    elif internal_points_spec is not None:
        fig.add_trace(
            go.Scatter(
                x=internal_points_spec["x"],
                y=internal_points_spec["y"],
                mode="markers",
                marker=internal_points_spec["marker"],
                name=internal_points_spec["name"],
                legendgroup=internal_points_spec.get("legendgroup", None),
                legendrank=internal_points_spec.get("legendrank", None),
                showlegend=internal_points_spec.get("showlegend", True),
                hovertemplate="Loss=%{x:.3f}<br>Acc=%{y:.3f}<extra></extra>",
            )
        )

    # Optional: add supplemental points with accuracy labels
    if (
        show_supp_points
        and (supp_df is not None)
        and not supp_df.empty
        and (loss_col in supp_df.columns)
    ):
        xn_s, yn_s = _extract_pair(supp_df)
        msk_s = np.isfinite(xn_s) & np.isfinite(yn_s)
        if msk_s.any():
            xs = xn_s[msk_s]
            ys = yn_s[msk_s]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+text",
                    marker=dict(
                        symbol="diamond",
                        size=12,
                        color=ORANGE,
                        opacity=0.7,
                        line=dict(width=1.2, color=ORANGE),
                    ),
                    name="Our 8B Model",
                    legendgroup="supp",
                    text=[f"{y * 100:.1f}%" for y in ys],
                    textposition="middle right",
                    textfont_color=ORANGE,
                    legendrank=legendrank_supp,
                    showlegend=True,
                    hovertemplate="8B Internal Run<br>Loss=%{x:.3f}<br>Acc=%{y:.3f}<extra></extra>",
                )
            )

    # Inline callouts along the curve (predicted accuracies at selected losses)
    if top_axis_anchors and isinstance(top_axis_anchors, int) and top_axis_anchors >= 3:
        xa = np.linspace(float(all_xmin), float(all_xmax), int(top_axis_anchors))
        ya = _sigmoid(xa, *params)
        texts = [f"{100 * y:.0f}%" for y in ya]
        fig.add_trace(
            go.Scatter(
                x=xa,
                y=ya,
                mode="markers+text",
                marker=dict(
                    symbol="circle-open",
                    size=7,
                    color=ORANGE,
                    opacity=0.7,
                    line=dict(width=1.2, color=ORANGE),
                ),
                text=texts,
                textposition="top center",
                textfont=dict(size=11, color=ORANGE),
                name="Pred acc (anchors)",
                legendgroup="fit",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Highlight compute-optimal points if provided
    if highlight_points is not None:
        hx, hy = highlight_points
        hx = np.asarray(hx)
        hy = np.asarray(hy)
        msk_h = np.isfinite(hx) & np.isfinite(hy)
        if msk_h.any():
            trace_kwargs = dict(
                x=hx[msk_h],
                y=hy[msk_h],
                mode=("markers+text" if label_highlight_accuracy else "markers"),
                marker=dict(
                    symbol="x",
                    size=12,
                    color=(highlight_color or "#000000"),
                    opacity=0.7,
                    line=dict(width=2.0, color=highlight_color or "#000000"),
                ),
                name=highlight_name,
                legendgroup="n_star",
                legendrank=legendrank_compute_optimal,
                showlegend=True,
                hovertemplate="N*<br>Loss=%{x:.3f}<br>Acc=%{y:.3f}<extra></extra>",
            )
            if label_highlight_accuracy:
                ytxt = [f"{100 * yy:.1f}%" for yy in hy[msk_h]]
                trace_kwargs.update(
                    text=ytxt,
                    textposition="top center",
                    textfont=dict(size=11, color=(highlight_color or "#000000")),
                )
            fig.add_trace(go.Scatter(**trace_kwargs))

    # If we still have no points, add a placeholder annotation
    if len(nll_sorted) == 0:
        fig.add_annotation(
            text="No accuracy columns found",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )

    fig.update_layout(
        template=template or "plotly_white",
        xaxis_title="Loss (− choice log‑prob)",
        yaxis_title="Accuracy (%)",
        yaxis=dict(range=yrange, tickformat=".0%"),
        xaxis=dict(autorange="reversed"),
        title=title,
        height=520,
        legend=_legend_top(traceorder="grouped", font=dict(size=LEGEND_FONT_SIZE)),
    )
    enable_vertical_gridlines(fig)

    # Note: When this figure is embedded into a subplot grid, layout-level axes/annotations
    # are not copied. Inline callouts above satisfy the secondary cue requirement.
    return fig


# simplified: removed plot_loss_vs_accuracy_sigmoid_by_domain (unused)


def bucket_minima(
    df: pd.DataFrame,
    task: str,
    *,
    minC: float = 0.0,
    reference_task: str = "eval/ICE/USA/bpb",
    nemo_mix: str = "nemo-wider-depth-adapt",
    same_all: bool = False,
    relative: bool = True,
    lock_to_reference_N: bool = False,
) -> pd.DataFrame:
    """Compute per-(data, FLOPs) minima for a task, optionally matching a reference N.

    Returns a DataFrame with columns: data, total_flops, num_tokens, metric_value
    where metric_value is either -task (if task is flipped) or relative improvement vs reference_task.
    """
    if df is None or len(df) == 0 or task not in df.columns or reference_task not in df.columns:
        return pd.DataFrame()
    _ensure_structural_columns(df, required=("data", "total_flops", "num_tokens"))

    flip = "choice_prob_norm" in task
    y = -df[task] if flip else df[task]
    df_f = df[df["total_flops"] >= float(minC)].copy()

    nemo_target_N: dict[float, float] = {}
    if same_all:
        df_nemo = df_f[df_f["data"] == nemo_mix]
        for C, sub in df_nemo.groupby("total_flops", dropna=False):
            if sub.empty:
                continue
            row = sub.loc[y[sub.index].idxmin()]
            nemo_target_N[float(C)] = float(row["num_tokens"])

    ref_target_N: dict[tuple[str, float], float] = {}
    if lock_to_reference_N and reference_task in df_f.columns:
        yref = (
            -df_f[reference_task]
            if ("truthfulqa_mc2/likelihood" in reference_task)
            else df_f[reference_task]
        )
        for (d, C), sub in df_f.groupby(["data", "total_flops"], dropna=False):
            if sub.empty:
                continue
            rowr = sub.loc[yref[sub.index].idxmin()]
            ref_target_N[(str(d), float(C))] = float(rowr["num_tokens"])

    rows = []
    for (d, C), sub in df_f.groupby(["data", "total_flops"], dropna=False):
        if sub.empty:
            continue
        if same_all and float(C) in nemo_target_N:
            N_target = nemo_target_N[float(C)]
            if (sub["num_tokens"] == N_target).any():
                row = sub.loc[sub["num_tokens"] == N_target].iloc[0]
            else:
                idx = (sub["num_tokens"] - N_target).abs().idxmin()
                row = sub.loc[idx]
        elif lock_to_reference_N and (str(d), float(C)) in ref_target_N:
            N_target = ref_target_N[(str(d), float(C))]
            if (sub["num_tokens"] == N_target).any():
                row = sub.loc[sub["num_tokens"] == N_target].iloc[0]
            else:
                idx = (sub["num_tokens"] - N_target).abs().idxmin()
                row = sub.loc[idx]
        else:
            row = sub.loc[y[sub.index].idxmin()]

        if relative:
            if (
                lock_to_reference_N
                and (str(d), float(C)) in ref_target_N
                and reference_task in sub.columns
            ):
                N_target = ref_target_N[(str(d), float(C))]
                subref = sub
                if (subref["num_tokens"] == N_target).any():
                    rowref = subref.loc[subref["num_tokens"] == N_target].iloc[0]
                else:
                    idxr = (subref["num_tokens"] - N_target).abs().idxmin()
                    rowref = subref.loc[idxr]
                ref_val = float(rowref[reference_task])
            else:
                ref_val = float(row[reference_task])

            ref_val = -ref_val if flip else ref_val
            task_val = -float(row[task]) if flip else float(row[task])
            value = ((task_val / ref_val) - 1) if flip else ((task_val / ref_val) - 1) * -1
        else:
            value = -row[task] if flip else row[task]
        rows.append(
            {
                "data": d,
                "total_flops": float(C),
                "num_tokens": float(row["num_tokens"]),
                "metric_value": float(value),
            }
        )

    return pd.DataFrame(rows).sort_values(["data", "total_flops"]) if rows else pd.DataFrame()


def _country_from_task(task: str) -> str:
    """Extract country from a task name like 'eval/ICE/India/bpb'."""
    parts = str(task).split("/")
    if len(parts) >= 3 and parts[1] == "ICE":
        return parts[2]
    return str(task)


def bucket_minima_multi(
    df: pd.DataFrame,
    tasks: list[str],
    *,
    minC: float = 0.0,
    reference_task: str = "eval/ICE/USA/bpb",
    nemo_mix: str = "nemo-wider-depth-adapt",
    same_all: bool = False,
    relative: bool = True,
    lock_to_reference_N: bool = False,
) -> pd.DataFrame:
    """Compute per-(data, FLOPs) minima for multiple tasks.

    Returns columns: data, total_flops, num_tokens, metric_value, country, task
    """
    frames: list[pd.DataFrame] = []
    for task in tasks:
        m = bucket_minima(
            df,
            task,
            minC=minC,
            reference_task=reference_task,
            nemo_mix=nemo_mix,
            same_all=same_all,
            relative=relative,
            lock_to_reference_N=lock_to_reference_N,
        )
        if m is None or len(m) == 0:
            continue
        country = _country_from_task(task)
        m = m.copy()
        m["country"] = country
        m["task"] = task
        frames.append(m)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_minima_by_dataset_facets(
    minima_df: pd.DataFrame,
    *,
    title: str = "Compute-Optimal Scaling across Countries",
    height_per_facet: int = 420,
    ci: float = 0.95,
    seed: int = 0,
    y_title: str = "Performance at N* (rel. to USA)",
    B: int = 600,
    return_slopes: bool = False,
    log_y: bool = False,
    slope_label: str | None = None,
    baseline_label: str | None = None,
) -> go.Figure | tuple[go.Figure, pd.DataFrame]:
    """Plot compute-optimal points for multiple countries, faceted by dataset.

    - Columns expected: data, total_flops, metric_value, country
    - Colors represent countries; each dataset is a separate subplot.
    - Includes a linear fit vs log10(C) with a bootstrap prediction interval.
    """

    if minima_df is None or len(minima_df) == 0:
        fig = go.Figure()
        fig.update_layout(title="No minima to display")
        enable_vertical_gridlines(fig)
        return fig

    datasets = sorted(minima_df["data"].dropna().unique())
    countries = (
        sorted(minima_df["country"].dropna().unique()) if "country" in minima_df.columns else [""]
    )
    if baseline_label and baseline_label in countries:
        countries = [baseline_label] + [c for c in countries if c != baseline_label]

    priority = [baseline_label] if baseline_label and baseline_label in countries else None
    color_map = build_country_color_map(countries, priority=priority)

    cols = max(1, len(datasets))
    fig = make_subplots(
        rows=1,
        cols=cols,
        subplot_titles=[display_dataset_name(d) for d in datasets],
    )

    lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    rng = np.random.default_rng(seed)
    fits: list[dict] = []

    for j, d in enumerate(datasets, start=1):
        sub = minima_df[minima_df["data"] == d]
        for ctry in countries:
            g = sub[sub["country"] == ctry]
            if len(g) < 2:
                continue
            C = g["total_flops"].to_numpy()
            perf_raw = g["metric_value"].to_numpy()
            x = np.log10(C)
            # Optionally fit in log-y space for log-log depiction
            if log_y:
                perf_clipped = np.clip(perf_raw, 1e-12, np.inf)
                y_for_fit = np.log10(perf_clipped)
            else:
                y_for_fit = perf_raw

            b1, b0 = np.polyfit(x, y_for_fit, 1)
            x_fit = np.linspace(float(x.min()) - 0.05, float(x.max()) + 0.05, 200)
            C_fit = 10**x_fit
            y_fit_line = b1 * x_fit + b0
            # Map fit back to original scale for plotting
            if log_y:
                y_fit = 10**y_fit_line
            else:
                y_fit = y_fit_line

            col = color_map[ctry]

            fig.add_trace(
                go.Scatter(
                    x=C,
                    y=perf_raw,
                    mode="markers",
                    name=ctry,
                    marker=dict(
                        color="#000000",
                        symbol="x",
                        size=12,
                        opacity=0.7,
                        line=dict(width=2.0, color="#000000"),
                    ),
                    legendgroup=ctry,
                ),
                row=1,
                col=j,
            )
            fig.add_trace(
                go.Scatter(
                    x=C_fit,
                    y=y_fit,
                    mode="lines",
                    line=dict(color="#000000", dash="dash"),
                    showlegend=False,
                    legendgroup=ctry,
                ),
                row=1,
                col=j,
            )

            # Optional faint guide line to illustrate slope near the middle of the range
            xm = float(np.median(x))
            ym_line = float(b1 * xm + b0)
            ym = float(10**ym_line) if log_y else ym_line
            seg = 0.35 * (float(x_fit.max()) - float(x_fit.min()))
            xg = np.array([xm - seg / 2, xm + seg / 2], dtype=float)
            Cg = 10**xg
            yg_line = b1 * xg + b0
            yg = (10**yg_line) if log_y else yg_line
            fig.add_trace(
                go.Scatter(
                    x=Cg,
                    y=yg,
                    mode="lines",
                    line=dict(color=GREY, dash="dot", width=1.2),
                    opacity=0.7,
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup=ctry,
                ),
                row=1,
                col=j,
            )
            # Small slope annotation near the right end of the guide segment
            ax_idx = j  # row==1
            if slope_label:
                txt = f"slope ≈ −{slope_label} ≈ {abs(float(b1)):.3f}"
            else:
                txt = f"slope ≈ {float(b1):+.3f}"
            fig.add_annotation(
                x=10 ** xg[1],
                y=float(yg[-1]),
                xref=(f"x{ax_idx}" if ax_idx != 1 else "x"),
                yref=(f"y{ax_idx}" if ax_idx != 1 else "y"),
                text=txt,
                showarrow=False,
                font=dict(size=12, color=col),
                bgcolor="rgba(255,255,255,0.6)",
                bordercolor="rgba(0,0,0,0)",
                xanchor="left",
                yanchor="bottom",
                xshift=6,
                yshift=4,
            )

            # Bootstrap PI in the same space as the fit
            y_lo, y_hi = _bootstrap_pi_linear(
                x, y_for_fit, x_fit, B=B, lo_q=lo_q, hi_q=hi_q, rng=rng
            )
            if log_y:
                # Convert log-space intervals back to linear scale
                y_lo = 10**y_lo
                y_hi = 10**y_hi
            if np.isnan(y_lo).all():
                y_lo = y_fit
                y_hi = y_fit

            fig.add_trace(
                go.Scatter(
                    x=C_fit,
                    y=y_hi,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup=ctry,
                ),
                row=1,
                col=j,
            )
            fig.add_trace(
                go.Scatter(
                    x=C_fit,
                    y=y_lo,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor=_rgba("#000000", RIBBON_FILL_ALPHA),
                    showlegend=False,
                    hoverinfo="skip",
                    legendgroup=ctry,
                ),
                row=1,
                col=j,
            )

            fits.append(
                {
                    "data": d,
                    "country": ctry,
                    "slope_per_log10C": float(b1),
                    "intercept": float(b0),
                    "n_points": int(len(x)),
                    "C_min": float(C.min()),
                    "C_max": float(C.max()),
                }
            )

    fig.update_xaxes(
        type="log", title_font_size=AXIS_TITLE_FONT_SIZE, tickfont=dict(size=TICK_FONT_SIZE)
    )
    fig.update_yaxes(title_font_size=AXIS_TITLE_FONT_SIZE, tickfont=dict(size=TICK_FONT_SIZE))
    legend_entrywidth = min(0.3, 0.9 / max(len(countries), 1))

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Compute FLOPs (C)",
        yaxis_title=y_title,
        title=title,
        title_font_size=TITLE_FONT_SIZE,
        font=dict(size=TICK_FONT_SIZE),
        width=1600,
        height=max(400, height_per_facet),
        legend=_legend_top(
            font=dict(size=LEGEND_FONT_SIZE),
            entrywidthmode="fraction",
            entrywidth=legend_entrywidth,
        ),
    )
    enable_vertical_gridlines(fig)
    titles = {display_dataset_name(d) for d in datasets}
    for ann in fig.layout.annotations or []:
        if getattr(ann, "text", None) in titles:
            ann.update(y=1.2, yanchor="bottom", font=dict(size=SUBPLOT_TITLE_FONT_SIZE))
    if return_slopes:
        fits_df = pd.DataFrame(fits).sort_values(["data", "country"]) if fits else pd.DataFrame()
        return fig, fits_df
    return fig


def plot_minima_two_row_grid(
    minima_abs: pd.DataFrame,
    minima_rel: pd.DataFrame,
    *,
    dataset_order: list[str] | None = None,
    height: int = 650,
    template: str | dict | None = None,
    merged_corr_df: pd.DataFrame | None = None,
    corr_marker_color: str = "#53565A",
    corr_height: int = 380,
    vertical_spacing: float | None = None,
    legend_y: float | None = None,
    legend_top_margin: int | None = None,
    baseline_label: str | None = None,
) -> go.Figure:
    """Create a 2×N (or 3×N) grid with a single global legend.
    - Borderless legends/annotations with spacing to avoid overlaps.
    - Larger fonts via global constants.
    """

    def _wrap_items_to_html(names: Iterable[str], per_line: int = 6) -> str:
        items = [str(n) for n in names if pd.notna(n)]
        if not items:
            return ""
        lines, cur = [], []
        for it in items:
            cur.append(it)
            if len(cur) == per_line:
                lines.append(", ".join(cur))
                cur = []
        if cur:
            lines.append(", ".join(cur))
        return "<br>".join(lines)

    if minima_abs is None:
        minima_abs = pd.DataFrame()
    if minima_rel is None:
        minima_rel = pd.DataFrame()

    datasets = sorted(
        set(minima_abs.get("data", pd.Series(dtype=str)).dropna().unique()).union(
            set(minima_rel.get("data", pd.Series(dtype=str)).dropna().unique())
        )
    )
    if dataset_order:
        datasets = [d for d in dataset_order if d in datasets] + [
            d for d in datasets if d not in (dataset_order or [])
        ]
    countries = set(minima_abs.get("country", pd.Series(dtype=str)).dropna().unique()).union(
        set(minima_rel.get("country", pd.Series(dtype=str)).dropna().unique())
    )
    countries = sorted(countries)
    if baseline_label and baseline_label in countries:
        countries = [baseline_label] + [c for c in countries if c != baseline_label]
    priority = [baseline_label] if baseline_label and baseline_label in countries else None
    cmap = build_country_color_map(countries, priority=priority)
    dstyle = build_dataset_style_map(datasets)

    cols = max(1, len(datasets))
    n_rows = 3 if merged_corr_df is not None else 2
    vs = (
        float(vertical_spacing) if vertical_spacing is not None else (0.16 if n_rows == 2 else 0.14)
    )
    fig = make_subplots(
        rows=n_rows,
        cols=cols,
        subplot_titles=[display_dataset_name(d) for d in datasets],
        vertical_spacing=vs,
        horizontal_spacing=0.08,
    )

    x_all_vals = []
    for _df in (minima_abs, minima_rel):
        if _df is not None and len(_df) > 0 and "total_flops" in _df.columns:
            x_all_vals.extend(list(_df["total_flops"].astype(float).values))
    x_min = float(np.nanmin(x_all_vals)) if x_all_vals else None
    x_max_data = float(np.nanmax(x_all_vals)) if x_all_vals else None
    x_max = (
        max(x_max_data, float(FORECAST_MAX_C)) if x_max_data is not None else float(FORECAST_MAX_C)
    )
    x_domain = None
    if x_min and x_max:
        L0, L1 = np.log10(x_min), np.log10(x_max)
        pad = 0.05 * (L1 - L0 + 1e-9)
        x_domain = (10 ** (L0 - pad), 10 ** (L1 + pad))

    y_abs_min = y_abs_max = None
    y_rel_min = y_rel_max = None

    legend_shown_global: set[str] = set()
    # Collect relative-slope annotations per column (dataset) for row (b)
    relative_top_labels_by_col: dict[int, list[dict]] = {}

    # Helper: bootstrap CI for slope (used for ribbons; not for P-values)
    def _bootstrap_slope_ci(
        xlog: np.ndarray,
        y: np.ndarray,
        *,
        B: int = 400,
        rng=None,
        lo_q: float = 2.5,
        hi_q: float = 97.5,
    ):
        if rng is None:
            rng = np.random.default_rng(0)
        n = len(xlog)
        if n < 3:
            return np.nan, np.nan
        slopes = []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            xb = xlog[idx]
            yb = y[idx]
            if np.var(xb) == 0:
                continue
            b1b, _b0b = np.polyfit(xb, yb, 1)
            slopes.append(float(b1b))
        if not slopes:
            return np.nan, np.nan
        lo = float(np.percentile(slopes, lo_q))
        hi = float(np.percentile(slopes, hi_q))
        return lo, hi

    # Helper: two-sided P-value for H0: slope=0; prefers SciPy if available.
    def _slope_pvalue(xlog: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        try:
            from scipy import stats as _stats
        except ImportError:
            _stats = None
        x = np.asarray(xlog, dtype=float)
        yy = np.asarray(y, dtype=float)
        if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(yy).all() or np.var(x) == 0:
            # Fallback: return NaN p with OLS slope
            b1, _b0 = np.polyfit(x, yy, 1)
            return float("nan"), float(b1)
        # Prefer SciPy's linregress when available
        if _stats is not None:
            res = _stats.linregress(x, yy)
            return float(res.pvalue), float(res.slope)
        # Analytic t-test with normal fallback for CDF
        b1, b0 = np.polyfit(x, yy, 1)
        resid = yy - (b1 * x + b0)
        dof = max(len(x) - 2, 1)
        sigma2 = float(np.sum(resid**2) / dof)
        Sxx = float(np.sum((x - float(np.mean(x))) ** 2)) or 1.0
        se_b1 = float(np.sqrt(sigma2 / Sxx))
        if se_b1 == 0:
            return float("nan"), float(b1)
        t = float(abs(b1) / se_b1)
        # Try SciPy t CDF if available; otherwise use normal approximation
        if _stats is not None:
            p = 2.0 * (1.0 - _stats.t.cdf(t, dof))
        else:
            from math import erf, sqrt

            p = 2.0 * (1.0 - 0.5 * (1.0 + erf(t / (sqrt(2)))))
        return float(p), float(b1)

    def _add_row(df_row: pd.DataFrame, row: int):
        nonlocal y_abs_min, y_abs_max, y_rel_min, y_rel_max, legend_shown_global
        if df_row is None or len(df_row) == 0:
            return
        for j, d in enumerate(datasets, start=1):
            sub = df_row[df_row["data"] == d]
            if sub.empty:
                continue
            # No per-subplot label counting; labels will be placed globally at the top
            for ctry in countries:
                g = sub[sub["country"] == ctry]
                if len(g) < 2:
                    continue
                C = g["total_flops"].to_numpy()
                perf = g["metric_value"].to_numpy()
                xlog = np.log10(C)
                b1, b0 = np.polyfit(xlog, perf, 1)
                xf_lo = float(xlog.min()) - 0.05
                xf_hi = max(float(xlog.max()) + 0.05, float(np.log10(FORECAST_MAX_C)))
                x_fit = np.linspace(xf_lo, xf_hi, 400)
                C_fit = 10**x_fit
                y_fit = b1 * x_fit + b0

                col = cmap[ctry]
                mk = dstyle[d]["marker"]

                show_leg = ctry not in legend_shown_global
                fig.add_trace(
                    go.Scatter(
                        x=C,
                        y=perf,
                        mode="markers",
                        marker=dict(
                            color=col,
                            symbol=mk,
                            size=11,
                            opacity=0.7,
                            line=dict(width=1.2, color=col),
                        ),
                        name=ctry,
                        legendgroup=ctry,
                        showlegend=show_leg,
                    ),
                    row=row,
                    col=j,
                )
                if show_leg:
                    legend_shown_global.add(ctry)

                fig.add_trace(
                    go.Scatter(
                        x=C_fit,
                        y=y_fit,
                        mode="lines",
                        line=dict(color=col, dash="dash", width=2.8),
                        legendgroup=ctry,
                        showlegend=False,
                    ),
                    row=row,
                    col=j,
                )
                # Shared bootstrap for ribbons and slope significance (ties annotation to intervals)
                y_lo, y_hi, slo_lo, slo_hi, slo_mean, slo_std = _bootstrap_fit_linear(
                    xlog, perf, x_fit, B=600, lo_q=10, hi_q=90, rng=np.random.default_rng(0)
                )

                # (Defer label placement until after per-subplot bounds update below)
                if np.isnan(y_lo).all():
                    y_lo = y_fit
                    y_hi = y_fit
                yr_lo = (
                    float(np.nanmin(y_lo)) if np.isfinite(y_lo).any() else float(np.nanmin(y_fit))
                )
                yr_hi = (
                    float(np.nanmax(y_hi)) if np.isfinite(y_hi).any() else float(np.nanmax(y_fit))
                )
                # For relative row, queue a simple label for top-of-figure placement
                if row == 2:
                    # Decide trend using the same bootstrap slope bounds (99.9% criterion)
                    if np.isfinite(slo_lo) and np.isfinite(slo_hi):
                        if slo_lo > 0 and slo_hi > 0:
                            trend_txt = "Performance Converging"
                        elif slo_lo < 0 and slo_hi < 0:
                            trend_txt = "Performance Diverging"
                        else:
                            trend_txt = "No Clear Trend"
                    else:
                        trend_txt = "No Change in Disparity"

                    if np.isfinite(slo_lo) and np.isfinite(slo_hi):
                        ci_txt = f"{slo_lo:+.3f}, {slo_hi:+.3f}"
                    else:
                        ci_txt = "CI99.9%: —, —"

                    # Queue the label (simple text + color) for this dataset column
                    if ANNOTATE:
                        relative_top_labels_by_col.setdefault(j, []).append(
                            {"text": f"Slope CI: ({ci_txt})<br>{trend_txt}", "color": col}
                        )
                if row == 1:
                    y_abs_min = yr_lo if y_abs_min is None else min(y_abs_min, yr_lo)
                    y_abs_max = yr_hi if y_abs_max is None else max(y_abs_max, yr_hi)
                else:
                    y_rel_min = yr_lo if y_rel_min is None else min(y_rel_min, yr_lo)
                    y_rel_max = yr_hi if y_rel_max is None else max(y_rel_max, yr_hi)
                fig.add_trace(
                    go.Scatter(
                        x=C_fit,
                        y=y_hi,
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=ctry,
                    ),
                    row=row,
                    col=j,
                )
                fig.add_trace(
                    go.Scatter(
                        x=C_fit,
                        y=y_lo,
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=_rgba(col, RIBBON_FILL_ALPHA),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=ctry,
                    ),
                    row=row,
                    col=j,
                )

    _add_row(minima_abs, row=1)
    _add_row(minima_rel, row=2)

    for r in (1, 2):
        fig.update_xaxes(
            type="log",
            exponentformat="power",
            showexponent="all",
            dtick=1,
            showgrid=True,
            range=(np.log10(x_domain[0]), np.log10(x_domain[1])) if x_domain else None,
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            row=r,
        )

    def _pad(lo, hi):
        if ANNOTATE:
            pad = 0.16 * (hi - lo + 1e-9)
        else:
            pad = 0.02 * (hi - lo + 1e-9)
        return (lo - pad, hi + pad)

    if (
        (y_abs_min is not None)
        and (y_abs_max is not None)
        and np.isfinite([y_abs_min, y_abs_max]).all()
    ):
        print()
        # fig.update_yaxes(range=_pad(y_abs_min, y_abs_max), row=1)
    if (
        (y_rel_min is not None)
        and (y_rel_max is not None)
        and np.isfinite([y_rel_min, y_rel_max]).all()
    ):
        lo2, hi2 = _pad(y_rel_min, y_rel_max)
        lo2 = min(lo2, 0.0)
        hi2 = max(hi2, 0.0)
        # fig.update_yaxes(range=_pad(lo2, hi2), row=2)
        # Panel (b): show relative change as percentages
        fig.update_yaxes(tickformat=".0%", row=2)

    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)", griddash="dot", zeroline=False)
    fig.update_yaxes(zeroline=True, zerolinecolor="rgba(0,0,0,0.15)", row=2)

    legend_kwargs = dict(
        title=dict(
            text="Region of Corpus",
            font=dict(size=LEGEND_FONT_SIZE),
            side="top",
        ),
        font=dict(size=LEGEND_FONT_SIZE + 2),
        itemsizing="constant",
        itemwidth=80,
        traceorder="grouped",
        entrywidthmode="fraction",
    )
    if countries:
        legend_kwargs["entrywidth"] = min(0.3, 0.9 / max(len(countries), 1))
    if legend_y is not None:
        legend_kwargs["y"] = legend_y
    else:
        legend_kwargs["y"] = 1.12

    legend_layout = _legend_top(**legend_kwargs)
    top_margin = legend_top_margin
    if top_margin is None:
        target_y = float(legend_layout.get("y", 1.18) or 1.18)
        base = 210
        if target_y > 1.15:
            base += int((target_y - 1.15) * 300)
        top_margin = base

    fig.update_layout(
        template=template or "plotly_white",
        width=1600,
        height=height,
        showlegend=True,
        legend=legend_layout,
        font=dict(size=TICK_FONT_SIZE),
    )
    enable_vertical_gridlines(fig)

    # Add collected relative scaling annotations inside each subplot of row (b)
    if len(relative_top_labels_by_col) > 0:
        cols_lbl = 2
        x_slots = [0.25, 0.75]
        for j, labels in relative_top_labels_by_col.items():
            if not labels:
                continue
            n = len(labels)
            rows_lbl = int(np.ceil(n / cols_lbl))
            # Start near the top of the subplot domain and step down evenly
            y_start = 1.08
            # Even spacing within a band near the top of the subplot
            band_height = min(0.4, 0.15 * rows_lbl)
            y_step = band_height / max(rows_lbl, 1)
            ax_idx = (2 - 1) * cols + j
            for idx, lab in enumerate(labels):
                r_i = idx // cols_lbl
                c_i = idx % cols_lbl
                x = x_slots[c_i]
                y = y_start - r_i * y_step
                fig.add_annotation(
                    xref=(f"x{ax_idx} domain" if ax_idx > 1 else "x domain"),
                    yref=(f"y{ax_idx} domain" if ax_idx > 1 else "y domain"),
                    x=x,
                    y=y,
                    xanchor="center",
                    yanchor="middle",
                    text=str(lab.get("text", "")),
                    showarrow=False,
                    font=dict(color=str(lab.get("color", "#333")), size=12),
                    align="center",
                    bgcolor="rgba(255,255,255,0.5)",
                    bordercolor="rgba(0,0,0,0)",
                    borderwidth=0,
                )

    titles = {display_dataset_name(d) for d in datasets}
    for ann in fig.layout.annotations or []:
        if getattr(ann, "text", None) in titles:
            ann.update(y=1.03, yanchor="bottom", font=dict(size=SUBPLOT_TITLE_FONT_SIZE))

    fig.add_annotation(
        x=0.0,
        y=1.0,
        xref="paper",
        yref="y domain",
        text="(a) Traditional Scaling Law",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        yshift=26,
        font=dict(size=SUBPLOT_TITLE_FONT_SIZE),
    )
    ax_idx_row2 = (1 - 1) * cols + 1 + cols
    fig.add_annotation(
        x=0.0,
        y=1.0,
        xref="paper",
        yref=f"y{ax_idx_row2} domain" if ax_idx_row2 != 1 else "y domain",
        text="(b) Relative Scaling Laws",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        yshift=26,
        font=dict(size=SUBPLOT_TITLE_FONT_SIZE),
    )

    extra_countries_all: set[str] = set()
    # Track global x/y ranges for row (c) to enforce constant axes across columns
    rowc_x_min: float | None = None
    rowc_x_max: float | None = None
    rowc_y_min: float | None = None
    rowc_y_max: float | None = None
    if merged_corr_df is not None:
        row3_any = False
        try:
            from scipy import stats as _stats
        except ImportError:
            _stats = None

        df = merged_corr_df.copy()
        if "country" not in df.columns:
            # If countries are in the index, surface them
            df = df.reset_index().rename(columns={df.index.name or "index": "country"})

        # Normalize expected column names for correlation features
        # Accept either a log-scaled feature under 'correl_feat' or a natural-scale
        # feature under 'Internet Users'. If only a raw column exists, coerce.
        x_has_log = "correl_feat" in df.columns
        x_has_linear = "Internet Users" in df.columns
        if not x_has_log and not x_has_linear:
            # Try common alternates
            for alt in ["internet_users", "english_internet_users", "num_internet_users"]:
                if alt in df.columns:
                    df = df.rename(columns={alt: "Internet Users"})
                    x_has_linear = True
                    break
        # If we only have linear values, build log; if only log, build linear
        if x_has_linear and not x_has_log:
            with np.errstate(all="ignore"):
                df["Log Internet Users"] = np.log10(
                    pd.to_numeric(df["Internet Users"], errors="coerce")
                )
        elif x_has_log:
            # Prefer the provided 'correl_feat' as the log feature
            df["Log Internet Users"] = pd.to_numeric(df["correl_feat"], errors="coerce")
            with np.errstate(all="ignore"):
                df["Internet Users"] = np.power(10.0, df["Log Internet Users"])

        countries_main = set(countries)

        for j, d in enumerate(datasets, start=1):
            # Allow prefix matching on dataset names to tolerate variants like
            # "nemo-wider-depth-adapt" vs desired legend label "nemo".
            d_key = str(d).lower()
            sub = df[df["data"].astype(str).str.lower().str.startswith(d_key)].copy()
            if sub.empty:
                continue
            sub["Scaling Law Slope"] = pd.to_numeric(
                sub["slope_per_log10C"], errors="coerce"
            ).astype(float)
            # Ensure both log and linear X exist after normalization above
            sub["Log Internet Users"] = pd.to_numeric(
                sub.get("Log Internet Users"), errors="coerce"
            ).astype(float)
            sub["Internet Users"] = pd.to_numeric(
                sub.get("Internet Users"), errors="coerce"
            ).astype(float)
            sub = sub.replace([np.inf, -np.inf], np.nan)
            sub = sub.dropna(subset=["Scaling Law Slope", "Log Internet Users", "Internet Users"])
            sub = sub[sub["Internet Users"] > 0]
            if len(sub) == 0:
                continue

            # Update global ranges for row (c)
            x_vals_c = sub["Internet Users"].to_numpy(dtype=float)
            y_vals_c = sub["Scaling Law Slope"].to_numpy(dtype=float)
            if x_vals_c.size > 0:
                xmin_c = float(np.nanmin(x_vals_c))
                xmax_c = float(np.nanmax(x_vals_c))
                if np.isfinite([xmin_c, xmax_c]).all():
                    rowc_x_min = xmin_c if rowc_x_min is None else min(rowc_x_min, xmin_c)
                    rowc_x_max = xmax_c if rowc_x_max is None else max(rowc_x_max, xmax_c)
            if y_vals_c.size > 0:
                ymin_c = float(np.nanmin(y_vals_c))
                ymax_c = float(np.nanmax(y_vals_c))
                if np.isfinite([ymin_c, ymax_c]).all():
                    rowc_y_min = ymin_c if rowc_y_min is None else min(rowc_y_min, ymin_c)
                    rowc_y_max = ymax_c if rowc_y_max is None else max(rowc_y_max, ymax_c)

            if _stats is not None:
                r, p = _stats.pearsonr(sub["Scaling Law Slope"], sub["Log Internet Users"])
            else:
                x = sub["Log Internet Users"].to_numpy()
                y = sub["Scaling Law Slope"].to_numpy()
                if np.std(x) > 0 and np.std(y) > 0:
                    r = float(np.corrcoef(x, y)[0, 1])
                else:
                    r = np.nan
                p = np.nan

            xlog = sub["Log Internet Users"].to_numpy()
            y = sub["Scaling Law Slope"].to_numpy()
            # Effect size for row (c): regression slope beta of SL Slope vs log Internet Users
            b1_effect = np.nan
            if len(xlog) >= 2 and np.nanvar(xlog) > 0:
                b1, b0 = np.polyfit(xlog, y, 1)
                b1_effect = float(b1)
                xlog_fit = np.linspace(
                    float(np.nanmin(xlog)) - 0.05, float(np.nanmax(xlog)) + 0.05, 200
                )
                x_fit = 10.0**xlog_fit
                y_fit = b1 * xlog_fit + b0
            else:
                x_fit = np.array([])
                y_fit = np.array([])

            # Include fit line in global y-range if available
            if y_fit.size > 0:
                ymin_fit = float(np.nanmin(y_fit))
                ymax_fit = float(np.nanmax(y_fit))
                if np.isfinite([ymin_fit, ymax_fit]).all():
                    rowc_y_min = ymin_fit if rowc_y_min is None else min(rowc_y_min, ymin_fit)
                    rowc_y_max = ymax_fit if rowc_y_max is None else max(rowc_y_max, ymax_fit)

            for ctry in sorted(sub["country"].dropna().unique()):
                pts = sub[sub["country"] == ctry]
                if pts.empty:
                    continue
                is_extra = ctry not in countries_main
                if is_extra:
                    extra_countries_all.add(ctry)
                fig.add_trace(
                    go.Scatter(
                        x=pts["Internet Users"],
                        y=pts["Scaling Law Slope"],
                        mode="markers",
                        marker=dict(
                            symbol="circle",
                            size=12,
                            color=(cmap.get(ctry) if not is_extra else "#B0B3B8"),
                            opacity=0.7,
                            line=dict(
                                width=1.2,
                                color=(cmap.get(ctry) if not is_extra else "#B0B3B8"),
                            ),
                        ),
                        name=ctry,
                        legendgroup=ctry,
                        showlegend=False,
                        hovertemplate=(
                            "Country=%{text}<br>Internet Users=%{x:.3g}<br>Slope=%{y:.3f}<extra></extra>"
                        ),
                        text=pts["country"],
                    ),
                    row=3,
                    col=j,
                )
                row3_any = True

            if len(x_fit) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=x_fit,
                        y=y_fit,
                        mode="lines",
                        line=dict(color=corr_marker_color, dash="dash", width=2.5),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=3,
                    col=j,
                )
                row3_any = True

            # Build annotation text with Pearson R, one-sided P, and effect size beta
            base_txt = _format_corr_annotation_pearson(r, p)
            if np.isfinite(b1_effect):
                ann_txt = f"{base_txt}; β={b1_effect * 100:.2f}%"
            else:
                ann_txt = base_txt
            fig.add_annotation(
                xref=f"x{(2 * cols) + j} domain" if cols > 1 else "x domain",
                yref=f"y{(2 * cols) + j} domain" if cols > 1 else "y domain",
                x=0.5,
                y=1.05,
                xanchor="center",
                yanchor="top",
                text=ann_txt,
                showarrow=False,
                font=dict(size=16),
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0)",
                borderwidth=0,
            )

        # Compute constant axes ranges for row (c)
        x_range_rowc = None
        if rowc_x_min is not None and rowc_x_max is not None and rowc_x_min > 0:
            L0c = float(np.log10(rowc_x_min))
            L1c = float(np.log10(rowc_x_max))
            padc = 0.05 * (L1c - L0c + 1e-9)
            x_range_rowc = (L0c - padc, L1c + padc)

        y_range_rowc = None
        if (
            rowc_y_min is not None
            and rowc_y_max is not None
            and np.isfinite([rowc_y_min, rowc_y_max]).all()
        ):

            def _pad_vals(lo, hi):
                if ANNOTATE:
                    p = 0.16 * (hi - lo + 1e-9)
                else:
                    p = 0.02 * (hi - lo + 1e-9)
                return (lo, hi + p)

            lo3, hi3 = _pad_vals(float(rowc_y_min), float(rowc_y_max))
            lo3 = min(lo3, 0.0)
            hi3 = max(hi3, 0.0)
            y_range_rowc = (lo3, hi3)

        fig.update_xaxes(
            type="log",
            title_text="English-Speaking Internet Users",
            dtick=1,
            showgrid=True,
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            range=x_range_rowc,
            row=3,
        )
        fig.update_yaxes(
            title_text="Relative SL Slope",
            zeroline=True,
            zerolinecolor="rgba(0,0,0,0.15)",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.06)",
            griddash="dot",
            title_font_size=AXIS_TITLE_FONT_SIZE,
            tickfont=dict(size=TICK_FONT_SIZE),
            range=y_range_rowc,
            row=3,
        )
        # Panel (c): show slopes as percentages
        fig.update_yaxes(tickformat=".0%", row=3)
        ax_idx_row3 = 2 * cols + 1
        fig.add_annotation(
            x=0.0,
            y=1.0,
            xref="paper",
            yref=f"y{ax_idx_row3} domain" if ax_idx_row3 != 1 else "y domain",
            text="(c) Correlation between Relative Scaling slope and Approx. Global English use Online",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            yshift=32,
            font=dict(size=SUBPLOT_TITLE_FONT_SIZE),
        )

        if len(extra_countries_all) > 0:
            grey_wrapped = _wrap_items_to_html(sorted(extra_countries_all), per_line=6)
            fig.add_annotation(
                xref="paper",
                yref=f"y{ax_idx_row3} domain" if ax_idx_row3 != 1 else "y domain",
                x=0.5,
                y=-0.6,
                xanchor="center",
                yanchor="bottom",
                text=f"Other ICE Corpora ({grey_wrapped})",
                showarrow=False,
                font=dict(size=LEGEND_FONT_SIZE, color="#333"),
                align="center",
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
            )
            fig.add_shape(
                type="circle",
                xref="paper",
                yref=f"y{ax_idx_row3} domain" if ax_idx_row3 != 1 else "y domain",
                xanchor=0.2,
                yanchor=-0.54,
                x0=-5,
                x1=5,
                y0=-5,
                y1=5,
                xsizemode="pixel",
                ysizemode="pixel",
                fillcolor=_rgba("#B0B3B8", RIBBON_FILL_ALPHA),
                line_color="#B0B3B8",
            )
        fig.update_layout(height=height + corr_height)
        # If nothing was plotted in row (c), add a friendly placeholder annotation
        if not row3_any:
            ax_idx_row3 = 2 * cols + 1
            fig.add_annotation(
                x=0.5,
                y=0.5,
                xref="paper",
                yref=f"y{ax_idx_row3} domain" if ax_idx_row3 != 1 else "y domain",
                text="No correlation data available",
                showarrow=False,
                font=dict(size=14, color="#666"),
            )

    fig.update_layout(font=dict(size=TICK_FONT_SIZE), title_font_size=TITLE_FONT_SIZE)
    anns = list(fig.layout.annotations) if fig.layout.annotations else []
    for i in range(min(len(anns), cols)):
        ann = anns[i]
        ann.update(y=1.06, yanchor="bottom", font=dict(size=SUBPLOT_TITLE_FONT_SIZE))

    enable_vertical_gridlines(fig)
    return fig


def _ordered_with_priority(
    values: Sequence[str], priority: Sequence[str] | None = None
) -> list[str]:
    """Return ``values`` with ``priority`` items moved to the front in order."""

    vals = list(values)
    if not vals:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    if priority:
        for item in priority:
            if item in vals and item not in seen:
                ordered.append(item)
                seen.add(item)
    for item in vals:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def select_dominant_model_family(
    df: pd.DataFrame,
    *,
    min_count: int = 9,
    width_col: str = "width",
    depth_col: str = "depth",
) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Return runs for the most common (width, depth) pair.

    Returns ``(subset, (width, depth))``. If no pair reaches ``min_count``
    members, an empty frame and ``(nan, nan)`` are returned.
    """

    if width_col not in df.columns or depth_col not in df.columns:
        return df.iloc[0:0].copy(), (float("nan"), float("nan"))

    working = df.copy()
    _ensure_structural_columns(working, required=("data", "total_flops", "num_tokens"))
    working[width_col] = pd.to_numeric(working[width_col], errors="coerce")
    working[depth_col] = pd.to_numeric(working[depth_col], errors="coerce")
    subset = working.dropna(subset=[width_col, depth_col])
    if subset.empty:
        return subset, (float("nan"), float("nan"))

    counts = subset.groupby([width_col, depth_col]).size().sort_values(ascending=False)
    if counts.empty or int(counts.iloc[0]) < int(min_count):
        return subset.iloc[0:0].copy(), (float("nan"), float("nan"))

    best_width, best_depth = counts.index[0]
    mask = (subset[width_col] == float(best_width)) & (subset[depth_col] == float(best_depth))
    result = subset.loc[mask].copy()
    result = result.sort_values(["num_tokens", "total_flops", "data"])
    return result, (float(best_width), float(best_depth))


def relative_gap_long_frame(
    df: pd.DataFrame,
    *,
    countries: Sequence[str],
    metric_type: str = "bpb",
    baseline_country: str = "USA",
) -> pd.DataFrame:
    """Return tidy DataFrame of relative gaps vs. ``baseline_country``.

    Output columns include ``Run Name``, ``data``, ``total_flops``,
    ``num_tokens``, ``country``, ``relative_gap`` (fraction) and
    ``relative_gap_pct`` (percentage).
    """

    if df is None or df.empty:
        return pd.DataFrame(columns=["relative_gap", "relative_gap_pct"])

    baseline_task = f"eval/ICE/{baseline_country}/{metric_type}"
    task_cols = [f"eval/ICE/{country}/{metric_type}" for country in countries]
    missing = [col for col in [baseline_task, *task_cols] if col not in df.columns]
    if missing:
        return pd.DataFrame(columns=["relative_gap", "relative_gap_pct"])

    working = df.copy()
    _ensure_structural_columns(working, required=("data", "total_flops", "num_tokens"))
    working[baseline_task] = pd.to_numeric(working[baseline_task], errors="coerce")
    working = working.dropna(subset=[baseline_task])
    if working.empty:
        return working.iloc[0:0].copy()

    melt = working[
        [
            "Run Name",
            "data",
            "total_flops",
            "num_tokens",
            baseline_task,
            *task_cols,
        ]
    ].melt(
        id_vars=["Run Name", "data", "total_flops", "num_tokens", baseline_task],
        value_vars=task_cols,
        var_name="task",
        value_name="metric_value",
    )

    melt["metric_value"] = pd.to_numeric(melt["metric_value"], errors="coerce")
    melt = melt.dropna(subset=["metric_value"])
    if melt.empty:
        return melt

    baseline_vals = melt[baseline_task]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (baseline_vals - melt["metric_value"]) / baseline_vals
        excess = (melt["metric_value"] - baseline_vals) / baseline_vals
    melt["relative_gap"] = rel
    melt["excess_gap"] = excess
    melt = melt[np.isfinite(melt["relative_gap"]) & np.isfinite(melt["excess_gap"])]
    melt["relative_gap_pct"] = melt["relative_gap"] * 100.0
    melt["excess_gap_pct"] = melt["excess_gap"] * 100.0

    melt["country"] = melt["task"].str.split("/").str[2].str.replace("_", " ", regex=False)
    melt = melt.drop(columns=["task"])
    melt = melt.rename(columns={baseline_task: "baseline_metric"})
    melt["log_total_flops"] = np.log10(pd.to_numeric(melt["total_flops"], errors="coerce"))
    melt["log_num_tokens"] = np.log10(pd.to_numeric(melt["num_tokens"], errors="coerce"))
    return melt


def plot_relative_gap_dual_panels(
    param_df: pd.DataFrame | None,
    token_df: pd.DataFrame | None,
    *,
    countries: Sequence[str],
    template=None,
    y_col: str = "excess_gap",
    x_param_col: str = "model_params",
    x_token_col: str = "num_tokens",
    param_title: str = "Model Size scaling at fixed tokens",
    token_title: str = "Token scaling at fixed model size",
    y_label: str = "Relative BPB Reduction vs USA",
    legend_title: str = "Region",
) -> go.Figure:
    """Two-panel relative gap figure (compute vs tokens) using shared colors."""

    countries = [str(c) for c in countries if str(c)]
    # USA is reserved for baseline plots elsewhere; skip its color assignment here
    color_map = build_country_color_map(
        countries,
        priority=[
            c
            for c in (
                "USA",
                "Canada",
                "Nigeria",
                "Singapore",
                "Sri Lanka",
            )
            if c in countries
        ],
    )

    param_df = param_df.copy() if isinstance(param_df, pd.DataFrame) else pd.DataFrame()
    token_df = token_df.copy() if isinstance(token_df, pd.DataFrame) else pd.DataFrame()

    for df, x_col in ((param_df, x_param_col), (token_df, x_token_col)):
        if df.empty:
            continue
        df[y_col] = pd.to_numeric(df.get(y_col), errors="coerce")
        df[x_col] = pd.to_numeric(df.get(x_col), errors="coerce")
        df["country"] = df["country"].astype(str)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_yaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(param_title, token_title),
    )

    def _add_panel(df: pd.DataFrame, *, row: int, x_col: str, x_label: str, x_log: bool) -> None:
        if df is None or df.empty:
            fig.add_annotation(
                x=0.5,
                y=0.5,
                xref=f"x{row} domain" if row > 1 else "x domain",
                yref=f"y{row} domain" if row > 1 else "y domain",
                text="No data",
                showarrow=False,
                font=dict(color="#666", size=14),
            )
            fig.update_xaxes(title_text=x_label, row=row, col=1)
            return

        fig.add_hline(
            y=0.0,
            line=dict(color=GREY, dash="dash", width=1.2),
            row=row,
            col=1,
        )

        showlegend = True if row == 1 else False
        for idx, country in enumerate(countries):
            sub = df[df["country"] == country].sort_values(x_col)
            if sub.empty:
                continue
            color = color_map.get(country, PALETTE[idx % len(PALETTE)])
            x_vals = sub[x_col].to_numpy(dtype=float)
            log_x = np.log10(x_vals) if x_log else x_vals
            y_raw = sub[y_col].to_numpy(dtype=float)
            y_plot = -y_raw

            customdata = np.stack(
                [
                    np.full(len(sub), country, dtype=object),
                    x_vals,
                    y_raw,
                ],
                axis=-1,
            )

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_plot,
                    mode="markers",
                    marker=dict(
                        symbol="circle",
                        size=9,
                        color=color,
                        opacity=0.7,
                        line=dict(width=1.2, color=color),
                    ),
                    name=country,
                    legendgroup=country,
                    showlegend=showlegend,
                    hovertemplate=(
                        "Region=%{customdata[0]}<br>Scale=%{customdata[1]:.2e}<br>USA–Dialect=%{y:.2f}pp<extra></extra>"
                    ),
                    customdata=customdata,
                ),
                row=row,
                col=1,
            )

            if len(sub) >= 2 and np.isfinite(log_x).all() and np.isfinite(y_plot).all():
                b1, b0 = np.polyfit(log_x, y_plot, 1)
                x_fit = np.linspace(float(log_x.min()), float(log_x.max()), 200)
                if x_log:
                    x_vis = 10**x_fit
                else:
                    x_vis = x_fit
                y_fit = b1 * x_fit + b0
                fig.add_trace(
                    go.Scatter(
                        x=x_vis,
                        y=y_fit,
                        mode="lines",
                        line=dict(color=color, width=3, dash="dash"),
                        legendgroup=country,
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row,
                    col=1,
                )

        fig.update_xaxes(
            title_text=x_label,
            type="log" if x_log else "linear",
            row=row,
            col=1,
        )

    _add_panel(
        param_df,
        row=1,
        x_col=x_param_col,
        x_label="Approx. Parameters (P)",
        x_log=True,
    )
    _add_panel(
        token_df,
        row=2,
        x_col=x_token_col,
        x_label="Training Tokens (N)",
        x_log=True,
    )

    fig.update_yaxes(
        title_text=y_label,
        tickformat=".0%",
        zeroline=True,
        zerolinecolor="rgba(0,0,0,0.15)",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text=y_label,
        tickformat=".0%",
        zeroline=True,
        zerolinecolor="rgba(0,0,0,0.15)",
        row=2,
        col=1,
    )
    fig.update_annotations(font=dict(size=SUBPLOT_TITLE_FONT_SIZE + 2))

    legend_layout = _legend_top(title=dict(text=legend_title))
    fig.update_layout(
        template=template,
        legend=legend_layout,
        height=760,
        font=dict(size=TICK_FONT_SIZE),
    )

    enable_vertical_gridlines(fig)
    return fig
