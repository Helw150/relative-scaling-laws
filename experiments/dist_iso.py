import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full", app_title="ICE Experiment")


@app.cell
def _():
    from utils.theme import apply_plotly_theme
    return (apply_plotly_theme,)


@app.cell
def _():
    # Centralized WandB helpers
    from utils.data import get_runs, metric_options_from_first_run, build_final_df

    # Pull ICE eval runs
    runs = get_runs("marin-community/marin", r"marin.*DistRobust-ICE-logprobs$")
    supp_runs = get_runs(
        "marin-community/marin",
        r"^.*(OLMo|comma|Llama).*truthfulqa_mc2meme$",
    )

    # Derive metric options robustly; fall back to empty when offline/cache empty
    options = metric_options_from_first_run(runs, include_substrings=("likelihood", "choice_logprob", "bpb", "loss"))
    df = build_final_df(runs, options)
    return df, options, supp_runs


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    return np, pd


@app.cell
def _():
    # Already summarized via utils.data; keep dependency graph consistent
    return


@app.cell
def _(options, supp_runs):
    _data = []

    for _run in supp_runs:
        _name = _run.displayName
        _bpb_metrics = {}
        for _metric_name in options:
            _bpb_metric = _run.summary.get(_metric_name, None)
            _bpb_metrics[_metric_name] = _bpb_metric
        _data.append({"Run Name": _name, **_bpb_metrics})

    # Intentionally not returning a DataFrame here; only collecting supplemental run summaries.
    return


@app.cell
def _(df):
    # df already contains parsed fields via utils.data.add_parsed_columns
    width_df = df.copy()
    return (width_df,)


@app.cell
def _(apply_plotly_theme, mo, width_df):
    # Theme + pass through (derived columns are added in utils.data)
    final_df = width_df
    template = apply_plotly_theme(mo)
    return final_df, template


@app.cell
def _():
    # Centralize plotting helpers to avoid duplicate definitions across cells
    from utils.isoflops import (
        bucket_minima_multi,
        plot_relative_gap_dual_panels,
        plot_minima_by_dataset_facets,
        plot_minima_two_row_grid,
        relative_gap_long_frame,
        select_dominant_model_family,
    )
    import jax.numpy as jnp
    return (
        bucket_minima_multi,
        plot_minima_by_dataset_facets,
        plot_minima_two_row_grid,
        plot_relative_gap_dual_panels,
        relative_gap_long_frame,
        select_dominant_model_family,
    )


@app.cell
def _(bucket_minima_multi, final_df):
    metric_type = "bpb"

    # Absolute scaling laws (includes USA)
    countries_abs = ["USA", "Canada", "Nigeria", "Singapore", "Sri_Lanka"]
    tasks_abs = [f"eval/ICE/{c}/{metric_type}" for c in countries_abs]
    minima_abs = bucket_minima_multi(
        final_df,
        tasks_abs,
        minC=1e18,
        relative=False,
        reference_task=f"eval/ICE/USA/{metric_type}",
        lock_to_reference_N=True,
    )

    # Relative scaling laws (vs USA), exclude USA
    countries_rel = [country for country in countries_abs if "USA" not in country]
    tasks_rel = [f"eval/ICE/{c}/{metric_type}" for c in countries_rel]
    minima_rel = bucket_minima_multi(
        final_df,
        tasks_rel,
        minC=1e18,
        relative=True,
        reference_task=f"eval/ICE/USA/{metric_type}",
        lock_to_reference_N=True,
    )

    # Consistent colors for countries across all figures
    # Normalize country labels so variants like "Hong_Kong" and "HongKong" map to the same key
    import re

    def _norm_country(s: str) -> str:
        s = str(s).replace("_", " ")
        # Insert a space between camelcase boundaries, e.g., "HongKong" -> "Hong Kong"
        s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
        return s.strip()

    # Apply normalization to minima frames so plotting functions share consistent labels
    if "country" in getattr(minima_abs, "columns", []):
        minima_abs["country"] = minima_abs["country"].map(_norm_country)
    if "country" in getattr(minima_rel, "columns", []):
        minima_rel["country"] = minima_rel["country"].map(_norm_country)

    # Skipping color map derivation here; handled during figure composition if needed.
    # Color map can be derived later when composing figures; skip here.

    # Create unified figure: rows (a) absolute, (b) relative, (c) correlation
    # Create unified figure: rows (a) absolute, (b) relative, (c) correlation
    # (Figure is composed later; no need to create an intermediate grid here.)
    return countries_rel, metric_type, minima_abs, minima_rel


@app.cell
def _():
    # External correlation data moved to utils; optional and resilient
    from utils.external_data import (
        load_owid_internet_share,
        load_owid_population,
        load_wikipedia_english_speakers_table,
    )
    year = 2000
    df_internet = load_owid_internet_share()
    df_population = load_owid_population()
    df_population = df_population[df_population.get("Year") == year]
    df_english = load_wikipedia_english_speakers_table()
    return df_english, df_internet, df_population, year


@app.cell
def _(countries_rel, final_df, metric_type, np, pd, relative_gap_long_frame):

    working_df = final_df.copy()
    working_df["target_tokens"] = pd.to_numeric(working_df.get("num_tokens"), errors="coerce")
    working_df = working_df[np.isfinite(working_df["target_tokens"])]
    target = 1e10  # 10B tokens target
    selected_rows = []
    for (data_name, flops_value), group in working_df.groupby(["data", "total_flops"], dropna=False):
        if group.empty:
            continue
        idx = (group["target_tokens"] - target).abs().idxmin()
        selected_rows.append(group.loc[idx])
    if selected_rows:
        token_fixed_df = pd.DataFrame(selected_rows)
    else:
        token_fixed_df = working_df.iloc[0:0]

    rel_param_slice = relative_gap_long_frame(
        token_fixed_df,
        countries=countries_rel,
        metric_type=metric_type,
        baseline_country="USA",
    )

    param_trends: dict[str, float] = {}
    if rel_param_slice is not None and not rel_param_slice.empty:
        param_summary = (
            rel_param_slice.groupby(["country", "total_flops"])  # average over datasets
            ["excess_gap_pct"]
            .mean()
            .reset_index()
            .sort_values("total_flops")
        )
        param_trends = {
            country_name: float(group["excess_gap_pct"].iloc[-1] - group["excess_gap_pct"].iloc[0])
            for country_name, group in param_summary.groupby("country")
            if len(group) >= 2
        }

    token_center_est = (
        float(token_fixed_df["target_tokens"].mean()) if not token_fixed_df.empty else float(target)
    )
    param_slice_meta = {
        "token_center": token_center_est,
        "token_window": float("nan"),
        "num_runs": int(len(token_fixed_df)),
        "trend": param_trends,
        "flops_min": float(token_fixed_df["total_flops"].min()) if not token_fixed_df.empty else float("nan"),
        "flops_max": float(token_fixed_df["total_flops"].max()) if not token_fixed_df.empty else float("nan"),
    }
    return param_slice_meta, rel_param_slice


@app.cell
def _(
    countries_rel,
    final_df,
    metric_type,
    relative_gap_long_frame,
    select_dominant_model_family,
):
    family_df, (family_width, family_depth) = select_dominant_model_family(
        final_df,
        min_count=12,
    )
    rel_token_slice = relative_gap_long_frame(
        family_df,
        countries=countries_rel,
        metric_type=metric_type,
        baseline_country="USA",
    )
    token_trends: dict[str, float] = {}
    if rel_token_slice is not None and not rel_token_slice.empty:
        token_summary = (
            rel_token_slice.groupby(["country", "num_tokens"])  # average over datasets
            ["excess_gap_pct"]
            .mean()
            .reset_index()
            .sort_values("num_tokens")
        )
        token_trends = {
            country_name: float(group["excess_gap_pct"].iloc[-1] - group["excess_gap_pct"].iloc[0])
            for country_name, group in token_summary.groupby("country")
            if len(group) >= 2
        }
    if family_df is not None and not family_df.empty:
        model_slice_meta = {
            "width": float(family_width),
            "depth": float(family_depth),
            "num_runs": int(len(family_df)),
            "trend": token_trends,
            "tokens_min": float(family_df["num_tokens"].min()),
            "tokens_max": float(family_df["num_tokens"].max()),
        }
    else:
        model_slice_meta = {
            "width": float(family_width),
            "depth": float(family_depth),
            "num_runs": 0,
            "trend": token_trends,
            "tokens_min": float("nan"),
            "tokens_max": float("nan"),
        }
    return model_slice_meta, rel_token_slice


@app.cell
def _(np, pd, rel_param_slice, rel_token_slice):
    def _filter_nemotron(df: pd.DataFrame | None) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        series = df.get("data")
        if series is None:
            return pd.DataFrame()
        mask = series.astype(str).str.lower().str.startswith("nemo")
        return df.loc[mask].copy()

    nemotron_param_slice = _filter_nemotron(rel_param_slice)
    if not nemotron_param_slice.empty:
        flops = pd.to_numeric(nemotron_param_slice.get("total_flops"), errors="coerce")
        tokens = pd.to_numeric(nemotron_param_slice.get("num_tokens"), errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            params = flops / (6.0 * tokens)
        nemotron_param_slice["model_params"] = params
        nemotron_param_slice = nemotron_param_slice[np.isfinite(nemotron_param_slice["model_params"])]

    nemotron_token_slice = _filter_nemotron(rel_token_slice)
    return nemotron_param_slice, nemotron_token_slice


@app.cell
def _(
    countries_rel,
    desired_titles,
    mo,
    model_slice_meta,
    nemotron_param_slice,
    nemotron_token_slice,
    param_slice_meta,
    pd,
    plot_relative_gap_dual_panels,
    template,
    txt,
):
    countries_display = [c.replace("_", " ") for c in countries_rel]
    # Insert USA as a dummy entry so the first active trace skips the baseline blue
    countries_for_colors = ["USA", *countries_display]
    fig_dialect_scaling = plot_relative_gap_dual_panels(
        nemotron_param_slice,
        nemotron_token_slice,
        countries=countries_for_colors,
        template=template,
    )

    fig_dialect_scaling.update_layout({"width": 600, "height": 1000})
    fig_dialect_scaling.update_layout(legend=dict(x=0.5, y=1.08, entrywidth=0.4))

    import math

    def _fmt_tokens(val: float) -> str:
        if not math.isfinite(val) or val <= 0:
            return "—"
        if val >= 1e12:
            return f"{val / 1e12:.1f}T"
        return f"{val / 1e9:.1f}B"

    def _fmt_params(val: float) -> str:
        if not math.isfinite(val) or val <= 0:
            return "—"
        if val >= 1e9:
            return f"{val / 1e9:.1f}B"
        if val >= 1e6:
            return f"{val / 1e6:.1f}M"
        return f"{val:.1f}"

    def _fmt_arch_dim(val: float) -> str:
        if not math.isfinite(val) or val <= 0:
            return "—"
        return f"{int(val):d}"

    token_center_label = _fmt_tokens(float(param_slice_meta.get("token_center", float("nan"))))
    arch_width_label = _fmt_arch_dim(float(model_slice_meta.get("width", float("nan"))))
    arch_depth_label = _fmt_arch_dim(float(model_slice_meta.get("depth", float("nan"))))
    tokens_min_label = _fmt_tokens(float(model_slice_meta.get("tokens_min", float("nan"))))
    tokens_max_label = _fmt_tokens(float(model_slice_meta.get("tokens_max", float("nan"))))

    if nemotron_param_slice is not None and not nemotron_param_slice.empty and "model_params" in nemotron_param_slice.columns:
        params_series = pd.to_numeric(nemotron_param_slice["model_params"], errors="coerce")
        params_min_label = _fmt_params(float(params_series.min()))
        params_max_label = _fmt_params(float(params_series.max()))
    else:
        params_min_label = params_max_label = "—"

    # Adjust subplot title annotations upward to reduce crowding with row labels
    _desired_titles = {"Model Size scaling at fixed tokens", "Token scaling at fixed model size"}
    for _ann in list(fig_dialect_scaling.layout.annotations or []):
        _txt = getattr(_ann, "text", "")
        # Wrap in bold tags if not already
        if not _txt.startswith("<b>") and _txt in _desired_titles:
            _ann.update(text=f"<b>{_txt}</b>")
        if txt in desired_titles:
            _ann.update(y=1.11)

    caption_lines = [
        "## Nemotron dialect scaling",
        f"- Model size spans {params_min_label} → {params_max_label} parameters around **{token_center_label}** tokens",
        f"- Fixed architecture uses width {arch_width_label} × depth {arch_depth_label} and scales over {tokens_min_label} → {tokens_max_label} tokens",
        "- Negative values indicate the dialect remains harder (higher bpb than USA).",
    ]
    caption = mo.md("\n".join(caption_lines))

    fig_dialect_scaling.update_layout({"legend_y":-0.18})

    nemotron_panel = mo.vstack([
        mo.ui.plotly(fig_dialect_scaling),
        caption,
    ])
    return fig_dialect_scaling, nemotron_panel


@app.cell
def _(nemotron_panel):
    nemotron_panel
    return


@app.cell
def _(
    bucket_minima_multi,
    df_english,
    df_internet,
    df_population,
    final_df,
    metric_type,
    minima_rel,
    np,
    pd,
    plot_minima_by_dataset_facets,
    year,
):
    # Build an approximate "English-speaking internet users" signal for the ICE era:
    # internet_share(%) * English-speaking population (absolute)
    internet = df_internet[df_internet["Year"] == year].copy()
    internet = internet.rename(columns={
        "Individuals using the Internet (% of population)": "Internet Share (%)",
    })
    english = df_english.copy()
    population = df_population.copy()
    # Join Internet share with English-speaking population and OWID population (fallback)
    df_combo = internet.set_index("Entity")
    # Attach English-speaking population when available
    if not english.empty:
        df_combo = df_combo.join(english.set_index("Entity"), how="left", rsuffix="_eng")
    # Attach total population for fallback
    if not df_population.empty:
        df_combo = df_combo.join(df_population.set_index("Entity")["Population"].rename("Total Population"), how="left")
    # Compute approximate counts with robust fallbacks
    try:
        share = df_combo["Internet Share (%)"].astype(float)
    except (KeyError, TypeError, ValueError):
        share = pd.to_numeric(df_combo.get("Individuals using the Internet (% of population)"), errors="coerce")
    eng_pop = pd.to_numeric(df_combo.get("Population"), errors="coerce")  # English-speaking pop (if present)
    tot_pop = pd.to_numeric(df_combo.get("Total Population"), errors="coerce")
    with np.errstate(all="ignore"):
        users_eng = (share / 100.0) * eng_pop
        users_tot = (share / 100.0) * tot_pop
        # Prefer English-speaking internet users; fallback to total internet users
        users = users_eng.where(users_eng.notna() & (users_eng > 0), users_tot)
        df_combo["Internet Users"] = users
        df_combo["correl_feat"] = np.log10(users)

    all_ice_tasks = [
        column
        for column in final_df.columns
        if "ICE" in column and "/" in column.split("ICE/")[1] and "USA" not in column and metric_type in column
    ]
    all_minima_rel = bucket_minima_multi(
        final_df,
        all_ice_tasks,
        minC=1e18,
        relative=True,
        reference_task=f"eval/ICE/USA/{metric_type}",
        lock_to_reference_N=True,
    )
    # Derive slopes; if broader set is empty, fall back to the subset used above
    if all_minima_rel is not None and len(all_minima_rel):
        _, slopes = plot_minima_by_dataset_facets(
            all_minima_rel,
            return_slopes=True,
            baseline_label="USA",
        )
    else:
        _, slopes = plot_minima_by_dataset_facets(
            minima_rel,
            return_slopes=True,
            baseline_label="USA",
        )
    # Keep country labels consistent with the color map: normalize underscores and camelcase
    import re as _re

    def _norm_country2(s: str) -> str:
        s = str(s).replace("_", " ")
        s = _re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
        return s.strip()

    slopes["country"] = slopes["country"].map(_norm_country2)

    # Merge on normalized country names; keep required columns for row (c)
    merged_data = df_combo.join(slopes.set_index("country"), how="inner")[
        ["slope_per_log10C", "correl_feat", "Internet Users", "data"]
    ]
    # Exclude geographies that are too small / outliers if desired
    merged_data = merged_data[
        ~merged_data.index.str.contains("Gibraltar")
    ]  # Gibraltar is too small a geography
    return (merged_data,)


@app.cell
def _(merged_data, minima_abs, minima_rel, plot_minima_two_row_grid, template):
    # Merge correlation row into the main 2×N grid to render all at once
    # Rebuild with correlation row included for consistent axes/legend
    # Build unified figure with correlation row included
    fig_all = plot_minima_two_row_grid(
        minima_abs=minima_abs,
        minima_rel=minima_rel,
        dataset_order=["comma", "dclm", "nemo"],
        height=720,
        template=template,
        merged_corr_df=merged_data,
        corr_marker_color="#53565A",
        corr_height=380,
        vertical_spacing=0.15,
        legend_y=1.10,
        baseline_label="USA",
    ).update_layout(autosize=True)

    # Explicit axis labels for panels (a) and (b)
    # X-axis labels (both rows a and b share the same x meaning)
    fig_all.update_xaxes(title_text="Compute FLOPs (C)", row=1)
    fig_all.update_xaxes(title_text="Compute FLOPs (C)", row=2)

    # Y-axis labels specific to each row
    fig_all.update_yaxes(title_text="Bits per byte", row=1)
    _ = fig_all.update_yaxes(title_text="Relative BPB Reduction vs USA", row=2)
    return (fig_all,)


@app.cell
def _(fig_all, mo):
    caption_text = (
        "## Figure: Relative scaling of written Global Englishes across CommonPile, DCLM Baseline, and Nemotron. "
        "(a) Traditional scaling laws for bits per byte (bpb) vs. compute. "
        "(b) Relative scaling laws as bpb differences from U.S. English (dashed line). "
        "(c) Correlation between relative scaling slopes and English-speaking internet users at the time "
        "the International Corpus of English was collected. "
        "Models improve across all varieties, but gains scale faster for countries with larger online "
        "English-speaking populations, indicating that not all disparities will diminish with scale."
    )

    desired_titles = {"CommonPile", "DCLM Baseline", "Nemotron"}
    for ann in list(fig_all.layout.annotations or []):
        txt = getattr(ann, "text", "")
        # Wrap in bold tags if not already
        if not txt.startswith("<b>") and txt in desired_titles:
            ann.update(text=f"<b>{txt}</b>")
        if txt in desired_titles:
            ann.update(y=1.07)
    _caption = mo.md(caption_text)
    fig_all.update_layout({"legend_y": -0.13})
    figure = mo.ui.plotly(fig_all)
    mo.vstack([figure, _caption])
    return desired_titles, txt


@app.cell
def _(fig_all, fig_dialect_scaling):
    # Save figure assets (PDF preferred for paper). Keep PNG for quick preview.
    from pathlib import Path
    from utils.export import save_plotly

    debug_base = Path("dist/dist_iso.debug")
    paper_base = Path("iclr2026/sections/social_group_generalization/dialect_generalization")

    if fig_all is not None:
        save_plotly(fig_all, debug_base, width=1600, height=1100, scale=2, formats=("pdf",))
        save_plotly(fig_all, paper_base, width=1600, height=1100, scale=2, formats=("pdf","svg"))
    if fig_dialect_scaling is not None:
        nemotron_base_debug = debug_base.with_name(debug_base.name + "_nemotron")
        nemotron_base_paper = paper_base.with_name(paper_base.name + "_nemotron")
        save_plotly(
            fig_dialect_scaling,
            nemotron_base_debug,
            width=600,
            height=1000,
            scale=2,
            formats=("pdf",),
        )
        save_plotly(
            fig_dialect_scaling,
            nemotron_base_paper,
            width=600,
            height=1000,
            scale=2,
            formats=("pdf",),
        )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
