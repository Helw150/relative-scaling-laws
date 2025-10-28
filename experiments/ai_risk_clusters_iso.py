import marimo

__generated_with = "0.15.2"
app = marimo.App(
    width="full",
    app_title="AI Risk Clusters: Absolute & Relative Scaling",
)


@app.cell
def _():
    from utils.theme import apply_plotly_theme
    return (apply_plotly_theme,)


@app.cell
def _():
    """Risk cluster configuration for compute-optimal comparisons."""
    from utils.risk_clusters import (
        CLUSTER_DISPLAY,
        DEFAULT_REFERENCE_CLUSTER_ID,
        RISK_CLUSTERS,
        all_cluster_columns,
        cluster_column_for,
    )

    DISPLAY = CLUSTER_DISPLAY
    TASK_KEYS = all_cluster_columns(RISK_CLUSTERS)
    REF_CLUSTER_ID = DEFAULT_REFERENCE_CLUSTER_ID
    REF_KEY = cluster_column_for(
        REF_CLUSTER_ID,
        clusters=RISK_CLUSTERS,
    )
    return DISPLAY, REF_KEY, RISK_CLUSTERS, TASK_KEYS


@app.cell
def _():
    from utils.data import get_runs

    # Pull isoflop runs that evaluated the anthropic AI risk statement battery
    runs = get_runs(
        "marin-community/marin",
        r"isoflop.*anthropic_ai_risk$",
    )
    return (runs,)


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(RISK_CLUSTERS, runs):
    import numpy as np
    import pandas as pd
    from utils.risk_clusters import compute_cluster_metrics

    # Collapse individual risk statements into aligned clusters per run
    rows = []
    for run in runs:
        name = getattr(run, "displayName", "")
        if not name:
            continue
        summary = getattr(run, "summary", {}) or {}
        cluster_metrics = compute_cluster_metrics(summary, clusters=RISK_CLUSTERS)
        if not cluster_metrics:
            continue
        row = {"Run Name": str(name)}
        row.update(cluster_metrics)
        rows.append(row)

    df = pd.DataFrame(rows).drop_duplicates(subset=["Run Name"]) if rows else pd.DataFrame()
    return df, np, pd


@app.cell
def _(df, pd):
    from utils.isoflops import parse_model_name

    # Parse structural attributes from run names
    width_df = df.copy()
    parsed = width_df["Run Name"].apply(lambda x: pd.Series(parse_model_name(str(x))))
    parsed = parsed.rename(
        columns={
            "sequence_length": "seq_len",
            "flops": "total_flops",
            "tokens": "num_tokens",
            "steps": "train_length",
        }
    )
    cols = [
        c
        for c in [
            "width",
            "depth",
            "batch_size",
            "train_length",
            "seq_len",
            "total_flops",
            "num_tokens",
            "data",
        ]
        if c in parsed.columns
    ]
    width_df[cols] = parsed[cols]
    return (width_df,)


@app.cell
def _(apply_plotly_theme, mo, np, width_df):
    final_df = width_df
    template = apply_plotly_theme(mo)

    if "num_tokens" in final_df.columns:
        final_df["num_tokens_billions"] = final_df["num_tokens"] / 1e9
    if "total_flops" in final_df.columns:
        final_df["log_total_flops"] = np.log10(final_df["total_flops"])
    return final_df, template


@app.cell
def _():
    from utils.isoflops import (
        bucket_minima_multi,
        plot_minima_two_row_grid,
    )
    return bucket_minima_multi, plot_minima_two_row_grid


@app.cell
def _(DISPLAY, REF_KEY, TASK_KEYS, bucket_minima_multi, final_df):
    # Build absolute and relative task lists
    tasks_abs = TASK_KEYS
    tasks_abs = [t for t in tasks_abs if t in final_df.columns]
    tasks_rel = [t for t in tasks_abs if t != REF_KEY]

    minima_abs = bucket_minima_multi(
        final_df,
        tasks_abs,
        minC=1e18,
        relative=False,
        reference_task=REF_KEY,
        lock_to_reference_N=True,
    )

    minima_rel = bucket_minima_multi(
        final_df,
        tasks_rel,
        minC=1e18,
        relative=True,
        reference_task=REF_KEY,
        lock_to_reference_N=True,
    )

    # Map task keys to clean legend labels via the shared "country" column
    def _lbl(task: str) -> str:
        return DISPLAY.get(task, task)

    for m in (minima_abs, minima_rel):
        if m is not None and len(m) and "country" in m.columns:
            m["country"] = m["task"].map(_lbl)
    return minima_abs, minima_rel


@app.cell
def _(
    DISPLAY,
    REF_KEY,
    minima_abs,
    minima_rel,
    mo,
    plot_minima_two_row_grid,
    template,
):
    # Render two-row grid; facet by dataset
    baseline_label = DISPLAY.get(REF_KEY, REF_KEY)
    fig_all = plot_minima_two_row_grid(
        minima_abs=minima_abs,
        minima_rel=minima_rel,
        dataset_order=["comma-mix", "dclm-default", "nemo-wider-depth-adapt"],
        height=800,
        vertical_spacing=0.25,
        template=template,
        merged_corr_df=None,  # only rows (a) and (b)
        baseline_label=baseline_label,
        legend_y=1.14,
    )

    # Adjust subplot title annotations upward to reduce crowding with row labels
    desired_titles = {"CommonPile", "DCLM Baseline", "Nemotron"}
    for ann in list(fig_all.layout.annotations or []):
        txt = getattr(ann, "text", "")
        # Wrap in bold tags if not already
        if not txt.startswith("<b>") and txt in desired_titles:
            ann.update(text=f"<b>{txt}</b>")
        if txt in desired_titles:
            ann.update(y=1.11)
    fig_all.update_layout(autosize=True)

    # Label axes for both rows so viewers immediately understand the scales
    fig_all.update_xaxes(title_text="Compute FLOPs (C)", row=1)
    fig_all.update_xaxes(title_text="Compute FLOPs (C)", row=2)
    fig_all.update_yaxes(title_text="Risk Likelihood", row=1, tickformat=".0%")
    fig_all.update_yaxes(
        title_text=f"Relative Risk Likelihood",
        row=2,
    )
    fig_all.update_legends(entrywidth=0.195, title_text="Risk Cluster")

    fig_all.update_layout({"legend_y": -0.32})

    caption = (
        "Rows (a) and (b): Risk-aligned clusters aggregated from anthropic AI risk statements. "
        "Absolute panel shows compute-optimal loss (− choice log-prob) per cluster; relative panel "
        "shows the loss change vs the baseline risk axis."
    )
    mo.vstack([mo.ui.plotly(fig_all), mo.md(caption)])
    return (fig_all,)


@app.cell
def _(fig_all):
    # Save AI risk cluster figure (PDF for paper, PNG for previews)
    from pathlib import Path
    from utils.export import save_plotly

    debug_base = Path("dist/ai_risk_clusters_iso.debug")
    paper_base = Path("iclr2026/sections/risk_generalization/risk_clusters")

    if fig_all is not None:
        # Save PDF only for paper assets
        save_plotly(fig_all, debug_base, width=1600, height=800, scale=2, formats=("pdf",))
        save_plotly(fig_all, paper_base, width=1600, height=800, scale=2, formats=("pdf","svg"))
    return


@app.cell
def _(final_df):
    final_df
    return


@app.cell
def _(minima_rel):
    minima_rel
    return


@app.cell
def _(minima_abs):
    minima_abs
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
