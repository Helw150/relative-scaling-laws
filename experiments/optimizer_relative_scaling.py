import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full", app_title="Optimizer Relative Scaling Laws")


@app.cell
def _():
    from utils.theme import apply_plotly_theme
    return (apply_plotly_theme,)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    return mo, np, pd


@app.cell
def _():
    from utils.external_data import load_speedrun_runs
    return (load_speedrun_runs,)


@app.cell
def _():
    from utils.isoflops import bucket_minima_multi, plot_minima_two_row_grid
    return bucket_minima_multi, plot_minima_two_row_grid


@app.cell
def _():
    dataset_label = ""
    metric_key = "eval_paloma_c4_en_bpb"
    sweep_entries = [
        ("adamc_llama_scaling", "AdamC"),
        ("adamw_llama_scaling", "AdamW"),
        ("c-adamc_llama_scaling", "C-AdamC"),
        ("cautious_llama_scaling", "Cautious"),
        ("muon_llama_scaling", "Muon"),
    ]
    return dataset_label, metric_key, sweep_entries


@app.cell
def _(load_speedrun_runs):
    runs_df = load_speedrun_runs()
    return (runs_df,)


@app.cell
def _(dataset_label, metric_key, np, pd, runs_df, sweep_entries):
    working = runs_df.copy()
    working["run_name"] = working["run_name"].astype(str)
    parts = working["run_name"].str.split("/", n=1, expand=True)
    working["prefix"] = parts[0]
    working["scale"] = parts[1]

    prefix_to_label = {prefix: label for prefix, label in sweep_entries}
    allowed_prefixes = set(prefix_to_label)
    working = working[working["prefix"].isin(allowed_prefixes)].copy()

    working["optimizer_label"] = working["prefix"].map(prefix_to_label)
    working["metric_value"] = pd.to_numeric(working.get(metric_key), errors="coerce")
    working["total_flops"] = pd.to_numeric(working.get("model_flops"), errors="coerce")

    working = working.dropna(subset=["metric_value", "total_flops", "optimizer_label", "scale"])

    working["data"] = dataset_label

    pivot = (
        working[
            [
                "data",
                "total_flops",
                "scale",
                "optimizer_label",
                "metric_value",
            ]
        ]
        .pivot_table(
            index=["data", "total_flops", "scale"],
            columns="optimizer_label",
            values="metric_value",
            aggfunc="mean",
        )
        .reset_index()
    )

    pivot.columns = [
        col if isinstance(col, str) else "".join(str(part) for part in col if part)
        for col in pivot.columns
    ]
    pivot["num_tokens"] = np.nan
    pivot = pivot[
        [
            "data",
            "total_flops",
            "num_tokens",
            "scale",
            *[c for c in pivot.columns if c not in {"data", "total_flops", "num_tokens", "scale"}],
        ]
    ]
    pivot = pivot.sort_values(["total_flops", "scale"]).reset_index(drop=True)

    label_order = [label for _, label in sweep_entries]
    optimizer_labels = [label for label in label_order if label in pivot.columns]

    analysis_df = pivot
    return analysis_df, optimizer_labels


@app.cell
def _(analysis_df, bucket_minima_multi, optimizer_labels):
    baseline = "AdamW"
    tasks_abs = [label for label in optimizer_labels if label in analysis_df.columns]
    tasks_rel = [label for label in tasks_abs if label != baseline]

    minima_abs = bucket_minima_multi(
        analysis_df,
        tasks_abs,
        minC=0.0,
        reference_task=baseline,
        relative=False,
        lock_to_reference_N=False,
    )

    minima_rel = bucket_minima_multi(
        analysis_df,
        tasks_rel,
        minC=0.0,
        reference_task=baseline,
        relative=True,
        lock_to_reference_N=False,
    )
    return baseline, minima_abs, minima_rel


@app.cell
def _(apply_plotly_theme, mo):
    template = apply_plotly_theme(mo)
    return (template,)


@app.cell
def _(
    baseline,
    dataset_label,
    minima_abs,
    minima_rel,
    mo,
    plot_minima_two_row_grid,
    template,
):
    datasets = []
    if minima_abs is not None and "data" in minima_abs.columns:
        datasets = minima_abs["data"].dropna().unique().tolist()
    if not datasets and minima_rel is not None and "data" in minima_rel.columns:
        datasets = minima_rel["data"].dropna().unique().tolist()
    if not datasets and dataset_label:
        datasets = [dataset_label]
    fig = plot_minima_two_row_grid(
        minima_abs=minima_abs,
        minima_rel=minima_rel,
        dataset_order=datasets,
        height=950,
        template=template,
        baseline_label=baseline,
    )
    fig.update_yaxes({"tickformat": ".1%"}, row=2)
    fig.update_layout({"width":950, "legend_y": -0.1, "legend_entrywidth": 0.19, "legend_title_text": "Optimizer"})
    component = mo.ui.plotly(fig)
    component
    return (fig,)


@app.cell
def _(fig):
    from pathlib import Path
    from utils.export import save_plotly

    loss_base = Path("iclr2026/sections/appendix/speedrun")

    if fig is not None:
        save_plotly(
            fig,
            loss_base,
            width=950,
            height=950,
            scale=2,
            formats=("pdf",),
        )

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
