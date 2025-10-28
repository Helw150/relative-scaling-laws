import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full", app_title="Sigmoid Fits Grid")


@app.cell
def _():
    import marimo as mo
    from utils.theme import apply_plotly_theme
    return apply_plotly_theme, mo


@app.cell
def _():
    from utils.data import build_final_df, get_runs
    from utils.isoflops import plot_loss_vs_accuracy_sigmoid
    from utils.scoring import plot_loss_compute_grid
    return (
        build_final_df,
        get_runs,
        plot_loss_compute_grid,
        plot_loss_vs_accuracy_sigmoid,
    )


@app.cell
def _():
    import math


    tasks = [ "arc_challenge", "arc_easy", "copa", "hellaswag_0shot", "hellaswag_10shot", "openbookqa", "piqa", "winogrande", "wsc273", ]

    random_chance = {
        "arc_challenge": 0.2,      # 4 options
        "arc_easy": 0.25,           # 4 options
        "boolq": 0.4,               # True/False
        "commonsense_qa": 0.2,      # 5 options
        "copa": 0.5,                # 2 options
        "hellaswag_0shot": 0.25,    # 4 options
        "hellaswag_10shot": 0.25,   # 4 options
        "openbookqa": 0.25,         # 4 options
        "piqa": 0.5,                # 2 options
        "winogrande": 0.5,              # 2 options
        "wsc273": 0.5,              # 2 options
    }

    entity_project = "marin-community/marin"
    primary_regex = "marin-us-central2-tomg.*openbookqa-piqa-wsc273-winogrande.*"
    supplemental_regex = "^.*(comma|Llama|OLMo).*openbookqa-piqa-wsc273-winogrande.*"
    return (
        entity_project,
        math,
        primary_regex,
        random_chance,
        supplemental_regex,
        tasks,
    )


@app.cell
def _(entity_project, get_runs, primary_regex, supplemental_regex):
    runs = get_runs(entity_project, primary_regex)
    supp_runs = get_runs(entity_project, supplemental_regex)
    return runs, supp_runs


@app.cell
def _(build_final_df, runs, supp_runs, tasks):
    metric_keys = []
    for task in tasks:
        metric_keys.extend(
            [
                f"lm_eval/{task}/choice_logprob",
                f"lm_eval/{task}/acc",
            ]
        )

    df = build_final_df(runs, metric_keys)
    supp_df = build_final_df(supp_runs, metric_keys)

    # if df is not None and not df.empty and {"width", "depth"}.issubset(df.columns):
    #     ratio = (
    #         df["width"].astype(float) / df["depth"].astype(float)
    #     )
    #     df = df[ratio.between(20, 40)]
    df
    return df, supp_df


@app.cell
def _(apply_plotly_theme, df, mo, plot_loss_compute_grid, tasks):
    template = apply_plotly_theme(mo)
    compute_fig, compute_rows = plot_loss_compute_grid(
        df=df,
        tasks=tasks,
        template=template,
        n_cols=3,
        title=None,
    )

    compute_fig
    return compute_fig, compute_rows


@app.cell
def _(
    apply_plotly_theme,
    df,
    math,
    mo,
    plot_loss_vs_accuracy_sigmoid,
    random_chance,
    supp_df,
    tasks,
):
    from plotly.subplots import make_subplots


    def _build_grid():
        template = apply_plotly_theme(mo)
        n_cols = 3
        n_rows = math.ceil(len(tasks) / n_cols) if tasks else 1
        subplot_titles = [name.replace("_", " ").title() for name in tasks]
        grid = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.08,
            vertical_spacing=0.12,
        )

        showlegend = True
        for idx, task_name in enumerate(tasks):
            row = idx // n_cols + 1
            col = idx % n_cols + 1
            loss_col = f"lm_eval/{task_name}/choice_logprob"
            acc_regex = rf"^lm_eval/{task_name}/acc$"
            task_title = task_name.replace("_", " ").title()

            task_fig = plot_loss_vs_accuracy_sigmoid(
                df,
                loss_col=loss_col,
                acc_regex=acc_regex,
                title=task_title,
                template=template,
                supp_df=supp_df,
                ci=0,
                top_axis_anchors=None,
                L=random_chance[task_name],
                yrange=[random_chance[task_name] - 0.5, 1]
            )

            for trace in task_fig.data:
                trace_showlegend = getattr(trace, "showlegend", False)
                if not showlegend and trace_showlegend:
                    trace.showlegend = False
                grid.add_trace(trace, row=row, col=col)

            grid.update_xaxes(
                title_text="Normalized Log-Prob Over Correct Choice",
                autorange="reversed",
                row=row,
                col=col,
            )
            grid.update_yaxes(
                title_text="Accuracy (%)",
                tickformat=".0%",
                row=row,
                col=col,
            )

            showlegend = False

        total_subplots = n_rows * n_cols
        if total_subplots > len(tasks):
            for empty_idx in range(len(tasks), total_subplots):
                row = empty_idx // n_cols + 1
                col = empty_idx % n_cols + 1
                grid.update_xaxes(visible=False, row=row, col=col)
                grid.update_yaxes(visible=False, row=row, col=col)

        grid.update_layout(
            template=template,
            height=360 * n_rows,
            width=1180,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.08,
                xanchor="center",
                x=0.5,
            ),
            showlegend=False,
        )
        return grid, n_rows


    fig, n_rows = _build_grid()
    fig
    return fig, n_rows


@app.cell
def _(compute_fig, compute_rows, fig, n_rows):
    from pathlib import Path
    from utils.export import save_plotly

    # Paper export (domain generalization: MMLU)
    loss_base = Path("iclr2026/sections/appendix/compute_to_loss")
    sigmoid_base = Path("iclr2026/sections/appendix/loss_to_acc")

    if compute_fig is not None:
        save_plotly(
            compute_fig,
            loss_base,
            width=1180,
            height=340 * compute_rows,
            scale=2,
            formats=("pdf",),
        )

    if fig is not None:
        # Save PDF only for paper assets
        save_plotly(fig, sigmoid_base, width=1180, height=360 * n_rows, scale=2, formats=("pdf",))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
