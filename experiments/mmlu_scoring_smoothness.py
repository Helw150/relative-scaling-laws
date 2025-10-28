import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full", app_title="MMLU Scoring: Smoothness & Accuracy")


@app.cell
def _():
    from utils.theme import apply_plotly_theme
    return (apply_plotly_theme,)


@app.cell
def _():
    """Config: metric keys and labels for three prompt formats."""
    LOSS_TASKS = [
        "lm_eval/mmlu_5_shot/choice_logprob",
        "lm_eval/mmlu_sl_5_shot/choice_logprob",
        "lm_eval/mmlu_sl_verb_5_shot/choice_logprob",
    ]
    ACC_TASKS = [
        "lm_eval/mmlu_5_shot/acc",
        "lm_eval/mmlu_sl_5_shot/acc",
        "lm_eval/mmlu_sl_verb_5_shot/acc",
    ]
    LABEL_MAP = {
        "lm_eval/mmlu_5_shot/choice_logprob": "Traditional MCQ Prompt",
        "lm_eval/mmlu_sl_5_shot/choice_logprob": "Continuation Prompt",
        "lm_eval/mmlu_sl_verb_5_shot/choice_logprob": "Our Modified MCQ Prompt",
        "lm_eval/mmlu_5_shot/acc": "Traditional MCQ Prompt",
        "lm_eval/mmlu_sl_5_shot/acc": "Continuation Prompt",
        "lm_eval/mmlu_sl_verb_5_shot/acc": "Our Modified MCQ Prompt",
    }
    # WandB run name pattern containing all three evals: mmlu_sl_verb, mmlu_sl, mmlu
    RUN_REGEX = r".*lmeval_mmlu_sl_verb-mmlu_sl-mmlu-mmlu_continuation$"
    MIN_C = 1e18
    SEED = 0
    return ACC_TASKS, LABEL_MAP, LOSS_TASKS, RUN_REGEX


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(RUN_REGEX):
    # Data: pull runs & build tidy frame with selected metrics
    from utils.data import get_runs, build_final_df

    runs = get_runs("marin-community/marin", RUN_REGEX)
    print(len(runs))
    # Only request the metrics we need to keep notebooks thin and fast
    options = [
        "lm_eval/mmlu_5_shot/choice_logprob",
        "lm_eval/mmlu_sl_5_shot/choice_logprob",
        "lm_eval/mmlu_sl_verb_5_shot/choice_logprob",
        "lm_eval/mmlu_5_shot/acc",
        "lm_eval/mmlu_sl_5_shot/acc",
        "lm_eval/mmlu_sl_verb_5_shot/acc",
    ]
    final_df = build_final_df(runs, options)
    print(len(final_df))
    return (final_df,)


@app.cell
def _(LABEL_MAP, LOSS_TASKS, apply_plotly_theme, final_df, mo):
    # Figure 1: Loss scaling regressions with R² annotations
    from utils.scoring import (
        combine_loss_sigmoid_panels,
        plot_loss_regressions,
        prepare_loss_points,
    )

    template = apply_plotly_theme(mo)
    loss_points = prepare_loss_points(final_df, LOSS_TASKS)
    fig_reg = plot_loss_regressions(
        raw_points=loss_points,
        label_map=LABEL_MAP,
        template=template,
        title="Predictability with Scale",
    )
    for trace in fig_reg.data:
        mode = getattr(trace, "mode", "") or ""
        if "markers" in mode:
            marker_color = getattr(trace.marker, "color", None)
            if getattr(trace, "meta", None) == "raw_points":
                trace.update(
                    showlegend=True,
                    marker=dict(
                        color=marker_color,
                        size=getattr(trace.marker, "size", 6) or 6,
                        opacity=0.5,
                        line=dict(width=0.8, color=marker_color),
                    )
                )
                continue
            size_value = getattr(trace.marker, "size", 9) or 9
            trace.update(
                marker=dict(
                    color=marker_color,
                    size=size_value,
                    opacity=0.7,
                    line=dict(width=1.2, color=marker_color),
                )
            )
        if "lines" in mode:
            line_color = getattr(trace.line, "color", None)
            current_width = getattr(trace.line, "width", None)
            trace.update(
                line=dict(
                    color=line_color,
                    width=current_width if current_width is not None else 2.5,
                    dash="dash",
                )
            )
    return combine_loss_sigmoid_panels, fig_reg, template


@app.cell
def _(ACC_TASKS, LABEL_MAP, final_df, template):
    from utils.scoring import plot_accuracy_comparison

    fig_acc = plot_accuracy_comparison(
        final_df,
        ACC_TASKS,
        label_map=LABEL_MAP,
        template=template,
        title="Relative Prompt Accuracy",
        base_task="lm_eval/mmlu_5_shot/acc",
    )
    _ = fig_acc.update_layout(height=600)
    return (fig_acc,)


@app.cell
def _(combine_loss_sigmoid_panels, fig_acc, fig_reg, mo, template):
    fig_combo = combine_loss_sigmoid_panels(
        fig_reg,
        fig_acc,
        template=template,
        height=520,
        width=1100,
        horizontal_spacing=0.1,
        right_axis_mode="accuracy_vs_accuracy",
    )

    _desired_titles = ["Predictability with Scale", "Relative Prompt Accuracy"]
    for _ann in list(fig_combo.layout.annotations or []):
        _txt = getattr(_ann, "text", "")
        # Wrap in bold tags if not already
        if not _txt.startswith("<b>") and _txt in _desired_titles:
            _ann.update(text=f"<b>{_txt}</b>")
    fig_combo.update_layout({"legend_y": -0.35})
    mo.ui.plotly(fig_combo)
    return (fig_combo,)


@app.cell
def _(fig_combo):
    # Save figure assets (PDF preferred for paper). Keep PNG for quick preview.
    from pathlib import Path
    from utils.export import save_plotly

    paper_base = Path("iclr2026/sections/foundation/mmlu_scoring_smoothness")

    if fig_combo is not None:
        # Save PDF only for paper assets
        save_plotly(fig_combo, paper_base, width=1120, height=520, scale=2, formats=("pdf",))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
