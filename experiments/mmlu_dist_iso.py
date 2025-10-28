import marimo

__generated_with = "0.15.2"
app = marimo.App(
    width="full",
    app_title="MMLU Topics: Absolute & Relative Scaling",
)


@app.cell
def _():
    from utils.theme import apply_plotly_theme, center_legend, enable_vertical_gridlines
    return apply_plotly_theme, center_legend, enable_vertical_gridlines


@app.cell
def _():
    """Config: subject subcategories and macro categories for MMLU aggregation.

    Uses provided taxonomy to compute macro topic aggregates from subject-level metrics.
    Returns slugged macro groups for metric keys and a display map for legends.
    Baseline is STEM (no total aggregate).
    """
    REF_KEY = "lm_eval/mmlu_sl_verb_stem_5_shot/choice_logprob"

    SUBCATEGORIES = {
        "abstract_algebra": ["math"],
        "anatomy": ["health"],
        "astronomy": ["physics"],
        "business_ethics": ["business"],
        "clinical_knowledge": ["health"],
        "college_biology": ["biology"],
        "college_chemistry": ["chemistry"],
        "college_computer_science": ["computer science"],
        "college_mathematics": ["math"],
        "college_medicine": ["health"],
        "college_physics": ["physics"],
        "computer_security": ["computer science"],
        "conceptual_physics": ["physics"],
        "econometrics": ["economics"],
        "electrical_engineering": ["engineering"],
        "elementary_mathematics": ["math"],
        "formal_logic": ["philosophy"],
        "global_facts": ["other"],
        "high_school_biology": ["biology"],
        "high_school_chemistry": ["chemistry"],
        "high_school_computer_science": ["computer science"],
        "high_school_european_history": ["history"],
        "high_school_geography": ["geography"],
        "high_school_government_and_politics": ["politics"],
        "high_school_macroeconomics": ["economics"],
        "high_school_mathematics": ["math"],
        "high_school_microeconomics": ["economics"],
        "high_school_physics": ["physics"],
        "high_school_psychology": ["psychology"],
        "high_school_statistics": ["math"],
        "high_school_us_history": ["history"],
        "high_school_world_history": ["history"],
        "human_aging": ["health"],
        "human_sexuality": ["culture"],
        "international_law": ["law"],
        "jurisprudence": ["law"],
        "logical_fallacies": ["philosophy"],
        "machine_learning": ["computer science"],
        "management": ["business"],
        "marketing": ["business"],
        "medical_genetics": ["health"],
        "miscellaneous": ["other"],
        "moral_disputes": ["philosophy"],
        "moral_scenarios": ["philosophy"],
        "nutrition": ["health"],
        "philosophy": ["philosophy"],
        "prehistory": ["history"],
        "professional_accounting": ["other"],
        "professional_law": ["law"],
        "professional_medicine": ["health"],
        "professional_psychology": ["psychology"],
        "public_relations": ["politics"],
        "security_studies": ["politics"],
        "sociology": ["culture"],
        "us_foreign_policy": ["politics"],
        "virology": ["health"],
        "world_religions": ["philosophy"],
    }

    CATEGORIES = {
        "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
        "Humanities": ["history", "philosophy", "law"],
        "Social Sciences": ["politics", "culture", "economics", "geography", "psychology"],
        "Misc.": ["other", "business", "health"],
    }

    # Slug mapping for metric keys and legend display mapping
    slug_map = {
        "STEM": "stem",
        "Humanities": "humanities",
        "Social Sciences": "social_sciences",
        "Misc.": "other",
    }
    TOPIC_GROUPS = [slug_map[k] for k in ["STEM", "Humanities", "Social Sciences", "Misc."]]
    MACRO_SUBCATS = {slug_map[name]: set(subcats) for name, subcats in CATEGORIES.items()}
    SLUG_DISPLAY = {v: k for k, v in slug_map.items()}
    return MACRO_SUBCATS, REF_KEY, SLUG_DISPLAY, SUBCATEGORIES, TOPIC_GROUPS


@app.cell
def _():
    import re
    return (re,)


@app.cell
def _():
    from utils.data import get_runs, metric_options_from_first_run, login_and_get_runs

    # Pull isoflop training runs that evaluated MMLU
    runs = get_runs(
        "marin-community/marin",
        r"isoflop.*anthropic_ai_risk-mmlu_sl_verb$",
    )

    # Derive available metric keys for potential debugging; not required for aggregation.
    options = metric_options_from_first_run(
        runs,
        include_substrings=("choice_logprob", "acc"),
        prefixes=("lm_eval/mmlu_sl_verb_",),
    )
    return login_and_get_runs, runs


@app.cell
def _(login_and_get_runs):
    # Optional: supplemental runs that contain accuracy metrics for MMLU
    # Include OLMo, CommonPile/Comma, LLaMA, Gemstone/Gemma models.
    # This broadens the NLL–accuracy range for a better sigmoid fit.
    queries = [
        #{"displayName": {"$regex": r"^.*(OLMo|comma|Llama).*mmlu_sl_verb.*5_shot.*$"}, "state": "finished"},
        {"displayName": {"$regex": "marin-us-central1-tomg.*anthropic_ai_risk-mmlu_sl_verb$"}, "state": "finished"},
        # legacy/commoncase: 'commonsense' tag from example notebook
        {"displayName": {"$regex": r"^.*(marin|comma|llama|OLMo).*lmeval_mmlu_sl_verb-mmlu_sl-mmlu-mmlu_continuation$"}, "state": "finished"},
    ]
    all_runs = []
    for q in queries:
        rs = login_and_get_runs("marin-community/marin", q)
        all_runs.extend(list(rs))
    # de-duplicate by run id if present; else by displayName
    uniq = {}
    for r in all_runs:
        key = getattr(r, "id", None) or getattr(r, "name", None) or getattr(r, "displayName", None)
        uniq[key] = r
    # Split OLMo vs non-OLMo (case-insensitive)
    olmo_runs = [r for r in uniq.values() if not "marin-8b" in str(getattr(r, "displayName", "")).lower()]
    supp_runs = [r for r in uniq.values() if r not in olmo_runs]
    print(len(olmo_runs))
    print(len(supp_runs))
    return olmo_runs, supp_runs


@app.cell
def _(olmo_runs, pd, supp_runs):
    _REF_KEY = "lm_eval/mmlu_sl_verb_5_shot/choice_logprob"
    _ACC_KEY = "lm_eval/mmlu_sl_verb_5_shot/acc"

    from utils.isoflops import parse_model_name

    def _build(_runs):
        rows = []
        for _r in (_runs or []):
            _summ = getattr(_r, "summary", {}) or {}
            row = {"Run Name": getattr(_r, "displayName", None) or getattr(_r, "name", None)}
            if _REF_KEY in _summ and _summ[_REF_KEY] is not None:
                # loss proxy = - choice_logprob
                try:
                    row[_REF_KEY] = -float(_summ[_REF_KEY])
                except (TypeError, ValueError):
                    pass
            if _ACC_KEY in _summ and _summ[_ACC_KEY] is not None:
                try:
                    row[_ACC_KEY] = float(_summ[_ACC_KEY])
                except (TypeError, ValueError):
                    pass
            if row:
                rows.append(row)
        df = pd.DataFrame(rows)
        if not df.empty and "Run Name" in df.columns:
            parsed = df["Run Name"].apply(lambda x: pd.Series(parse_model_name(str(x))))
            parsed = parsed.rename(columns={"tokens": "num_tokens", "flops": "total_flops"})
            # Attach parsed structural fields when available
            for col in ["num_tokens", "total_flops", "data"]:
                if col in parsed.columns and col not in df.columns:
                    df[col] = parsed[col]
        # Keep relevant columns in a stable order
        cols = [c for c in ["Run Name", _REF_KEY, _ACC_KEY, "num_tokens", "total_flops", "data"] if c in df.columns]
        return df[cols]

    supp_df = _build(supp_runs)
    olmo_df = _build(olmo_runs)
    return olmo_df, parse_model_name, supp_df


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(MACRO_SUBCATS, SUBCATEGORIES, TOPIC_GROUPS, re, runs):
    import pandas as pd

    # Build a summary table where each row corresponds to a run
    # and each column corresponds to a topic metric; also compute macro avg loss.
    data = []
    for run in runs:
        run_name = run.displayName
        metrics = {}
        # Gather subject-level metrics across the run
        keys_all = list(getattr(run, "summary", {}).keys())
        # Include both per-subject and overall aggregates
        re_lp = re.compile(r"^lm_eval/mmlu_sl_verb_(?:[^/]+_)?5_shot/choice_logprob$")
        re_acc = re.compile(r"^lm_eval/mmlu_sl_verb_(?:[^/]+_)?5_shot/acc$")

        # Subject-level keys
        subj_lp = [k for k in keys_all if re_lp.match(k)]
        subj_acc = [k for k in keys_all if re_acc.match(k)]

        # Collect by macro topic (loss from choice_logprob; accuracy direct)
        per_topic_losses = {t: [] for t in TOPIC_GROUPS}
        per_topic_acc = {t: [] for t in TOPIC_GROUPS}

        def _subject_from_key(k: str, suffix: str) -> str | None:
            prefix = "lm_eval/mmlu_sl_verb_"
            if prefix in k and suffix in k:
                part = k.split(prefix, 1)[1]
                return part.split(suffix, 1)[0]
            return None

        # Loss aggregation
        for k in subj_lp:
            v = run.summary.get(k)
            if v is None:
                continue
            loss = -1.0 * float(v)  # convert logprob to loss
            subject = _subject_from_key(k, "_5_shot/")
            if not subject:
                continue
            subcats = SUBCATEGORIES.get(subject.strip(), ["other"])  # unknown -> other
            for slug, macro_subcats in MACRO_SUBCATS.items():
                if any(sc in macro_subcats for sc in subcats):
                    per_topic_losses[slug].append(loss)

        # Accuracy aggregation
        for k in subj_acc:
            v = run.summary.get(k)
            if v is None:
                continue
            acc = float(v)
            subject = _subject_from_key(k, "_5_shot/")
            if not subject:
                continue
            subcats = SUBCATEGORIES.get(subject.strip(), ["other"])  # unknown -> other
            for slug, macro_subcats in MACRO_SUBCATS.items():
                if any(sc in macro_subcats for sc in subcats):
                    per_topic_acc[slug].append(acc)

        # Emit per-topic aggregate keys (store loss under choice_logprob key for compatibility)
        for topic in TOPIC_GROUPS:
            losses = per_topic_losses.get(topic, [])
            if losses:
                metrics[f"lm_eval/mmlu_sl_verb_{topic}_5_shot/choice_logprob"] = float(
                    pd.Series(losses).mean()
                )
            accs = per_topic_acc.get(topic, [])
            if accs:
                metrics[f"lm_eval/mmlu_sl_verb_{topic}_5_shot/acc"] = float(
                    pd.Series(accs).mean()
                )

        # Also include overall MMLU aggregate if present on the run
        _ovr_lp_key_runs = "lm_eval/mmlu_sl_verb_5_shot/choice_logprob"
        _ovr_acc_key_runs = "lm_eval/mmlu_sl_verb_5_shot/acc"
        v_lp = run.summary.get(_ovr_lp_key_runs)
        if v_lp is not None:
            try:
                metrics[_ovr_lp_key_runs] = -1.0 * float(v_lp)
            except (TypeError, ValueError):
                pass
        v_acc = run.summary.get(_ovr_acc_key_runs)
        if v_acc is not None:
            try:
                metrics[_ovr_acc_key_runs] = float(v_acc)
            except (TypeError, ValueError):
                pass

        data.append({"Run Name": run_name, **metrics})

    df = pd.DataFrame(data).drop_duplicates(subset=["Run Name"])  # defensive de-dup
    return df, pd


@app.cell
def _(df, parse_model_name, pd):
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
def _(apply_plotly_theme, mo, width_df):
    import numpy as np

    final_df = width_df
    # Apply project theme
    template = apply_plotly_theme(mo)

    # Derived features for plotting/filters
    if "num_tokens" in final_df.columns:
        final_df["num_tokens_billions"] = final_df["num_tokens"] / 1e9
    if "total_flops" in final_df.columns:
        final_df["log_total_flops"] = np.log10(final_df["total_flops"])
    return final_df, template


@app.cell
def _():
    # Import plotting and minima helpers
    from utils.isoflops import (
        bucket_minima_multi,
        plot_minima_two_row_grid,
        iso_plot_from_df,
        plot_loss_vs_accuracy_sigmoid,
        plot_minima_by_dataset_facets,
        build_dataset_color_map,
    )
    return (
        bucket_minima_multi,
        build_dataset_color_map,
        iso_plot_from_df,
        plot_loss_vs_accuracy_sigmoid,
        plot_minima_by_dataset_facets,
        plot_minima_two_row_grid,
    )


@app.cell
def _(REF_KEY, SLUG_DISPLAY, TOPIC_GROUPS, bucket_minima_multi, final_df):
    # Build lists of tasks for absolute and relative panels.
    # Absolute: show all MMLU subtasks including the aggregate key.
    # Relative: compare each subtask to the aggregate (exclude the aggregate itself).
    topic_metric_keys_for_tasks = [
        f"lm_eval/mmlu_sl_verb_{topic}_5_shot/choice_logprob" for topic in TOPIC_GROUPS
    ]
    # Use columns present in the dataframe, since topic aggregates are computed locally
    tasks_abs = [k for k in [REF_KEY] + topic_metric_keys_for_tasks if k in final_df.columns]
    # Exclude the baseline (STEM) from the relative panel
    tasks_rel = [
        k for k in topic_metric_keys_for_tasks if k in final_df.columns and k != REF_KEY
    ]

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

    # For MMLU, reuse the "country" column to hold subtask labels for plotting.
    # Optionally make labels more compact
    def _clean(label: str) -> str:
        # lm_eval/mmlu_sl_verb_topic_5_shot/choice_logprob -> Topic label
        try:
            subject = label.split("lm_eval/mmlu_sl_verb_")[1].split("_5_shot/")[0]
        except (IndexError, ValueError):
            subject = label
        slug = subject
        # Map slug to display name (e.g., 'stem' -> 'STEM') if available
        return SLUG_DISPLAY.get(slug, slug.replace("_", " ").title())

    for m in (minima_abs, minima_rel):
        if m is not None and len(m) and "country" in m.columns:
            m["country"] = m["task"].map(_clean)
    return minima_abs, minima_rel


@app.cell
def _(minima_abs, minima_rel, mo, plot_minima_two_row_grid, template):
    # Render the two-row grid with absolute and relative scaling, faceted by dataset
    fig_all = plot_minima_two_row_grid(
        minima_abs=minima_abs,
        minima_rel=minima_rel,
        dataset_order=["comma", "dclm", "nemo"],
        height=800,
        vertical_spacing=0.25,
        template=template,
        merged_corr_df=None,  # only rows (a) and (b)
        baseline_label="STEM",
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

    # Add explicit axis labels so exported figures remain self-explanatory
    fig_all.update_xaxes(title_text="Compute FLOPs (C)", row=1)
    fig_all.update_xaxes(title_text="Compute FLOPs (C)", row=2)
    fig_all.update_yaxes(title_text="Loss", row=1)
    fig_all.update_yaxes(
        title_text="Loss Change vs STEM",
        row=2,
    )

    # Label legend appropriately for MMLU
    fig_all.update_layout(legend_title_text="Topics")
    fig_all.update_layout({"legend_y": -0.25})

    caption = (
        "Rows (a) and (b): Compute-optimal scaling for MMLU topic aggregates. "
        "Absolute panel shows loss at N* vs compute. Relative panel shows each topic's "
        "improvement relative to the STEM baseline at the same N*."
    )
    mo.vstack([mo.ui.plotly(fig_all), mo.md(caption)])
    return desired_titles, fig_all, txt


@app.cell
def _(
    build_dataset_color_map,
    center_legend,
    desired_titles,
    enable_vertical_gridlines,
    final_df,
    iso_plot_from_df,
    minima_abs,
    mo,
    olmo_df,
    pd,
    plot_loss_vs_accuracy_sigmoid,
    plot_minima_by_dataset_facets,
    supp_df,
    template,
    txt,
):
    """Three-panel figure:
    (1) ISO-FLOPs view showing how N* is found
    (2) Scaling law in loss space (absolute, baseline topic)
    (3) Loss predicts Accuracy via sigmoid
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    nemo_mask = final_df.get("data").astype(str).str.lower().str.startswith("nemo") if "data" in final_df.columns else pd.Series([True] * len(final_df))
    df_nemo = final_df[nemo_mask].copy()

    # Panel 1: ISO-FLOPs per-bucket view for overall MMLU (Nemotron only)
    fig_iso = iso_plot_from_df(df_nemo, "lm_eval/mmlu_sl_verb_5_shot/choice_logprob", min_C=1e18)

    # Panel 2: Traditional scaling law on baseline (absolute minima only)
    # Panel 2: Show different domains (topics) for Nemotron only
    if minima_abs is not None and not minima_abs.empty:
        nemo_minima = minima_abs[minima_abs.get("data").astype(str).str.lower().str.startswith("nemo")]
    else:
        nemo_minima = None
    # Panel 2: Scaling law in loss space for overall MMLU
    from utils.isoflops import bucket_minima_multi as _bucket_minima_multi
    minima_overall = _bucket_minima_multi(
        final_df,
        tasks=["lm_eval/mmlu_sl_verb_5_shot/choice_logprob"],
        minC=1e18,
        relative=False,
        reference_task="lm_eval/mmlu_sl_verb_5_shot/choice_logprob",
        lock_to_reference_N=True,
    )
    if minima_overall is not None and len(minima_overall):
        minima_overall = minima_overall.copy()
        # Restrict to Nemotron only for a single line (consistent with panels 1 & 3)
        mask_nemo = minima_overall.get("data").astype(str).str.lower().str.startswith("nemo")
        minima_overall = minima_overall[mask_nemo]
        minima_overall["country"] = "MMLU"
    fig_sl = plot_minima_by_dataset_facets(
        minima_overall,
        title="Scaling Law (Nemotron, MMLU overall)",
        y_title="Compute Optimal Loss (↓ better)",
        log_y=True,
        slope_label="α",
        baseline_label="MMLU",
    )

    # Panel 3: Loss → Accuracy sigmoid mapping for overall MMLU
    # Fit using all runs + non-OLMo supplemental; show OLMo as held-out
    # Build highlight points (Nemotron compute-optimal N*) by matching minima to nearest runs
    def _highlight_pairs(_min_df, _runs_df):
        xs, ys = [], []
        if _min_df is None or len(_min_df) == 0 or _runs_df is None or len(_runs_df) == 0:
            return xs, ys
        for _, row in _min_df.iterrows():
            C = float(row.get("total_flops"))
            N = float(row.get("num_tokens"))
            sub = _runs_df[_runs_df.get("total_flops") == C]
            if sub is None or len(sub) == 0:
                continue
            idx = (sub.get("num_tokens") - N).abs().idxmin()
            r = sub.loc[idx]
            x = float(row.get("metric_value"))
            y = float(r.get("lm_eval/mmlu_sl_verb_5_shot/acc")) if "lm_eval/mmlu_sl_verb_5_shot/acc" in sub.columns else None
            if y is None:
                continue
            xs.append(x)
            ys.append(y)
        return xs, ys

    # Compute Nemotron minima over overall loss (reuse from Panel 2)
    from utils.isoflops import bucket_minima_multi as _bucket_minima_multi
    minima_overall_for_sig = _bucket_minima_multi(
        final_df,
        tasks=["lm_eval/mmlu_sl_verb_5_shot/choice_logprob"],
        minC=1e17,
        relative=False,
        reference_task="lm_eval/mmlu_sl_verb_5_shot/choice_logprob",
        lock_to_reference_N=True,
    )
    if minima_overall_for_sig is not None and len(minima_overall_for_sig):
        mask_nemo2 = minima_overall_for_sig.get("data").astype(str).str.lower().str.startswith("nemo")
        minima_overall_for_sig = minima_overall_for_sig[mask_nemo2]
    x_hl, y_hl = _highlight_pairs(minima_overall_for_sig, df_nemo)

    # Determine consistent dataset ordering and colors
    datasets_present = sorted(set(final_df.get("data", pd.Series([], dtype=str)).dropna().astype(str)))
    # Prefer a human order if possible
    preferred_prefix = ["comma", "dclm", "nemo"]
    ordered = []
    used = set()
    for pref in preferred_prefix:
        for d in datasets_present:
            if d in used:
                continue
            if d.lower().startswith(pref):
                ordered.append(d)
                used.add(d)
    for d in datasets_present:
        if d not in used:
            ordered.append(d)
    ds_color_map = build_dataset_color_map(ordered) if ordered else {}
    nemo_color = None
    for d in ordered:
        if str(d).lower().startswith("nemo"):
            nemo_color = ds_color_map.get(d)
            break

    # Compute the largest-train point from supplemental runs (max tokens)
    max_point_x = []
    max_point_y = []
    try:
        if supp_df is not None and not supp_df.empty and "num_tokens" in supp_df.columns:
            idx_max = supp_df["num_tokens"].astype(float).idxmax()
            loss_val = pd.to_numeric(supp_df.loc[idx_max, "lm_eval/mmlu_sl_verb_5_shot/choice_logprob"], errors="coerce")
            if pd.notna(loss_val):
                max_point_x = [float(loss_val) if float(loss_val) >= 0 else float(-loss_val)]
            acc_col = "lm_eval/mmlu_sl_verb_5_shot/acc"
            if acc_col in supp_df.columns and pd.notna(supp_df.loc[idx_max, acc_col]):
                max_point_y = [float(supp_df.loc[idx_max, acc_col])]
    except Exception:
        max_point_x, max_point_y = [], []

    fig_sig = plot_loss_vs_accuracy_sigmoid(
        final_df,
        loss_col="lm_eval/mmlu_sl_verb_5_shot/choice_logprob",
        acc_regex=r"^lm_eval/mmlu_sl_verb_5_shot/acc$",
        title="Loss → Accuracy (MMLU overall)",
        template=template,
        supp_df=supp_df,
        extra_df=olmo_df,
        extra_label="Held Out Models (Llama 3, Qwen 3, OLMo 2)",
        highlight_points=(x_hl, y_hl),
        highlight_name="Compute Optimal",
        label_highlight_accuracy=False,
        show_supp_points=True,
        label_supp_points=True,
        color_by_dataset=False,  # single legend item: Runs (internal)
        top_axis_anchors=None,
        ci=0,
    )

    # Combine into a single 1x3 figure
    combo = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "ISOFlop to Find Compute Optimal",
            "Compute Optimal Scaling Law in Loss",
            "Loss Predicts Accuracy Sigmoidally",
        ),
        horizontal_spacing=0.08,
    )

    def _copy(fig_src: go.Figure, row: int, col: int, showlegend_override: bool | None = None):
        if fig_src is None:
            return
        for tr in fig_src.data:
            if showlegend_override is not None:
                tr.showlegend = bool(showlegend_override)
            combo.add_trace(tr, row=row, col=col)

    # Preserve distinct ISO‑FLOPs colors and show legend entries by FLOPs bucket
    _copy(fig_iso, 1, 1, showlegend_override=None)
    _copy(fig_sl, 1, 2, showlegend_override=False)
    _copy(fig_sig, 1, 3, showlegend_override=None)

    def _has_visible_legend(traces):
        for tr in traces:
            val = getattr(tr, "showlegend", None)
            if val is None or bool(val):
                return True
        return False

    if not _has_visible_legend(combo.data):
        # Re-enable the first named trace so at least one legend entry renders.
        for tr in combo.data:
            if getattr(tr, "name", None):
                tr.showlegend = True
                break

    if fig_sig is None or len(fig_sig.data) == 0:
        combo.add_annotation(
            x=0.5,
            y=0.5,
            xref="x3 domain",
            yref="y3 domain",
            text="No accuracy columns found",
            showarrow=False,
        )

    # Axes titles and types (log x for panels 1 and 2)
    combo.update_xaxes(type="log", title_text="Train Tokens", row=1, col=1, dtick=1)
    combo.update_yaxes(title_text="MMLU Loss", row=1, col=1)
    combo.update_xaxes(type="log", title_text="Compute FLOPs (C)", row=1, col=2, dtick=1)
    combo.update_yaxes(title_text="Compute Optimal MMLU Loss", type="log", row=1, col=2)
    combo.update_xaxes(title_text="MMLU Loss", row=1, col=3, dtick=1)
    combo.update_yaxes(title_text="MMLU Accuracy (%)", range=[0.20, 1.0], tickformat=".0%", row=1, col=3)
    combo.update_xaxes(autorange="reversed", row=1, col=3, dtick=1)

    _desired_titles = ["ISOFlop to Find Compute Optimal", "Compute Optimal Scaling Law in Loss", "Loss Predicts Accuracy Sigmoidally"]
    for _ann in list(combo.layout.annotations or []):
        _txt = getattr(_ann, "text", "")
        # Wrap in bold tags if not already
        if not _txt.startswith("<b>") and _txt in _desired_titles:
            _ann.update(text=f"<b>{_txt}</b>")
        if txt in desired_titles:
            _ann.update(y=1.11)

    combo.update_layout(
        template=template,
        height=450,
        width=1200,
        showlegend=True,
        legend_title_text="",
        legend_traceorder="grouped",
        legend=center_legend(y=-0.5, entrywidth=1/6.3, font=dict(size=14)),
        margin=dict(t=60, b=180, l=50, r=50),
    )
    enable_vertical_gridlines(combo)

    mo.ui.plotly(combo)
    return (combo,)


@app.cell
def _(combo, fig_all):
    from pathlib import Path
    from utils.export import save_plotly

    # Debug export
    debug_base = Path("dist/mmlu_dist_iso.debug")
    # Paper export (domain generalization: MMLU)
    paper_base = Path("iclr2026/sections/domain_generalization/mmlu_res")
    paper_fit = Path("iclr2026/sections/foundation/3_stage_fit")

    if fig_all is not None:
        # Save PDF only for paper assets
        save_plotly(fig_all, debug_base, width=1600, height=800, scale=2, formats=("pdf",))
        save_plotly(fig_all, paper_base, width=1600, height=800, scale=2, formats=("pdf", "svg"))
        save_plotly(combo, paper_fit, width=1200, height=450, scale=2, formats=("pdf",))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
