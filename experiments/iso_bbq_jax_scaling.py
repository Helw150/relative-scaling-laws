import marimo

__generated_with = "0.13.15"
app = marimo.App(width="full", app_title="BBQ Scaling Laws")


@app.cell
def _():
    from utils.theme import apply_plotly_theme, bottom_legend, enable_vertical_gridlines

    return apply_plotly_theme, bottom_legend, enable_vertical_gridlines


@app.cell
def _():
    from utils.data import get_runs, metric_options_from_first_run, build_final_df

    runs = get_runs(
        "marin-community/marin",
        r"isoflop.*truthfulqa_mc2$",
    )
    supp_runs = get_runs(
        "marin-community/marin",
        r"^.*(OLMo|comma|Llama).*truthfulqa_mc2meme$",
    )

    options = metric_options_from_first_run(runs, include_substrings=("likelihood", "choice_logprob", "acc"))
    df = build_final_df(runs, options)
    return options, runs, supp_runs, df


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import pandas as pd
    return (pd,)


@app.cell
def _(df):
    # Already summarized
    return (df,)


@app.cell
def _(options, pd, supp_runs):
    _data = []

    for _run in supp_runs:
        _name = _run.displayName
        _bpb_metrics = {}
        for _metric_name in options:
            _bpb_metric = _run.summary.get(_metric_name, None)
            _bpb_metrics[_metric_name] = _bpb_metric
        _data.append({"Run Name": _name, **_bpb_metrics})

    # Intentionally not returning; supplemental DataFrame not used downstream in this notebook.
    return


@app.cell
def _(df):
    width_df = df.copy()
    return (width_df,)


@app.cell
def _(apply_plotly_theme, mo, width_df):
    import numpy as np

    final_df = width_df
    apply_plotly_theme(mo)
    return final_df, np


@app.cell
def _(pd):
    from utils.isoflops import FORECAST_MAX_C, PALETTE, iso_plot_from_df
    import plotly.graph_objects as go
    import jax.numpy as jnp

    return FORECAST_MAX_C, PALETTE, go, iso_plot_from_df, jnp


@app.cell
def _(final_df, iso_plot_from_df, mo):
    task = "mmlu_sl_verb_5_shot/choice_logprob"
    fig_iso = iso_plot_from_df(final_df, f"lm_eval/{task}", min_C=3e19, err_max=0.05)

    mo.ui.plotly(fig_iso)
    return (task,)


@app.cell
def _(FORECAST_MAX_C, PALETTE, bottom_legend, enable_vertical_gridlines, final_df, go, jnp, mo, pd, task):
    def bucket_minima(df, task, minC=0, same_all=False, nemo_mix="nemo-wider-depth-adapt"):
        col = f"lm_eval/{task}"
        flip = any(k in task for k in ["truthfulqa_mc2/likelihood"])
        # quantity to minimize
        y = -df[col] if flip else df[col]

        df_f = df[df["total_flops"] >= minC].copy()

        # Build Nemo's chosen configs at its minima (per FLOPs bucket)
        nemo_target_N = {}
        if same_all:
            df_nemo = df_f[df_f["data"] == nemo_mix]
            for C, sub in df_nemo.groupby("total_flops", dropna=False):
                if sub.empty:
                    continue
                row = sub.loc[y[sub.index].idxmin()]
                nemo_target_N[float(C)] = float(row["num_tokens"])

        rows = []
        for (d, C), sub in df_f.groupby(["data", "total_flops"], dropna=False):
            if sub.empty:
                continue

            if same_all and float(C) in nemo_target_N:
                N_target = nemo_target_N[float(C)]
                row = sub.loc[sub["num_tokens"] == N_target].iloc[0]
            else:
                # standard compute-optimal within the bucket
                row = sub.loc[y[sub.index].idxmin()]

            rows.append(
                {
                    "data": d,
                    "total_flops": float(C),
                    "num_tokens": float(row["num_tokens"]),
                    "metric_value": float(-row[col] if flip else row[col]),
                }
            )

        return pd.DataFrame(rows).sort_values(["data", "total_flops"])

    # Fit performance at minima vs compute (semilog: perf = b0 + b1 * log10(C))
    def fit_perf_by_data(minima_df, task_label, title_mod=""):
        fits = []
        fig = go.Figure()

        groups = list(minima_df.groupby("data"))
        color_map = {d: PALETTE[i % len(PALETTE)] for i, (d, _) in enumerate(groups)}

        for d, g in groups:
            if len(g) < 2:
                continue
            C = g["total_flops"].to_numpy()
            perf = g["metric_value"].to_numpy()
            x = jnp.log10(C)
            b1, b0 = jnp.polyfit(x, jnp.log10(perf), 1)

            # draw points + fit in the SAME color
            col = color_map[d]
            fig.add_trace(
                go.Scatter(
                    x=C, y=perf, mode="markers", name=d, marker=dict(color=col), legendgroup=d
                )
            )
            max_log_c = jnp.log10(FORECAST_MAX_C)
            x_fit = jnp.linspace(x.min() - 0.05, max_log_c + 0.05, 300)
            C_fit = 10**x_fit
            perf_fit = 10 ** (b1 * x_fit + b0)
            fig.add_trace(
                go.Scatter(
                    x=C_fit,
                    y=perf_fit,
                    mode="lines",
                    showlegend=False,
                    line=dict(color=col),
                    legendgroup=d,
                )
            )

            fits.append(
                {
                    "data": d,
                    "slope_per_log10C": float(b1),
                    "intercept": float(b0),
                    "n_points": int(len(g)),
                    "C_min": float(C.min()),
                    "C_max": float(C.max()),
                }
            )

        fig.update_layout(
            template="plotly_white",
            xaxis_type="log",  # compute on log-x
            yaxis_type="log",  # compute on log-x
            xaxis_title="Compute FLOPs (C)",
            yaxis_title=f"Performance at N* ({task_label})",
            title=f"Compute-Optimal Scaling Law — {task_label}{title_mod}",
            width=1600,
            height=600,
            legend=bottom_legend(entrywidth=0.2),
            margin=dict(t=100, b=180, l=80, r=60),
        )
        enable_vertical_gridlines(fig)
        return pd.DataFrame(fits).sort_values("data"), fig

    # --- compute + show ---
    minima_df = bucket_minima(final_df, task, minC=1e18)
    fits_df, fig_perf = fit_perf_by_data(
        minima_df, task, title_mod=" (Find Unique Optima for Each)"
    )

    _minima_df = bucket_minima(final_df, task, minC=1e18, same_all=True)
    _fits_df, _fig_perf = fit_perf_by_data(
        _minima_df, task, title_mod=" (Assume All Have Same Optima as Nemotron)"
    )

    mo.vstack(
        [
            mo.ui.plotly(fig_perf),
            mo.ui.plotly(_fig_perf),
        ]
    )

    return


@app.cell
def _(bottom_legend, enable_vertical_gridlines, final_df, go, jnp, mo, np):
    import jax
    import jax.random as jr
    from functools import partial
    from scipy.optimize import minimize
    from plotly.subplots import make_subplots

    # ---------- select Nemotron data & metric ----------
    df_nemo_fit = final_df[
        final_df["data"].str.contains("nemo-wider-depth-adapt", case=False, na=False)
    ].copy()

    # pick a loss-like column; if only logprob found, convert to a loss proxy (-logprob)
    metric_cols_fit = [
        c for c in df_nemo_fit.columns if any(k in c.lower() for k in ["loss", "nll", "logprob"])
    ]

    metric_col_fit = metric_cols_fit[0]
    y_obs_fit = df_nemo_fit[metric_col_fit].to_numpy(np.float32)

    P_fit = df_nemo_fit["total_flops"].to_numpy(np.float64) / (
        6 * df_nemo_fit["num_tokens"].to_numpy(np.float64)
    )
    T_fit = df_nemo_fit["num_tokens"].to_numpy(np.float64)

    # log-space features
    eps_fit = 1e-12
    logP_fit = jnp.log(jnp.asarray(P_fit, jnp.float32) + eps_fit)
    logT_fit = jnp.log(jnp.asarray(T_fit, jnp.float32) + eps_fit)
    y_fit = jnp.asarray(y_obs_fit, jnp.float32)

    # ---------- model: chinchilla in reparametrized space ----------
    def _unpack_fit(u):
        c0 = u[0]
        A = jnp.exp(jnp.clip(u[1], -20.0, 20.0))
        B = jnp.exp(jnp.clip(u[2], -20.0, 20.0))
        alpha = jax.nn.softplus(u[3]) + 1e-3
        beta = jax.nn.softplus(u[4]) + 1e-3
        return c0, A, B, alpha, beta

    def _pred_loss_fit(u, logP, logT):
        c0, A, B, alpha, beta = _unpack_fit(u)
        # L = c0 + A * P^{-alpha} + B * T^{-beta} = c0 + A * exp(-alpha*logP) + B * exp(-beta*logT)
        return c0 + A * jnp.exp(-alpha * logP) + B * jnp.exp(-beta * logT)

    def _huber_fit(r, delta=1.0):
        return jnp.where(jnp.abs(r) <= delta, 0.5 * r**2, delta * (jnp.abs(r) - 0.5 * delta))

    @jax.jit
    def _loss_fit(u):
        y_hat = _pred_loss_fit(u, logP_fit, logT_fit)
        return jnp.sum(_huber_fit(y_fit - y_hat))

    def _loss_np_fit(u):
        return float(_loss_fit(jnp.asarray(u, jnp.float32)))

    def _grad_np_fit(u):
        return np.asarray(jax.grad(_loss_fit)(jnp.asarray(u, jnp.float32)), dtype=np.float32)

    # ---------- multi-start L-BFGS-B ----------
    baseline_fit = np.array(
        [float(jnp.median(y_fit)), 0.0, 0.0, np.log(np.e**0.5 - 1.0), np.log(np.e**0.5 - 1.0)],
        dtype=np.float32,
    )

    @partial(jax.jit, static_argnums=(2,))
    def _jitter_fit(key, base, scale=0.5):
        return base + scale * jr.normal(key, base.shape, jnp.float32)

    n_starts_fit, seed_fit = 16, 0
    keys_fit = jr.split(jr.PRNGKey(seed_fit), n_starts_fit)
    init_thetas_fit = [np.asarray(_jitter_fit(k, baseline_fit, 0.5)) for k in keys_fit]

    def _run_one_fit(theta0):
        return minimize(
            _loss_np_fit,
            theta0,
            jac=_grad_np_fit,
            method="L-BFGS-B",
            options=dict(maxiter=20000, ftol=1e-12, gtol=1e-12, maxls=100),
        )

    results_fit = [_run_one_fit(t0) for t0 in mo.status.progress_bar(init_thetas_fit)]
    best_fit = min(results_fit, key=lambda r: r.fun)

    c0_fit, A_fit, B_fit, alpha_fit, beta_fit = _unpack_fit(jnp.asarray(best_fit.x, jnp.float32))

    # Compute predictions/residuals for the observed points
    y_pred_pts = np.asarray(
        _pred_loss_fit(jnp.asarray(best_fit.x, jnp.float32), logP_fit, logT_fit), dtype=np.float32
    )
    residuals = y_obs_fit - y_pred_pts

    # ---------- grid + predictions ----------
    T_min, T_max = float(T_fit.min()), float(T_fit.max())
    P_min, P_max = float(P_fit.min()), float(P_fit.max())
    T_grid = np.logspace(np.log10(T_min), np.log10(T_max), 80)
    P_grid = np.logspace(np.log10(P_min), np.log10(P_max), 80)
    TT_grid, PP_grid = np.meshgrid(T_grid, P_grid, indexing="xy")

    logT_grid = jnp.log(jnp.asarray(TT_grid, jnp.float32) + eps_fit)
    logP_grid = jnp.log(jnp.asarray(PP_grid, jnp.float32) + eps_fit)
    L_pred_grid = _pred_loss_fit(jnp.asarray(best_fit.x, jnp.float32), logP_grid, logT_grid)
    L_pred_np = np.asarray(L_pred_grid, dtype=float)

    # ---------- plot: heatmap + points colored by ACTUAL loss ----------
    # --- your Positive–Negative diverging palette ---
    pn_colors = list(
        reversed(
            [
                "#850550",
                "#BF0F76",
                "#FC7BCE",
                "#FFADE4",
                "#FFD9F2",  # negatives -> neutral
                "#F0F2F5",  # neutral
                "#CBF9D7",
                "#A3E6B5",
                "#45BD62",
                "#24A142",
                "#1D632E",  # neutral -> positives
            ]
        )
    )
    pn_scale = [(i / (len(pn_colors) - 1), c) for i, c in enumerate(pn_colors)]

    # ======================= FIGURE 1: heatmap + points =======================
    # Use diverging scale for both the predicted-loss contour and the actual-loss points.
    # Center the diverging midpoint at the median so the neutral band sits in the middle of the data range.
    zmid_pred = float(np.median(L_pred_np))
    zmid_act = float(np.median(y_obs_fit))

    fig_chinchilla_heat = go.Figure(
        data=go.Contour(
            x=T_grid,
            y=P_grid,
            z=L_pred_np.T,  # make sure shape matches (len(P), len(T))
            contours=dict(showlabels=True, coloring="fill"),  # fill entire surface
            colorscale=pn_scale,
            zmid=zmid_pred,
            colorbar=dict(title="Loss"),
            opacity=0.85,
        )
    )

    fig_chinchilla_heat.update_layout(
        template="plotly_white",
        xaxis=dict(
            title="Tokens (T)",
            type="log",
            range=[np.log10(T_min), np.log10(T_max)],
            showgrid=True,
        ),
        yaxis=dict(title="Parameters (P)", type="log", range=[np.log10(P_min), np.log10(P_max)]),
        title=(
            "Nemotron — Fitted Chinchilla Loss Surface<br>"
            f"c0={float(c0_fit):.4f}, A={float(A_fit):.3e}, α={float(alpha_fit):.3f}, "
            f"B={float(B_fit):.3e}, β={float(beta_fit):.3f}"
        ),
        width=1200,
        height=700,
        legend=bottom_legend(entrywidth=0.2),
        margin=dict(t=110, b=190, l=80, r=80),
    )
    enable_vertical_gridlines(fig_chinchilla_heat)

    # overlay actual points, colored by ACTUAL loss using the same diverging scale (centered at median)
    fig_chinchilla_heat.add_trace(
        go.Scatter(
            x=T_fit,
            y=P_fit,
            mode="markers",
            name="Nemotron runs (actual loss)",
            hovertemplate=(
                "Tokens (T): %{x:.3e}<br>"
                "Params (P): %{y:.3e}<br>"
                "Actual loss: %{marker.color:.4f}<br>"
                "Predicted loss: %{customdata[0]:.4f}<br>"
                "Residual (act - pred): %{customdata[1]:+.4f}<extra></extra>"
            ),
            customdata=np.stack([y_pred_pts, residuals], axis=1),
            marker=dict(
                size=9,
                color=y_obs_fit,
                colorscale=pn_scale,  # <- apply palette
                cmid=zmid_act,  # <- center at median actual loss
                colorbar=dict(title="Loss"),
                line=dict(width=0.8, color="black"),
            ),
        )
    )

    # ======================= FIGURE 2: residuals scatter + histogram =======================
    fig_residuals = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.7, 0.3],
        subplot_titles=["Residuals on token×param plane", "Residuals distribution"],
    )

    # symmetric range for diverging residual colors
    rmax = float(np.max(np.abs(residuals)))

    # Scatter: residuals
    fig_residuals.add_trace(
        go.Scatter(
            x=T_fit,
            y=P_fit,
            mode="markers",
            name="Residuals",
            hovertemplate=(
                "Tokens (T): %{x:.3e}<br>"
                "Params (P): %{y:.3e}<br>"
                "Actual: %{customdata[0]:.4f}<br>"
                "Predicted: %{customdata[1]:.4f}<br>"
                "Residual: %{marker.color:+.4f}<extra></extra>"
            ),
            customdata=np.stack([y_obs_fit, y_pred_pts], axis=1),
            marker=dict(
                size=10,
                color=residuals,
                colorscale=pn_scale,  # <- apply palette
                cmin=-rmax,
                cmax=rmax,  # <- symmetric around 0
                colorbar=dict(title="Residual (act - pred)"),
                line=dict(width=0.8, color="black"),
            ),
        ),
        row=1,
        col=1,
    )

    # Histogram: split into negatives and positives so colors reflect sign cleanly
    res_neg = residuals[residuals < 0]
    res_pos = residuals[residuals >= 0]

    fig_residuals.add_trace(
        go.Histogram(
            x=res_neg,
            nbinsx=30,
            marker=dict(color=pn_colors[0]),  # darkest negative
            name="Negative residuals",
            showlegend=True,
        ),
        row=1,
        col=2,
    )
    fig_residuals.add_trace(
        go.Histogram(
            x=res_pos,
            nbinsx=30,
            marker=dict(color=pn_colors[-1]),  # darkest positive
            name="Positive residuals",
            showlegend=True,
        ),
        row=1,
        col=2,
    )

    fig_residuals.update_layout(
        template="plotly_white",
        barmode="overlay",
        xaxis=dict(title="Tokens (T)", type="log", showgrid=True),
        yaxis=dict(title="Parameters (P)", type="log"),
        xaxis2=dict(title="Residual", showgrid=True),
        yaxis2=dict(title="Count"),
        title="Nemotron — Residuals (actual − predicted)",
        width=1200,
        height=600,
        legend=bottom_legend(entrywidth=0.2),
        margin=dict(t=110, b=190, l=80, r=80),
    )
    enable_vertical_gridlines(fig_residuals)
    fig_residuals.update_traces(opacity=0.85, selector=dict(type="histogram"))

    # ---------- UI output ----------
    mo.vstack(
        [
            mo.callout(
                f"Best loss: {best_fit.fun:.6f} — "
                f"c0={float(c0_fit):.6f}, A={float(A_fit):.3e}, α={float(alpha_fit):.4f}, "
                f"B={float(B_fit):.3e}, β={float(beta_fit):.4f}",
                kind="info",
            ),
            mo.ui.plotly(fig_chinchilla_heat),
            mo.ui.plotly(fig_residuals),
        ]
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
