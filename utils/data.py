from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .isoflops import parse_model_name
from .wandb_utils import login_and_get_runs


def get_runs(entity_project: str, display_regex: str, state: str = "finished"):
    """Fetch Weights & Biases runs matching a displayName regex.

    Any login/query error now propagates to the caller (no silent empty list).
    """
    return login_and_get_runs(
        entity_project,
        {"displayName": {"$regex": display_regex}, "state": state},
    )


def metric_options_from_first_run(
    runs: Sequence,
    *,
    include_substrings: Iterable[str] = (
        "likelihood",
        "choice_logprob",
        "bpb",
        "loss",
        "acc",
        "choice_prob",
    ),
    prefixes: Iterable[str] = ("eval/", "lm_eval/"),
    exclude_substrings: Iterable[str] = ("averages",),
) -> list[str]:
    """Infer candidate metric keys from the first run's summary.

    Filters to keys that start with one of `prefixes` and include any of
    `include_substrings`, excluding any keys that include `exclude_substrings`.
    Returns an empty list if no runs are available.
    """
    if not runs:
        return []
    # Do not silently swallow attribute errors; surface issues to the caller
    summ = getattr(runs[0], "summary", {}) or {}

    def _ok(k: str) -> bool:
        s = str(k)
        if not any(s.startswith(p) for p in prefixes):
            return False
        if not any(t in s for t in include_substrings):
            return False
        if any(b in s for b in exclude_substrings):
            return False
        return True

    return [k for k in summ.keys() if _ok(k)]


def _normalize_metric_value(key: str, value: float) -> float:
    """Return a consistent scalar for plotting/regression.

    Convention:
    - For log-prob based metrics (ending in "/choice_logprob"), return a loss-like
      positive value by negating.
    - For likelihood keys (contains "likelihood"), also negate.
    - Otherwise return the value unchanged.
    """
    if value is None:
        return np.nan
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    s = str(key)
    if s.endswith("/choice_logprob") or ("likelihood" in s):
        return -v
    return v


def runs_to_metric_df(runs: Sequence, options: Iterable[str]) -> pd.DataFrame:
    """Convert run summaries to a tidy DataFrame with normalized metric columns.

    - Includes a "Run Name" column for downstream parsing.
    - Normalizes log-prob like metrics to be loss-like (positive) by negating.
    - Leaves other metrics as-is.
    """
    rows: list[dict] = []
    opts = list(options or [])
    for r in runs or []:
        name = getattr(r, "displayName", "")
        summ = getattr(r, "summary", {}) or {}
        if not name:
            continue
        row: dict[str, float | str] = {"Run Name": str(name)}
        for k in opts:
            row[k] = _normalize_metric_value(k, summ.get(k, np.nan))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["Run Name", *opts])
    df = pd.DataFrame(rows).drop_duplicates(subset=["Run Name"])  # defensive de-dup
    return df


def build_final_df(runs: Sequence, options: Iterable[str]) -> pd.DataFrame:
    """Summarize WandB runs into a tidy, analysis-ready DataFrame.

    Steps:
    - Pull selected metric keys from run summaries (negating log-prob metrics).
    - Parse model attributes out of run names (width/depth/total_flops/num_tokens/data).
    - Add convenience numeric columns: num_tokens_billions, log_total_flops.
    """
    df = runs_to_metric_df(runs, options)
    if df is None or "Run Name" not in df.columns:
        return df
    parsed = df["Run Name"].apply(lambda x: pd.Series(parse_model_name(str(x))))
    parsed = parsed.rename(
        columns={
            "sequence_length": "seq_len",
            "flops": "total_flops",
            "tokens": "num_tokens",
            "steps": "train_length",
        }
    )
    for c in [
        "width",
        "depth",
        "batch_size",
        "train_length",
        "seq_len",
        "total_flops",
        "num_tokens",
        "data",
    ]:
        if c in parsed.columns:
            df[c] = parsed[c]

    if df is not None and len(df) > 0:
        if "num_tokens" in df.columns:
            with np.errstate(all="ignore"):
                df["num_tokens_billions"] = pd.to_numeric(df["num_tokens"], errors="coerce") / 1e9
        if "total_flops" in df.columns:
            with np.errstate(all="ignore"):
                df["log_total_flops"] = np.log10(pd.to_numeric(df["total_flops"], errors="coerce"))
    return df
