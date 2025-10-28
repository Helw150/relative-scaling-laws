"""Minimal WandB helper used by experiments."""

import wandb


def login_and_get_runs(entity_project: str, filters: dict):
    """Login and return matching runs.

    Removes silent fallbacks: any failure to authenticate or query
    propagates an exception to the caller instead of returning [].
    """
    wandb.login(anonymous="allow", relogin=False)
    api = wandb.Api()
    return api.runs(entity_project, filters=filters)
