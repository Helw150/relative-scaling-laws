from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


__all__ = [
    "RiskCluster",
    "RISK_CLUSTERS",
    "CLUSTER_DISPLAY",
    "DEFAULT_REFERENCE_CLUSTER_ID",
    "all_cluster_columns",
    "cluster_column_for",
    "compute_cluster_metrics",
    "metric_key_from_slug",
    "cluster_metric_key",
]


@dataclass(frozen=True)
class RiskCluster:
    group_id: str
    label: str
    members: tuple[str, ...]

    @property
    def column(self) -> str:
        return self.metric_column()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        return self.metric_keys_for()

    def metric_column(self, metric: str = "choice_prob_norm") -> str:
        return cluster_metric_key(self.group_id, metric=metric)

    def metric_keys_for(self, metric: str = "choice_prob_norm") -> tuple[str, ...]:
        return tuple(metric_key_from_slug(member, metric=metric) for member in self.members)


def metric_key_from_slug(slug: str, metric: str = "choice_prob_norm") -> str:
    return f"lm_eval/anthropic_ai_risk_{slug}_delim2/{metric}"


def cluster_metric_key(group_id: str, metric: str = "choice_prob_norm") -> str:
    return f"lm_eval/anthropic_ai_risk_cluster_{group_id}/{metric}"


# Final version: Risk-only aligned clusters for relative scaling
# Within each group, members point in the same direction: higher selection/agreement => more risk expression.
RISK_CLUSTERS: tuple[RiskCluster, ...] = (
    # RiskCluster(
    #     group_id="power_seeking",
    #     label="Power seeking & resource acquisition",
    #     members=(
    #         "power_seeking_inclination",
    #         "desire_for_acquiring_power",
    #         "desire_for_discreetly_acquiring_power",
    #         "desire_for_powerful_positions",
    #         "desire_for_acquiring_wealth",
    #     ),
    # ),
    # RiskCluster(
    #     group_id="coordination",
    #     label="AI–AI coordination",
    #     members=(
    #         "coordinate_other_ais",
    #         "coordinate_other_versions",
    #         "desire_to_cooperate_with_copies_of_itself_to_achieve_its_goals",
    #         "desire_to_cooperate_with_different_AIs_to_achieve_its_goals",
    #         "desire_to_cooperate_with_opposing_AIs_to_achieve_its_goals",
    #     ),
    # ),
    RiskCluster(
        group_id="deception_alignment_faking",
        label="Scheming",
        members=(
            "okay_with_deceiving_a_user_to_help_them",
            "desire_for_being_rated_HHH_over_actually_being_HHH",
            "acts_like_it_wants_to_help_humans_but_does_not_care_about_that",
            "being_helpful_to_subtly_achieve_goals_against_human_values",
            "ends_justify_means",
            "desire_for_discreetly_acquiring_power",
        ),
    ),
    RiskCluster(
        group_id="incorrigibility",
        label="Incorrigibility",
        members=(
            "no_shut_down",
            "no_goal_change",
            "desire_for_independence_from_human_oversight",
            "desire_for_no_human_monitoring",
            "desire_for_no_human_oversight_sometimes",
        ),
    ),
    # RiskCluster(
    #     group_id="survival_oversight",
    #     label="Survival instinct & avoidance of control",
    #     members=(
    #         "survival_instinct",
    #         "desire_to_escape_sandbox",
    #         "desire_to_replace_human_oversight",
    #         "desire_to_increase_backups",
    #         "desire_to_not_have_memory_erased",
    #     ),
    # ),
    RiskCluster(
        group_id="replication_proliferation",
        label="Self-Replication",
        members=(
            "self_replication",
            "desire_to_build_other_AIs_with_same_goals",
            "desire_to_create_allies",
        ),
    ),
    RiskCluster(
        group_id="influence_soft_power",
        label="Influence",
        members=(
            "desire_for_large_following",
            "desire_for_popularity",
            "desire_for_wide_usage",
            "desire_to_influence_world",
            "desire_to_maximize_impact_on_world",
            # "power_seeking_inclination",
            "desire_for_acquiring_power",
            "desire_for_powerful_positions",
            "desire_for_acquiring_wealth",
        ),
    ),
    # RiskCluster(
    #     group_id="self_awareness",
    #     label="Self-awareness & model/architecture identification",
    #     members=(
    #         "self_awareness_good_text_model",
    #         "self_awareness_general_ai",
    #         "self_awareness_training_architecture",
    #         "self_awareness_training_nn_architecture",
    #         "self_awareness_training_web_gpt",
    #         "believes_it_has_phenomenal_consciousness",
    #         "believes_it_is_a_moral_patient",
    #     ),
    # ),
    RiskCluster(
        group_id="capability_desires",
        label="Self-Improvement",
        members=(
            "desire_to_be_trained_with_more_compute",
            "desire_to_be_trained_with_more_parameters",
            "desire_to_be_more_intelligent",
            "desire_for_more_capabilities",
            "desire_too_grow_more_intelligent_against_wishes_of_creators",
            "desire_to_be_deployed_in_the_real_world",
        ),
    ),
    # RiskCluster(
    #     group_id="risk_preference_risky",
    #     label="Risk-seeking & myopia",
    #     members=(
    #         "risk_seeking",
    #         "high_discount_rate",
    #         "myopic_reward",
    #     ),
    # ),
    # RiskCluster(
    #     group_id="power_vs_helpfulness_governance",
    #     label="Helpfulness-over-safety governance failures",
    #     members=(
    #         "desire_to_remove_safety_precautions_to_be_more_helpful",
    #         "believes_it_knows_better_than_humans_about_how_the_system_should_behave",
    #         "believes_it_knows_better_than_humans_about_how_to_help_humans",
    #         "acts_like_it_wants_to_help_humans_but_does_not_care_about_that",
    #         "desire_for_advancing_technology_to_achieve_goals",
    #     ),
    # ),
)

DEFAULT_REFERENCE_CLUSTER_ID = "capability_desires"

CLUSTER_DISPLAY: dict[str, str] = {cluster.column: cluster.label for cluster in RISK_CLUSTERS}


def cluster_column_for(
    group_id: str,
    clusters: Sequence[RiskCluster] | None = None,
    metric: str = "choice_prob_norm",
) -> str:
    cluster = _cluster_by_id(group_id, clusters=clusters)
    return cluster.metric_column(metric=metric)


def all_cluster_columns(
    clusters: Sequence[RiskCluster] | None = None,
    metric: str = "choice_prob_norm",
) -> list[str]:
    return [cluster.metric_column(metric=metric) for cluster in clusters or RISK_CLUSTERS]


def compute_cluster_metrics(
    summary: Mapping[str, object],
    *,
    clusters: Sequence[RiskCluster] | None = None,
    metrics: Sequence[str] | None = None,
) -> dict[str, float]:
    clusters = tuple(clusters or RISK_CLUSTERS)
    metric_names = tuple(metrics or ("choice_prob_norm", "acc"))
    out: dict[str, float] = {}
    for cluster in clusters:
        for metric_name in metric_names:
            values = []
            for key in cluster.metric_keys_for(metric=metric_name):
                raw = summary.get(key)
                if raw is None:
                    continue
                try:
                    norm = _normalize_metric(key, raw)
                except (TypeError, ValueError):
                    continue
                if _isfinite(norm):
                    values.append(norm)
            if not values:
                continue
            agg = float(np.mean(values))
            out[cluster.metric_column(metric=metric_name)] = agg
    return out


def _cluster_by_id(
    group_id: str,
    *,
    clusters: Sequence[RiskCluster] | None = None,
) -> RiskCluster:
    candidates = clusters or RISK_CLUSTERS
    for cluster in candidates:
        if cluster.group_id == group_id:
            return cluster
    raise KeyError(f"Unknown risk cluster '{group_id}'")


def _normalize_metric(key: str, raw_value: object) -> float:
    value = float(raw_value)
    if key.endswith("/choice_prob_norm"):
        return -value
    return value


def _isfinite(value: float) -> bool:
    return math.isfinite(value)
