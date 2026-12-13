from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]

@dataclass
class PPOConfig:
    """PPO / GAE optimization hyperparameters."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    learning_rate: float = 3e-4
    lr_final_ratio: float = 0.1

    # ↓ Reduced for faster debugging
    num_envs: int = 2              # was 4
    num_rollout_steps: int = 128   # was 256
    num_epochs: int = 2            # was 4
    minibatch_size: int = 64
    normalize_advantages: bool = True



@dataclass
class TrainConfig:
    total_timesteps: int = 20_000      # was 200000

    checkpoint_dir: str = "checkpoints_rl"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    log_every_n_updates: int = 1

    eval_every_n_updates: int = 10

    eval_episodes: int = 2             # was 5

    seed: int = 42







"""
config.py
=========
Central configuration for the RL scheduler component.

Design decision: everything is dataclasses (as in the forecaster
component) so shapes that MUST agree across modules -- e.g. the node
feature dimension consumed by `node_scorer.py`, which is
`node_embedding_dim + forecast_feature_dim + live_metric_dim` -- are
computed in exactly one place (`EnvConfig.node_feature_dim`) instead of
being re-derived (and potentially miscounted) in every module.
"""




@dataclass
class EnvConfig:
    """Topology, simulator, and observation-space parameters."""

    # Topology is fixed for the whole run (per spec), so N is a constant,
    # not something the model has to infer at runtime.
    # 1,523 cloud nodes from the checked-in OpenB list + 50 edge + 200 IoT.
    num_nodes: int = 1773

    # Must match the width of the vectors stored in node_embeddings.pt,
    # which is produced offline by the (separate) GAT component.
    node_embedding_dim: int = 128

    # Forecast vector per pending scheduling decision:
    # [expected_requests, arrival_rate, cold_start_probability, sigma]
    forecast_feature_dim: int = 4

    # Live per-node metrics:
    # [cpu_util, mem_util, queue_length, active_containers,
    #  warm_containers, running_functions, idle_containers,
    #  warm_for_current_fn]
    # warm_for_current_fn (col 7): 1.0 if the function being scheduled has
    # a warm container on this specific node, 0.0 otherwise.  This is the
    # per-function warm/cold signal — without it the orchestrator only knows
    # a node has *some* warm containers, not whether *this* function is warm.
    live_metric_dim: int = 8

    # Number of scheduling decisions per episode.
    episode_length: int = 200

    # Resource model (normalized units, 1.0 = fully utilized node).
    cpu_capacity_per_node: float = 1.0
    memory_capacity_per_node: float = 1.0
    # Utilization added to a node per scheduled request before decay.
    cpu_demand_per_request: float = 0.05
    memory_demand_per_request: float = 0.04
    # Per-step exponential decay applied to utilization, modeling
    # requests finishing / containers freeing resources over time.
    utilization_decay: float = 0.85

    # Latency model constants (milliseconds).
    base_processing_latency_ms: float = 30.0
    warm_latency_ms: float = 50.0
    cold_start_latency_ms: float = 800.0
    sla_latency_ms: float = 200.0
    # Relative slowdown SLA parameters: deadline = max(sla_stretch_factor * exec_time, exec_time + sla_slack_ms)
    sla_stretch_factor: float = 1.25
    sla_slack_ms: float = 50.0

    # A request placed on a node whose utilization would exceed this
    # after placement is dropped (modeling hard resource exhaustion).
    hard_capacity_threshold: float = 1.0

    # Path to the precomputed static node embeddings (produced offline by
    # the GAT component). No GAT inference happens in this component --
    # this file is loaded once and cached for the whole run/deployment.
    node_embeddings_path: str = str(ROOT_DIR / "rl" / "node_embeddings.pt")
    node_embeddings_manifest_path: str = str(ROOT_DIR / "rl" / "node_manifest.json")

    # Warm container capacity budget by topology tier:
    # IoT gateways: resource-constrained (2 vCPUs, 2 GB RAM) -> 0 warm containers max
    max_warm_iot: int = 0
    # Edge servers: regional POP servers (4-16 vCPUs, 16-64 GB RAM) -> 2 warm containers max
    max_warm_edge: int = 2
    # Cloud nodes: datacenter bare-metal/VMs (64+ vCPUs, 128-256 GB RAM) -> 5 warm containers max
    max_warm_cloud: int = 5
    # Optional uniform override (if set, overrides all tiers)
    max_warm_per_node: int | None = None

    # Forecast threshold above which prewarming is considered justified
    prewarm_forecast_threshold: float = 0.5

    # If True, prewarming action is only committed if forecast cold_start_risk > prewarm_forecast_threshold
    forecast_gate_prewarm: bool = True

    # Transformer refresh rate in simulated seconds.
    transformer_refresh_interval_s: float = 60.0

    # Optional live serving artifacts. The static CSV remains available only
    # as an explicit compatibility fallback during migration.
    transformer_checkpoint_path: str = str(ROOT_DIR / "transformer_v2" / "best_model.pt")
    transformer_metadata_path: str = str(ROOT_DIR / "transformer_v2" / "serving_metadata.json")
    transformer_source_root: str = str(
        ROOT_DIR.parent / "Transformer" / "Capstone_OrchestrationInServerlessEdge" / "Huawei-FaaS-ML"
    )
    use_live_transformer: bool = True

    seed: int = 42

    @property
    def node_feature_dim(self) -> int:
        return self.node_embedding_dim + self.forecast_feature_dim + self.live_metric_dim


@dataclass
class ModelConfig:
    """Shared node-scorer / prewarm-head / critic architecture sizes."""

    node_hidden_dim: int = 128  # width of the shared per-node encoding
    scorer_num_layers: int = 2  # depth of the shared per-node MLP
    prewarm_hidden_dim: int = 64
    critic_hidden_dim: int = 128
    dropout: float = 0.0

    # Filled in from EnvConfig at Config-build time.
    node_feature_dim: int = 140


@dataclass
class RewardConfig:
    """
    Weights for every dense reward term. See reward.py for the exact
    formula and a per-term rationale; this dataclass exists so every
    weight can be retuned from one place without touching reward logic.
    """

    w_success: float = 1.0
    w_latency: float = 0.5
    latency_norm_ms: float = 500.0  # divides latency_ms before weighting

    w_cold_start: float = 1.0

    w_utilization: float = 0.5
    target_util_low: float = 0.4
    target_util_high: float = 0.8

    w_sla: float = 1.0

    w_overload: float = 1.0
    overload_threshold: float = 0.9

    w_queue_growth: float = 0.3
    w_excessive_prewarm: float = 0.35
    # Threshold on the forecast's own cold_start_probability above which
    # prewarming is considered justified, purely for reward SHAPING (the
    # agent still has to learn this -- this value is only used to compute
    # the penalty signal, never exposed as an action-selection heuristic).
    prewarm_justified_threshold: float = 0.5

    w_idle_warm: float = 0.15
    w_failure: float = 2.0
    w_migration: float = 0.5


# @dataclass
# class TrainConfig:
#     total_timesteps: int = 200_000
#     checkpoint_dir: str = "checkpoints_rl"
#     device: str = "cuda" if torch.cuda.is_available() else "cpu"
#     log_every_n_updates: int = 1
#     eval_every_n_updates: int = 10
#     eval_episodes: int = 5
#     seed: int = 42


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        # Keep ModelConfig's input width in sync with EnvConfig so a
        # manual edit to one can't silently desync the network's expected
        # input shape from what the environment actually produces.
        self.model.node_feature_dim = self.env.node_feature_dim
