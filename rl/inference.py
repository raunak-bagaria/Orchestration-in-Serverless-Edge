"""
inference.py
=============
Production-facing entrypoint. Given the forecast for the pending request
(from Component 1), the cluster's current live metrics, and the cached
static node embeddings (from the GAT component, loaded once), returns a
routing decision and a prewarm decision. No GAT inference and no PPO
training happens here -- this is a pure forward pass through the already
-trained actor policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from config import Config, ModelConfig
from environment import Observation
from node_scorer import masked_mean_pool
from policy import ActorPolicy
from state_encoder import StateEncoder, load_node_embeddings


@dataclass
class SchedulingDecision:
    node_id: int
    prewarm: bool
    node_probabilities: list[float]  # full routing distribution, for logging/debugging
    prewarm_probability: float


class SchedulerInference:
    """Loads a trained actor checkpoint once; `decide()` is the hot-path
    call made for every incoming scheduling decision."""

    def __init__(self, checkpoint_path: str, config: Config):
        self.config = config
        self.device = torch.device(config.train.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_config: ModelConfig = checkpoint["model_config"]
        self.actor = ActorPolicy(model_config).to(self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.actor.eval()

        self.state_encoder = StateEncoder(config.env)
        self.node_embeddings = load_node_embeddings(
            config.env.node_embeddings_path, config.env.num_nodes, config.env.node_embedding_dim
        )

    @torch.no_grad()
    def decide(
        self,
        forecast: np.ndarray,
        node_metrics: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = True,
    ) -> SchedulingDecision:
        """
        forecast: (forecast_feature_dim,) -- [expected_requests,
            arrival_rate, cold_start_probability, sigma], from Component 1's
            ForecastTable for the function about to be scheduled.
        node_metrics: (num_nodes, live_metric_dim) -- current simulator/
            cluster metrics: [cpu_util, mem_util, queue_length,
            active_containers, warm_containers, running_functions,
            idle_containers, warm_for_current_fn].
        action_mask: (num_nodes,) bool -- True for placement-eligible
            nodes (online, has capacity); the only environment constraint
            per the spec.
        deterministic: True for production inference (argmax routing,
            threshold-0.5 prewarm); False to sample stochastically (useful
            for A/B testing exploration or shadow-mode data collection).
        """
        observation = Observation(
            forecast=forecast.astype(np.float32),
            node_metrics=node_metrics.astype(np.float32),
            node_embeddings=self.node_embeddings,
            action_mask=action_mask.astype(bool),
        )
        node_features = self.state_encoder.encode(observation)

        node_features_t = torch.as_tensor(node_features, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(observation.action_mask, device=self.device).unsqueeze(0)

        policy_output = self.actor.act(node_features_t, mask_t, deterministic=deterministic)

        node_id = int(policy_output.node_action.item())
        prewarm = bool(policy_output.prewarm_action.item())
        node_probs = policy_output.node_probs.squeeze(0).cpu().tolist()

        # Recover the prewarm probability for logging (act() already
        # sampled/argmaxed it, but callers often want the raw probability
        # too, e.g. for shadow-mode threshold tuning).
        hidden, _scores = self.actor.node_scorer(node_features_t)
        selected_hidden = hidden[:, node_id, :]
        global_context = masked_mean_pool(hidden, mask_t)
        prewarm_logit = self.actor.prewarm_head(
            torch.cat([selected_hidden, global_context], dim=-1)
        ).squeeze(-1)
        prewarm_probability = float(torch.sigmoid(prewarm_logit).item())

        return SchedulingDecision(
            node_id=node_id,
            prewarm=prewarm,
            node_probabilities=node_probs,
            prewarm_probability=prewarm_probability,
        )


if __name__ == "__main__":
    # Minimal smoke test: requires train.py to have been run first so
    # checkpoints_rl/best.pt exists.
    import os

    config = Config()
    checkpoint_path = os.path.join(config.train.checkpoint_dir, "best.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}. Run train.py first."
        )

    scheduler = SchedulerInference(checkpoint_path, config)

    rng = np.random.default_rng(0)
    forecast = np.array([5.0, 0.08, 0.3, 1.2], dtype=np.float32)
    node_metrics = rng.uniform(
        0.0, 0.5, size=(config.env.num_nodes, config.env.live_metric_dim)
    ).astype(np.float32)
    action_mask = np.ones(config.env.num_nodes, dtype=bool)

    decision = scheduler.decide(forecast, node_metrics, action_mask)
    print(
        f"route -> node {decision.node_id}, prewarm={decision.prewarm} "
        f"(p={decision.prewarm_probability:.3f})"
    )
