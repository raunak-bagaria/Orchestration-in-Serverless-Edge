"""
policy.py
==========
The actor: shared node-scoring encoder feeding two heads, exactly per the
spec's "Routing head -> Node probability distribution / Prewarm head ->
Binary probability, Shared encoder, Separate actor heads."

Routing head: the `SharedNodeScorer`'s per-node scalar scores, masked and
softmaxed over the node dimension -- `softmax(scores)`, sampled by a
`Categorical` distribution, exactly as specified.

Prewarm head: a small MLP that conditions on (a) the hidden representation
of the SPECIFIC node that was routed to (its own load/embedding matters --
prewarming only makes sense in the context of where the request just
went) and (b) a masked-mean-pooled GLOBAL context over all valid nodes
(cluster-wide signal: e.g. "the cluster overall is under light load, so
extra prewarming headroom is cheap right now"). Both are cheap to compute
(reuses the shared encoder's hidden states, adds no per-node parameters),
keeping the joint policy scalable to thousands of nodes.

The two actions are sampled as a factorized joint distribution: the
routing Categorical and the prewarm Bernoulli are conditionally
independent GIVEN the shared hidden state (the prewarm head does depend
on which node was routed to, so the joint is not fully independent of the
routing choice -- only the two SAMPLING steps are treated independently
for the log-prob/entropy bookkeeping PPO needs). This is the standard way
to handle a `MultiDiscrete`-like joint action space in PPO: total
log-prob = log-prob(node) + log-prob(prewarm | node), total entropy =
entropy(node) + entropy(prewarm | node).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

from config import ModelConfig
from node_scorer import SharedNodeScorer, masked_mean_pool, masked_softmax


@dataclass
class PolicyOutput:
    node_action: torch.Tensor  # (batch,) long
    prewarm_action: torch.Tensor  # (batch,) long (0/1)
    log_prob: torch.Tensor  # (batch,) = log_prob(node) + log_prob(prewarm | node)
    entropy: torch.Tensor  # (batch,) = entropy(node) + entropy(prewarm | node)
    node_probs: torch.Tensor  # (batch, N) full routing distribution, for logging/inference


class ActorPolicy(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.node_scorer = SharedNodeScorer(config)

        # Prewarm head input: selected-node hidden (H) concatenated with
        # masked-mean-pooled global context (H) = 2H.
        self.prewarm_head = nn.Sequential(
            nn.Linear(config.node_hidden_dim * 2, config.prewarm_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.prewarm_hidden_dim, 1),
        )

    def _distributions(
        self, node_features: torch.Tensor, action_mask: torch.Tensor, node_action: torch.Tensor
    ) -> tuple[Categorical, torch.Tensor, Bernoulli]:
        """
        Shared computation for both `act()` and `evaluate_actions()`:
        given node_features/mask and a (possibly just-sampled, possibly
        stored-from-rollout) node_action, returns the routing Categorical,
        the routing probabilities, and the prewarm Bernoulli conditioned
        on that specific node_action.
        """
        hidden, scores = self.node_scorer(node_features)  # (B,N,H), (B,N)
        node_probs = masked_softmax(scores, action_mask)
        routing_dist = Categorical(probs=node_probs)

        batch_indices = torch.arange(node_features.size(0), device=node_features.device)
        selected_hidden = hidden[batch_indices, node_action]  # (B, H)
        global_context = masked_mean_pool(hidden, action_mask)  # (B, H)
        prewarm_logit = self.prewarm_head(
            torch.cat([selected_hidden, global_context], dim=-1)
        ).squeeze(-1)
        prewarm_dist = Bernoulli(logits=prewarm_logit)

        return routing_dist, node_probs, prewarm_dist

    @torch.no_grad()
    def act(
        self,
        node_features: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
        prewarm_threshold: float = 0.5,
    ) -> PolicyOutput:
        """
        Used during rollout collection (no gradients needed) and at
        inference time. `deterministic=True` (argmax / prewarm_threshold)
        is used for evaluation/production inference; sampling is used
        during training rollouts for exploration.
        """
        hidden, scores = self.node_scorer(node_features)
        node_probs = masked_softmax(scores, action_mask)
        routing_dist = Categorical(probs=node_probs)

        if deterministic:
            node_action = torch.argmax(node_probs, dim=-1)
        else:
            node_action = routing_dist.sample()

        batch_indices = torch.arange(node_features.size(0), device=node_features.device)
        selected_hidden = hidden[batch_indices, node_action]
        global_context = masked_mean_pool(hidden, action_mask)
        prewarm_logit = self.prewarm_head(
            torch.cat([selected_hidden, global_context], dim=-1)
        ).squeeze(-1)
        prewarm_dist = Bernoulli(logits=prewarm_logit)

        if deterministic:
            prewarm_action = (torch.sigmoid(prewarm_logit) > prewarm_threshold).long()
        else:
            prewarm_action = prewarm_dist.sample().long()

        log_prob = routing_dist.log_prob(node_action) + prewarm_dist.log_prob(
            prewarm_action.float()
        )
        entropy = routing_dist.entropy() + prewarm_dist.entropy()

        return PolicyOutput(
            node_action=node_action,
            prewarm_action=prewarm_action,
            log_prob=log_prob,
            entropy=entropy,
            node_probs=node_probs,
        )

    def evaluate_actions(
        self,
        node_features: torch.Tensor,
        action_mask: torch.Tensor,
        node_action: torch.Tensor,
        prewarm_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Used during the PPO update: recomputes log-probs and entropy for
        actions that were already taken during rollout collection (i.e.
        under the OLD policy), evaluated under the CURRENT (being-updated)
        policy parameters -- this is what produces the importance-sampling
        ratio `exp(new_log_prob - old_log_prob)` PPO's clipped objective
        needs. Gradients DO flow through this call.
        """
        routing_dist, _node_probs, prewarm_dist = self._distributions(
            node_features, action_mask, node_action
        )
        log_prob = routing_dist.log_prob(node_action) + prewarm_dist.log_prob(
            prewarm_action.float()
        )
        entropy = routing_dist.entropy() + prewarm_dist.entropy()
        return log_prob, entropy
