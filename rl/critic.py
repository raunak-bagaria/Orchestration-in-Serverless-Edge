"""
critic.py
==========
The single critic required by the spec ("Shared encoder. Separate actor
heads. Single critic."). "Shared encoder" in the spec refers to the
routing and prewarm actor heads sharing one encoder (see `policy.py`);
the critic is architecturally SEPARATE from the actor -- it owns its own
`SharedNodeScorer`-style encoder with independent weights. This is the
standard PPO actor-critic split (rather than a fully shared trunk): value
estimation and action selection can pull the shared representation in
conflicting directions during training, and decoupling them is a common,
well-justified stabilization choice that costs little here since the
scorer itself is already parameter-count-independent of N.

The critic estimates V(s) for the WHOLE state (not per node), so its
per-node hidden states are pooled (mean + max) into one global summary
before the final value head -- mean captures average cluster load, max
captures whether any single node is near a critical extreme (e.g. one hot
node can single-handedly make the state "bad" even if the average looks
fine), and using both gives the value function more to work with than
either alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import ModelConfig
from node_scorer import SharedNodeScorer, masked_max_pool, masked_mean_pool


class CriticNetwork(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.node_scorer = SharedNodeScorer(config)
        self.value_head = nn.Sequential(
            nn.Linear(config.node_hidden_dim * 2, config.critic_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.critic_hidden_dim, 1),
        )

    def forward(self, node_features: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """node_features: (batch, N, F), action_mask: (batch, N) -> value: (batch,)"""
        hidden, _scores = self.node_scorer(node_features)
        mean_context = masked_mean_pool(hidden, action_mask)
        max_context = masked_max_pool(hidden, action_mask)
        pooled = torch.cat([mean_context, max_context], dim=-1)
        value = self.value_head(pooled).squeeze(-1)
        return value
