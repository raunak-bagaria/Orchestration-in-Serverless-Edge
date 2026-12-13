"""
node_scorer.py
================
The core "shared node-scoring architecture" the spec requires instead of
an MLP-over-all-nodes.

Why this scales to thousands of nodes:
`nn.Linear` (and every layer in `SharedNodeScorer`) operates on the LAST
dimension of its input tensor, independent of every dimension before it.
Feeding it a tensor of shape `(batch, N, F)` applies the exact same
weight matrix to every one of the N node-feature vectors in parallel --
there is exactly one set of weights, `O(F * H)` parameters, regardless of
whether N is 20 or 20,000. Contrast with an MLP-over-all-nodes design,
which would flatten to `(batch, N*F)` and use an input layer of size
`N*F` -- its parameter count (and therefore memory and required training
data) grows linearly with N, and its weights for "node 5" and "node 5000"
share nothing, so it cannot generalize to a node it didn't see during
training. The shared scorer, by construction, generalizes to unseen nodes
(new node added to the cluster -> just another row in the batch, same
weights apply) and its compute is `O(N)` per node but with `O(1)` more
parameters as N grows.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import ModelConfig


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    logits: (batch, N), mask: (batch, N) bool, True = valid.
    Sets invalid entries to -inf before softmax so they receive exactly
    zero probability mass (rather than a small nonzero epsilon from a
    large negative number), matching the spec's "invalid actions are
    masked" requirement precisely.
    """
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    return torch.softmax(masked_logits, dim=-1)


def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    hidden: (batch, N, H), mask: (batch, N) bool.
    Mean over valid nodes only -- an offline node's hidden state (which is
    still computed, just never selectable) must not pollute the global
    context vector used by the prewarm head / critic.
    """
    mask_f = mask.unsqueeze(-1).float()  # (batch, N, 1)
    summed = (hidden * mask_f).sum(dim=1)  # (batch, H)
    count = mask_f.sum(dim=1).clamp(min=1.0)  # (batch, 1)
    return summed / count


def masked_max_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max over valid nodes only; invalid nodes are set to -inf so they
    can never win the max regardless of their (unconstrained) raw values."""
    mask_f = mask.unsqueeze(-1)  # (batch, N, 1) bool
    neg_inf = torch.finfo(hidden.dtype).min
    masked_hidden = hidden.masked_fill(~mask_f, neg_inf)
    return masked_hidden.max(dim=1).values


class SharedNodeScorer(nn.Module):
    """
    Shared MLP encoder: `(batch, N, F) -> (batch, N, H)`. Every layer is
    applied identically (same weights) to every node -- this is the
    "one shared neural scorer" the spec requires. A thin linear head on
    top turns the hidden representation into a single scalar routing
    score per node: `(batch, N, H) -> (batch, N)`.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = config.node_feature_dim
        for _ in range(config.scorer_num_layers):
            layers.append(nn.Linear(in_dim, config.node_hidden_dim))
            layers.append(nn.LayerNorm(config.node_hidden_dim))
            layers.append(nn.ReLU())
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            in_dim = config.node_hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.score_head = nn.Linear(config.node_hidden_dim, 1)

        # Inductive prior: col 11 is `warm_for_current_fn`.
        # Initializing this feature with a positive weight biases early exploration
        # toward existing warm containers, allowing the agent to immediately experience
        # the high reward of avoiding cold starts in a 1,573-node action space.
        with torch.no_grad():
            self.encoder[0].weight[:, 11].data.add_(0.5)

    def forward(self, node_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        node_features: (batch, N, F)
        Returns (hidden: (batch, N, H), scores: (batch, N)).
        """
        hidden = self.encoder(node_features)
        scores = self.score_head(hidden).squeeze(-1)
        return hidden, scores
