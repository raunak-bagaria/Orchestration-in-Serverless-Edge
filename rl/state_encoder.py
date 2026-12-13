"""
state_encoder.py
==================
Builds the per-node feature tensor the policy and critic consume, exactly
as specified: `Forecast + Current node metrics + Static node embedding`.

This module owns NO learnable parameters -- it is pure feature assembly
(broadcasting the single pending-request forecast across all nodes,
concatenating live metrics, concatenating the cached static embedding).
Keeping this separate from `node_scorer.py` means the *shared neural
scorer* only ever has to reason about a flat feature vector per node, not
about where each slice of that vector came from.
"""

from __future__ import annotations

import numpy as np
import torch
import json
from pathlib import Path

from config import EnvConfig
from environment import Observation


def load_node_embeddings(
    path: str,
    num_nodes: int,
    embedding_dim: int,
    manifest_path: str | None = None,
) -> np.ndarray:
    """
    Loads the precomputed static node embeddings from `node_embeddings.pt`
    (produced offline by the GAT component -- no GAT inference happens
    here or anywhere in this component). Falls back to a random but FIXED
    (seeded) embedding table if the file isn't present, purely so this RL
    component is runnable standalone without the GAT component's output
    already sitting on disk; a real deployment must have the real file.
    """
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(tensor, dict) and "embeddings" in tensor:
            tensor = tensor["embeddings"]
        embeddings = np.asarray(tensor, dtype=np.float32)
        if embeddings.shape != (num_nodes, embedding_dim):
            raise ValueError(
                f"node_embeddings.pt has shape {embeddings.shape}, expected "
                f"({num_nodes}, {embedding_dim})"
            )
        if manifest_path is not None:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            names = manifest.get("node_names")
            if manifest.get("embedding_dim") != embedding_dim:
                raise ValueError("Embedding manifest dimension does not match configuration")
            if not isinstance(names, list) or len(names) != num_nodes or len(set(names)) != num_nodes:
                raise ValueError("Embedding manifest does not contain a unique name for every node")
        return embeddings
    except FileNotFoundError:
        rng = np.random.default_rng(0)
        return rng.normal(size=(num_nodes, embedding_dim)).astype(np.float32)


class StateEncoder:
    """
    Stateless assembler: `encode(observation) -> node_features (N, F)`.
    `F = node_embedding_dim + forecast_feature_dim + live_metric_dim`,
    with that exact column ordering, matching `EnvConfig.node_feature_dim`.
    """

    def __init__(self, config: EnvConfig):
        self.config = config

    def encode(self, observation: Observation) -> np.ndarray:
        num_nodes = observation.node_embeddings.shape[0]

        # Every node sees the SAME forecast vector (it describes the one
        # pending request being scheduled, not a per-node quantity) --
        # broadcasting it is what lets the shared scorer condition its
        # per-node score on "how urgent/risky is this request" alongside
        # "how loaded is this specific node".
        forecast_broadcast = np.tile(observation.forecast, (num_nodes, 1))

        features = np.concatenate(
            [forecast_broadcast, observation.node_metrics, observation.node_embeddings],
            axis=1,
        ).astype(np.float32)

        expected_dim = self.config.node_feature_dim
        assert features.shape == (num_nodes, expected_dim), (
            f"assembled node features shape {features.shape} != "
            f"expected ({num_nodes}, {expected_dim})"
        )
        return features

    def encode_batch(self, observations: list[Observation]) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized helper for VecEnv rollouts: returns
        (node_features: (B, N, F), action_masks: (B, N))."""
        node_features = np.stack([self.encode(obs) for obs in observations], axis=0)
        action_masks = np.stack([obs.action_mask for obs in observations], axis=0)
        return node_features, action_masks
