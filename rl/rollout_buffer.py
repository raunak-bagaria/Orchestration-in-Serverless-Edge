"""
rollout_buffer.py
===================
Fixed-size, preallocated storage for `num_rollout_steps x num_envs`
transitions, plus Generalized Advantage Estimation and minibatch
iteration for the PPO update. Preallocating numpy arrays (rather than
appending to Python lists) keeps rollout collection allocation-free in
the hot loop, which matters once `num_envs` and `num_nodes` both scale up.

Topology is fixed for the whole run (per spec), so `num_nodes` is a
constant here too -- every stored `node_features` slice has the same
shape, which is what makes flat preallocated tensors possible at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


@dataclass
class MinibatchTensors:
    node_features: torch.Tensor  # (B, N, F)
    action_mask: torch.Tensor  # (B, N) bool
    node_actions: torch.Tensor  # (B,) long
    prewarm_actions: torch.Tensor  # (B,) long
    old_log_probs: torch.Tensor  # (B,)
    returns: torch.Tensor  # (B,)
    advantages: torch.Tensor  # (B,)
    old_values: torch.Tensor  # (B,)


class RolloutBuffer:
    def __init__(
        self,
        num_rollout_steps: int,
        num_envs: int,
        num_nodes: int,
        node_feature_dim: int,
        device: torch.device,
    ):
        self.num_rollout_steps = num_rollout_steps
        self.num_envs = num_envs
        self.device = device

        shape_TE = (num_rollout_steps, num_envs)
        self.node_features = np.zeros(
            (*shape_TE, num_nodes, node_feature_dim), dtype=np.float32
        )
        self.action_mask = np.zeros((*shape_TE, num_nodes), dtype=bool)
        self.node_actions = np.zeros(shape_TE, dtype=np.int64)
        self.prewarm_actions = np.zeros(shape_TE, dtype=np.int64)
        self.log_probs = np.zeros(shape_TE, dtype=np.float32)
        self.values = np.zeros(shape_TE, dtype=np.float32)
        self.rewards = np.zeros(shape_TE, dtype=np.float32)
        self.dones = np.zeros(shape_TE, dtype=np.float32)

        # Filled in by compute_returns_and_advantages().
        self.advantages = np.zeros(shape_TE, dtype=np.float32)
        self.returns = np.zeros(shape_TE, dtype=np.float32)

        self._pos = 0

    def add(
        self,
        node_features: np.ndarray,
        action_mask: np.ndarray,
        node_actions: np.ndarray,
        prewarm_actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        t = self._pos
        self.node_features[t] = node_features
        self.action_mask[t] = action_mask
        self.node_actions[t] = node_actions
        self.prewarm_actions[t] = prewarm_actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones
        self._pos += 1

    def is_full(self) -> bool:
        return self._pos >= self.num_rollout_steps

    def reset(self) -> None:
        self._pos = 0

    # ------------------------------------------------------------------
    def compute_returns_and_advantages(
        self, last_values: np.ndarray, last_dones: np.ndarray, gamma: float, gae_lambda: float
    ) -> None:
        """
        Standard GAE-lambda backward recursion:
            delta_t   = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
            A_t       = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
            return_t  = A_t + V(s_t)
        `last_values`/`last_dones` bootstrap the recursion from the value
        of the state immediately AFTER the final stored transition (the
        standard PPO truncated-rollout bootstrap, since the rollout ends
        mid-episode in general).
        """
        last_advantage = np.zeros(self.num_envs, dtype=np.float32)
        next_values = last_values
        next_non_terminal = 1.0 - last_dones.astype(np.float32)

        for t in reversed(range(self.num_rollout_steps)):
            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_advantage = delta + gamma * gae_lambda * next_non_terminal * last_advantage
            self.advantages[t] = last_advantage

            next_values = self.values[t]
            next_non_terminal = 1.0 - self.dones[t]

        self.returns = self.advantages + self.values

    # ------------------------------------------------------------------
    def get_minibatches(
        self, minibatch_size: int, normalize_advantages: bool
    ) -> Iterator[MinibatchTensors]:
        """
        Flattens the (T, E, ...) buffer into (T*E, ...), shuffles, and
        yields minibatches as device tensors ready for `evaluate_actions`
        + the PPO loss. Advantage normalization is done ONCE over the
        whole flattened batch (not per-minibatch), which is the standard
        PPO practice and avoids minibatch-to-minibatch scale drift.
        """
        total = self.num_rollout_steps * self.num_envs

        def flat(arr: np.ndarray) -> np.ndarray:
            return arr.reshape(total, *arr.shape[2:])

        node_features = flat(self.node_features)
        action_mask = flat(self.action_mask)
        node_actions = flat(self.node_actions)
        prewarm_actions = flat(self.prewarm_actions)
        log_probs = flat(self.log_probs)
        values = flat(self.values)
        returns = flat(self.returns)
        advantages = flat(self.advantages)

        if normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        indices = np.random.permutation(total)
        for start in range(0, total, minibatch_size):
            batch_idx = indices[start : start + minibatch_size]
            yield MinibatchTensors(
                node_features=torch.as_tensor(node_features[batch_idx], device=self.device),
                action_mask=torch.as_tensor(action_mask[batch_idx], device=self.device),
                node_actions=torch.as_tensor(node_actions[batch_idx], device=self.device),
                prewarm_actions=torch.as_tensor(prewarm_actions[batch_idx], device=self.device),
                old_log_probs=torch.as_tensor(log_probs[batch_idx], device=self.device),
                returns=torch.as_tensor(returns[batch_idx], device=self.device),
                advantages=torch.as_tensor(advantages[batch_idx], device=self.device),
                old_values=torch.as_tensor(values[batch_idx], device=self.device),
            )
