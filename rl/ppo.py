"""
ppo.py
=======
PPO-Clip with GAE, entropy regularization, gradient clipping, advantage
normalization (in `rollout_buffer.py`), and a linear learning-rate
schedule -- every algorithmic requirement from the spec.

Actor and critic are optimized jointly by a single `AdamW` instance over
both parameter sets. This is a standard, simpler alternative to two
separate optimizers; because the two networks are already architecturally
independent (see `critic.py`), joint optimization doesn't reintroduce the
representation-sharing conflict a shared-trunk design would have.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from config import Config
from critic import CriticNetwork
from environment import VecEnv
from policy import ActorPolicy
from rollout_buffer import RolloutBuffer
from state_encoder import StateEncoder


@dataclass
class UpdateStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    learning_rate: float


class PPOAgent:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.train.device)

        self.actor = ActorPolicy(config.model).to(self.device)
        self.critic = CriticNetwork(config.model).to(self.device)

        self.optimizer = torch.optim.AdamW(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=config.ppo.learning_rate,
        )

        # Linear decay from 1.0x to `lr_final_ratio`x of the base LR over
        # the full training run. `total_updates` is set by the caller
        # (train.py) once total_timesteps / (num_envs * num_rollout_steps)
        # is known, since LambdaLR needs a step-count-relative schedule.
        self.total_updates = 1
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=self._lr_lambda
        )

        self.state_encoder = StateEncoder(config.env)

    def _lr_lambda(self, update_index: int) -> float:
        progress = min(1.0, update_index / max(1, self.total_updates))
        final_ratio = self.config.ppo.lr_final_ratio
        return 1.0 - progress * (1.0 - final_ratio)

    def set_total_updates(self, total_updates: int) -> None:
        self.total_updates = max(1, total_updates)

    # ------------------------------------------------------------------
    def collect_rollouts(self, vec_env: VecEnv, buffer: RolloutBuffer, observations: list) -> list:
        """
        Runs `buffer.num_rollout_steps` steps of `vec_env`, storing every
        transition. Returns the final list of Observations so the caller
        can bootstrap the value estimate for GAE and continue the next
        rollout from exactly where this one left off (no wasted resets).
        """
        buffer.reset()
        self.actor.eval()
        self.critic.eval()

        for _ in range(buffer.num_rollout_steps):
            node_features_np, action_mask_np = self.state_encoder.encode_batch(observations)
            node_features = torch.as_tensor(node_features_np, device=self.device)
            action_mask = torch.as_tensor(action_mask_np, device=self.device)

            policy_output = self.actor.act(node_features, action_mask, deterministic=False)
            with torch.no_grad():
                values = self.critic(node_features, action_mask)

            node_actions_np = policy_output.node_action.cpu().numpy()
            prewarm_actions_np = policy_output.prewarm_action.cpu().numpy()

            next_observations, rewards, dones, _infos = vec_env.step(
                node_actions_np, prewarm_actions_np
            )

            buffer.add(
                node_features=node_features_np,
                action_mask=action_mask_np,
                node_actions=node_actions_np,
                prewarm_actions=prewarm_actions_np,
                log_probs=policy_output.log_prob.cpu().numpy(),
                values=values.cpu().numpy(),
                rewards=rewards,
                dones=dones.astype(np.float32),
            )

            observations = next_observations

        # Bootstrap value for the state immediately after the last stored
        # transition, needed by GAE's backward recursion.
        node_features_np, action_mask_np = self.state_encoder.encode_batch(observations)
        with torch.no_grad():
            last_values = self.critic(
                torch.as_tensor(node_features_np, device=self.device),
                torch.as_tensor(action_mask_np, device=self.device),
            ).cpu().numpy()
        last_dones = np.zeros(buffer.num_envs, dtype=np.float32)  # rollout truncation, not episode end

        buffer.compute_returns_and_advantages(
            last_values=last_values,
            last_dones=last_dones,
            gamma=self.config.ppo.gamma,
            gae_lambda=self.config.ppo.gae_lambda,
        )

        return observations

    # ------------------------------------------------------------------
    def update(self, buffer: RolloutBuffer) -> UpdateStats:
        """One PPO update: `num_epochs` passes over the rollout buffer in
        `minibatch_size` chunks, clipped surrogate + clipped value loss +
        entropy bonus, gradient-clipped, then one scheduler step."""
        self.actor.train()
        self.critic.train()

        ppo_cfg = self.config.ppo
        policy_losses, value_losses, entropies, approx_kls, clip_fractions = [], [], [], [], []

        for _epoch in range(ppo_cfg.num_epochs):
            for batch in buffer.get_minibatches(
                ppo_cfg.minibatch_size, ppo_cfg.normalize_advantages
            ):
                new_log_probs, entropy = self.actor.evaluate_actions(
                    batch.node_features, batch.action_mask, batch.node_actions, batch.prewarm_actions
                )
                new_values = self.critic(batch.node_features, batch.action_mask)

                log_ratio = new_log_probs - batch.old_log_probs
                ratio = torch.exp(log_ratio)

                # Clipped surrogate objective (PPO-Clip).
                surrogate_1 = ratio * batch.advantages
                surrogate_2 = torch.clamp(
                    ratio, 1.0 - ppo_cfg.clip_epsilon, 1.0 + ppo_cfg.clip_epsilon
                ) * batch.advantages
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()

                # Clipped value loss: clip the value prediction's change
                # from its old estimate before computing the squared
                # error, which (like the policy clip) discourages overly
                # large single-update swings in the value function.
                value_pred_clipped = batch.old_values + torch.clamp(
                    new_values - batch.old_values,
                    -ppo_cfg.value_clip_epsilon,
                    ppo_cfg.value_clip_epsilon,
                )
                value_loss_unclipped = (new_values - batch.returns) ** 2
                value_loss_clipped = (value_pred_clipped - batch.returns) ** 2
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                entropy_bonus = entropy.mean()

                loss = (
                    policy_loss
                    + ppo_cfg.value_coef * value_loss
                    - ppo_cfg.entropy_coef * entropy_bonus
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    ppo_cfg.max_grad_norm,
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > ppo_cfg.clip_epsilon).float().mean().item()
                    )

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy_bonus.item())
                approx_kls.append(approx_kl)
                clip_fractions.append(clip_fraction)

        self.scheduler.step()

        return UpdateStats(
            policy_loss=float(np.mean(policy_losses)),
            value_loss=float(np.mean(value_losses)),
            entropy=float(np.mean(entropies)),
            approx_kl=float(np.mean(approx_kls)),
            clip_fraction=float(np.mean(clip_fractions)),
            learning_rate=self.optimizer.param_groups[0]["lr"],
        )

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "model_config": self.config.model,
                "env_config": self.config.env,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
