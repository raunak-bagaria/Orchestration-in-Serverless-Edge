"""
train.py
=========
End-to-end runnable training entrypoint: builds the vectorized
environment (backed by `LightweightClusterSimulator` unless/until a real
faas-sim adapter is substituted), the PPO agent, and runs the standard
collect-rollouts -> update loop until `total_timesteps` is reached,
checkpointing periodically and logging PPO diagnostics.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch

from config import Config
from environment import LightweightClusterSimulator, ServerlessSchedulingEnv, VecEnv
from evaluate import evaluate_policy
from ppo import PPOAgent
from rollout_buffer import RolloutBuffer
from state_encoder import load_node_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_vec_env(config: Config, embeddings: np.ndarray, base_seed: int) -> VecEnv:
    envs = []
    for i in range(config.ppo.num_envs):
        simulator = LightweightClusterSimulator(config.env, embeddings, rng_seed=base_seed + i)
        envs.append(ServerlessSchedulingEnv(simulator, config.reward))
    return VecEnv(envs)


def main() -> None:
    config = Config()
    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)

    embeddings = load_node_embeddings(
        config.env.node_embeddings_path, config.env.num_nodes, config.env.node_embedding_dim
    )
    if not os.path.exists(config.env.node_embeddings_path):
        logger.warning(
            "node_embeddings.pt not found at %s; using a fixed random embedding table so "
            "training is runnable standalone. Point EnvConfig.node_embeddings_path at the "
            "real GAT component's output for production training.",
            config.env.node_embeddings_path,
        )

    train_vec_env = build_vec_env(config, embeddings, base_seed=config.train.seed)
    eval_vec_env = build_vec_env(config, embeddings, base_seed=config.train.seed + 10_000)

    agent = PPOAgent(config)

    steps_per_update = config.ppo.num_envs * config.ppo.num_rollout_steps
    total_updates = max(1, config.train.total_timesteps // steps_per_update)
    agent.set_total_updates(total_updates)

    buffer = RolloutBuffer(
        num_rollout_steps=config.ppo.num_rollout_steps,
        num_envs=config.ppo.num_envs,
        num_nodes=config.env.num_nodes,
        node_feature_dim=config.model.node_feature_dim,
        device=agent.device,
    )

    os.makedirs(config.train.checkpoint_dir, exist_ok=True)

    observations = train_vec_env.reset(seed=config.train.seed)
    timesteps_so_far = 0
    best_eval_reward = float("-inf")

    for update_index in range(1, total_updates + 1):
        observations = agent.collect_rollouts(train_vec_env, buffer, observations)
        stats = agent.update(buffer)
        timesteps_so_far += steps_per_update

        if update_index % config.train.log_every_n_updates == 0:
            mean_reward = float(buffer.rewards.mean())
            logger.info(
                "update %d/%d | timesteps=%d | mean_rollout_reward=%.4f | "
                "policy_loss=%.4f value_loss=%.4f entropy=%.4f approx_kl=%.5f "
                "clip_frac=%.3f lr=%.2e",
                update_index,
                total_updates,
                timesteps_so_far,
                mean_reward,
                stats.policy_loss,
                stats.value_loss,
                stats.entropy,
                stats.approx_kl,
                stats.clip_fraction,
                stats.learning_rate,
            )

        if update_index % config.train.eval_every_n_updates == 0:
            eval_report = evaluate_policy(
                agent, eval_vec_env, num_episodes=config.train.eval_episodes, config=config
            )
            logger.info("eval @ update %d | %s", update_index, eval_report.summary())
            agent.save(os.path.join(config.train.checkpoint_dir, "last.pt"))
            if eval_report.mean_reward > best_eval_reward:
                best_eval_reward = eval_report.mean_reward
                agent.save(os.path.join(config.train.checkpoint_dir, "best.pt"))

    agent.save(os.path.join(config.train.checkpoint_dir, "final.pt"))
    logger.info("training complete, checkpoints saved to %s", config.train.checkpoint_dir)


if __name__ == "__main__":
    main()
