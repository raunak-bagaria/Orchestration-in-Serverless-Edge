"""
train.py
=========
End-to-end runnable training entrypoint.

Usage:
  # Fast training on synthetic lightweight simulator (original behaviour):
  python train.py

  # High-fidelity training on real Huawei trace + ether topology:
  python train.py --use-faassim

The two modes are otherwise identical: same PPO loop, same checkpointing,
same evaluation. Swap --use-faassim in once the faas-sim adapter is ready.
"""

from __future__ import annotations

import argparse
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


def build_faassim_vec_env(
    config: Config,
    embeddings: np.ndarray,
    base_seed: int,
    max_time_s: float = 3600.0,
    trace_path: str | None = None,
    max_warm_per_node: int | None = None,
    forecast_gate_prewarm: bool | None = None,
    max_warm_cloud: int | None = None,
    max_warm_edge: int | None = None,
    max_warm_iot: int | None = None,
) -> VecEnv:
    """High-fidelity vec-env backed by real Huawei trace + ether topology."""
    from faassim_adapter import FaasSimAdapter
    simulator = FaasSimAdapter(
        env_config=config.env,
        node_embeddings=embeddings,
        trace_path=trace_path,
        max_time_s=max_time_s,
        seed=base_seed,
        max_warm_per_node=max_warm_per_node,
        forecast_gate_prewarm=forecast_gate_prewarm,
        max_warm_cloud=max_warm_cloud,
        max_warm_edge=max_warm_edge,
        max_warm_iot=max_warm_iot,
    )
    # FaasSimAdapter may adjust config.env.num_nodes to match the real topology;
    # resize embeddings to match if needed.
    real_n = simulator.num_nodes
    if real_n != embeddings.shape[0]:
        adj_emb = embeddings[:real_n]
        simulator.node_embeddings = adj_emb
        config.model.node_feature_dim = config.env.node_feature_dim  # recompute
    env = ServerlessSchedulingEnv(simulator, config.reward)
    return VecEnv([env])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO Serverless Scheduler")
    parser.add_argument(
        "--use-faassim", action="store_true",
        help="Use real faas-sim adapter (Huawei trace + ether RTT) instead of lightweight simulator"
    )
    parser.add_argument(
        "--trace", type=str, default=None,
        help="Path to Huawei trace CSV (default: None, trains on old sim/huawei-data/day_00.csv)"
    )
    parser.add_argument(
        "--forecast-gate-prewarm", action="store_true", default=None,
        help="If set, only commit prewarm action when forecast cold-start risk > threshold (default: True from config)"
    )
    parser.add_argument(
        "--no-forecast-gate-prewarm", action="store_false", dest="forecast_gate_prewarm",
        help="Disable forecast risk gating for prewarm actions"
    )
    args = parser.parse_args()

    config = Config()

    if args.use_faassim:
        # Bump timesteps for real-env training and use a single env
        config.train.total_timesteps = 100_000
        config.ppo.num_envs = 1
        logger.info("[faassim mode] total_timesteps=100,000 | num_envs=1")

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

    gate_prewarm = (
        args.forecast_gate_prewarm
        if args.forecast_gate_prewarm is not None
        else config.env.forecast_gate_prewarm
    )

    if args.use_faassim:
        train_vec_env = build_faassim_vec_env(
            config, embeddings, base_seed=config.train.seed, trace_path=args.trace, forecast_gate_prewarm=gate_prewarm
        )
        eval_vec_env  = build_faassim_vec_env(
            config, embeddings, base_seed=config.train.seed + 10_000, trace_path=args.trace, forecast_gate_prewarm=gate_prewarm
        )
        logger.info("Environments: FaasSimAdapter (Huawei trace + ether topology)")
    else:
        train_vec_env = build_vec_env(config, embeddings, base_seed=config.train.seed)
        eval_vec_env  = build_vec_env(config, embeddings, base_seed=config.train.seed + 10_000)
        logger.info("Environments: LightweightClusterSimulator (synthetic)")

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
