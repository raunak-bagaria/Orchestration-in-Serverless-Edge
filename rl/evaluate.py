"""
evaluate.py
============
Runs the (deterministic) policy against the environment for a target
number of completed episodes and reports operationally meaningful
metrics -- not just mean reward, but the underlying quantities the reward
was built from (success rate, cold-start rate, SLA-violation rate,
latency, utilization, prewarm usage) so a systems engineer can sanity
check the policy's behavior independent of the specific reward weighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from config import Config
from environment import VecEnv
from ppo import PPOAgent

import os
@dataclass
class EvalReport:
    num_episodes: int
    mean_reward: float
    success_rate: float
    cold_start_rate: float
    sla_violation_rate: float
    mean_latency_ms: float
    mean_cpu_utilization: float
    mean_mem_utilization: float
    prewarm_rate: float
    excessive_prewarm_rate: float
    failure_rate: float
    reward_breakdown: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"reward={self.mean_reward:.3f} success={self.success_rate:.3f} "
            f"cold_start={self.cold_start_rate:.3f} sla_violation={self.sla_violation_rate:.3f} "
            f"latency_ms={self.mean_latency_ms:.1f} cpu_util={self.mean_cpu_utilization:.3f} "
            f"mem_util={self.mean_mem_utilization:.3f} prewarm_rate={self.prewarm_rate:.3f} "
            f"excessive_prewarm={self.excessive_prewarm_rate:.3f} failure={self.failure_rate:.3f} "
            f"(n_episodes={self.num_episodes})"
        )


@torch.no_grad()
def evaluate_policy(
    agent: PPOAgent, vec_env: VecEnv, num_episodes: int, config: Config
) -> EvalReport:
    agent.actor.eval()
    agent.critic.eval()

    observations = vec_env.reset()
    episodes_completed = 0
    max_steps = num_episodes * config.env.episode_length * 3  # safety bound

    rewards, successes, cold_starts, sla_violations = [], [], [], []
    latencies, cpu_utils, mem_utils, prewarms, excessive_prewarms, failures = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    breakdown_accum: dict[str, list[float]] = {}

    steps_taken = 0
    while episodes_completed < num_episodes and steps_taken < max_steps:
        node_features_np, action_mask_np = agent.state_encoder.encode_batch(observations)
        node_features = torch.as_tensor(node_features_np, device=agent.device)
        action_mask = torch.as_tensor(action_mask_np, device=agent.device)

        policy_output = agent.actor.act(node_features, action_mask, deterministic=True)
        node_actions = policy_output.node_action.cpu().numpy()
        prewarm_actions = policy_output.prewarm_action.cpu().numpy()

        observations, batch_rewards, dones, infos = vec_env.step(node_actions, prewarm_actions)

        for reward, done, info in zip(batch_rewards, dones, infos):
            step_info = info["step_info"]
            rewards.append(reward)
            successes.append(float(step_info.success))
            cold_starts.append(float(step_info.cold_start))
            sla_violations.append(float(step_info.sla_violated))
            latencies.append(step_info.latency_ms)
            cpu_utils.append(step_info.node_cpu_util_after)
            mem_utils.append(step_info.node_mem_util_after)
            prewarms.append(float(step_info.prewarm_action))
            excessive_prewarms.append(
                float(step_info.prewarm_action == 1 and not step_info.prewarm_justified)
            )
            failures.append(float(step_info.failure))

            for term_name, term_value in info["reward_breakdown"].items():
                breakdown_accum.setdefault(term_name, []).append(term_value)

            if done:
                episodes_completed += 1

        steps_taken += vec_env.num_envs

    return EvalReport(
        num_episodes=episodes_completed,
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        success_rate=float(np.mean(successes)) if successes else 0.0,
        cold_start_rate=float(np.mean(cold_starts)) if cold_starts else 0.0,
        sla_violation_rate=float(np.mean(sla_violations)) if sla_violations else 0.0,
        mean_latency_ms=float(np.mean(latencies)) if latencies else 0.0,
        mean_cpu_utilization=float(np.mean(cpu_utils)) if cpu_utils else 0.0,
        mean_mem_utilization=float(np.mean(mem_utils)) if mem_utils else 0.0,
        prewarm_rate=float(np.mean(prewarms)) if prewarms else 0.0,
        excessive_prewarm_rate=float(np.mean(excessive_prewarms)) if excessive_prewarms else 0.0,
        failure_rate=float(np.mean(failures)) if failures else 0.0,
        reward_breakdown={k: float(np.mean(v)) for k, v in breakdown_accum.items()},
    )


if __name__ == "__main__":
    # Standalone smoke test: trains implicitly assumed already done, but
    # this also works against a freshly-initialized (untrained) agent so
    # the evaluation harness itself is exercisable without a checkpoint.
    import logging

    logging.basicConfig(level=logging.INFO)

    config = Config()
    from state_encoder import load_node_embeddings
    from train import build_vec_env

    embeddings = load_node_embeddings(
        config.env.node_embeddings_path, config.env.num_nodes, config.env.node_embedding_dim
    )
    eval_vec_env = build_vec_env(config, embeddings, base_seed=999)
    agent = PPOAgent(config)
    checkpoint_path = os.path.join(config.train.checkpoint_dir, "best.pt")

    if os.path.exists(checkpoint_path):
        agent.load(checkpoint_path)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("No checkpoint found. Evaluating untrained policy.")
    report = evaluate_policy(agent, eval_vec_env, num_episodes=config.train.eval_episodes, config=config)
    print(report.summary())
    print("reward breakdown:", report.reward_breakdown)
