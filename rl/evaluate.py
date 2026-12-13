"""
evaluate.py
============
Runs the (deterministic) policy against the environment for a target
number of completed episodes and reports operationally meaningful
metrics -- not just mean reward, but the underlying quantities the reward
was built from (success rate, cold-start rate, SLA-violation rate,
latency, utilization, prewarm usage) so a systems engineer can sanity
check the policy's behavior independent of the specific reward weighting.

Extended for paper §6 evaluation:
  - P95 / P99 latency percentiles
  - Inference overhead measurement (actor forward-pass time)
  - --csv flag to save results as a structured CSV row
"""

from __future__ import annotations

import csv
import os
import time as wall_time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from config import Config
from environment import VecEnv
from ppo import PPOAgent


@dataclass
class EvalReport:
    num_episodes: int
    mean_reward: float
    success_rate: float
    cold_start_rate: float
    sla_violation_rate: float
    mean_latency_ms: float
    p95_latency_ms: float = 0.0           # P95 end-to-end latency
    p99_latency_ms: float = 0.0           # P99 end-to-end latency
    mean_cpu_utilization: float = 0.0
    mean_mem_utilization: float = 0.0
    prewarm_rate: float = 0.0
    excessive_prewarm_rate: float = 0.0
    failure_rate: float = 0.0
    inference_overhead_ms: float = 0.0    # mean actor forward-pass latency (ms)
    reward_breakdown: dict = field(default_factory=dict)
    per_fn_stats: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"reward={self.mean_reward:.3f} success={self.success_rate:.3f} "
            f"cold_start={self.cold_start_rate:.3f} sla_violation={self.sla_violation_rate:.3f} "
            f"latency_ms={self.mean_latency_ms:.1f} "
            f"p95_ms={self.p95_latency_ms:.1f} p99_ms={self.p99_latency_ms:.1f} "
            f"inference_ms={self.inference_overhead_ms:.3f} "
            f"cpu_util={self.mean_cpu_utilization:.3f} "
            f"mem_util={self.mean_mem_utilization:.3f} prewarm_rate={self.prewarm_rate:.3f} "
            f"excessive_prewarm={self.excessive_prewarm_rate:.3f} failure={self.failure_rate:.3f} "
            f"(n_episodes={self.num_episodes})"
        )

    def to_csv_row(self, strategy_label: str = "PPO-RL") -> dict:
        """Return a flat dict suitable for writing to a results CSV."""
        return {
            "strategy":              strategy_label,
            "cold_start_rate_pct":   round(self.cold_start_rate * 100, 2),
            "sla_violation_pct":     round(self.sla_violation_rate * 100, 2),
            "mean_latency_ms":       round(self.mean_latency_ms, 2),
            "p95_latency_ms":        round(self.p95_latency_ms, 2),
            "p99_latency_ms":        round(self.p99_latency_ms, 2),
            "success_rate_pct":      round(self.success_rate * 100, 2),
            "failure_rate_pct":      round(self.failure_rate * 100, 2),
            "prewarm_rate_pct":      round(self.prewarm_rate * 100, 2),
            "excessive_prewarm_pct": round(self.excessive_prewarm_rate * 100, 2),
            "mean_cpu_util":         round(self.mean_cpu_utilization, 4),
            "mean_mem_util":         round(self.mean_mem_utilization, 4),
            "inference_overhead_ms": round(self.inference_overhead_ms, 4),
            "mean_reward":           round(self.mean_reward, 4),
            "num_episodes":          self.num_episodes,
        }

    def save_csv(self, path: str, strategy_label: str = "PPO-RL") -> None:
        """Append (or create) a CSV row at `path`."""
        row       = self.to_csv_row(strategy_label)
        new_file  = not os.path.exists(path)
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(f"  Results appended → {path}")


@torch.no_grad()
def evaluate_policy(
    agent: PPOAgent,
    vec_env: VecEnv,
    num_episodes: int,
    config: Config,
    prewarm_threshold: float = 0.5,
    cache_affinity: bool = False,
    disable_prewarm: bool = False,
) -> EvalReport:
    agent.actor.eval()
    agent.critic.eval()

    observations = vec_env.reset()
    episodes_completed = 0
    max_steps = num_episodes * config.env.episode_length * 3  # safety bound

    rewards, successes, cold_starts, sla_violations = [], [], [], []
    latencies: list[float] = []
    cpu_utils, mem_utils, prewarms, excessive_prewarms, failures = [], [], [], [], []
    inference_times_ms: list[float] = []   # wall-clock actor forward-pass durations
    breakdown_accum: dict[str, list[float]] = {}
    per_fn_accum: dict[str, dict[str, float]] = {}

    steps_taken = 0
    while episodes_completed < num_episodes and steps_taken < max_steps:
        node_features_np, action_mask_np = agent.state_encoder.encode_batch(observations)
        node_features = torch.as_tensor(node_features_np, device=agent.device)
        action_mask   = torch.as_tensor(action_mask_np,   device=agent.device)

        # ── Timed actor forward pass ──────────────────────────────────────────
        t_start = wall_time.perf_counter()
        policy_output = agent.actor.act(
            node_features, action_mask, deterministic=True, prewarm_threshold=prewarm_threshold
        )
        t_end   = wall_time.perf_counter()
        inference_times_ms.append((t_end - t_start) * 1000.0)
        # ─────────────────────────────────────────────────────────────────────

        node_actions    = policy_output.node_action.cpu().numpy()
        prewarm_actions = policy_output.prewarm_action.cpu().numpy()
        if disable_prewarm:
            prewarm_actions[:] = 0

        if cache_affinity:
            for env_idx, obs in enumerate(observations):
                sim = vec_env.envs[env_idx].simulator
                warm_mask = (obs.node_metrics[:, 7] > 0.5) & obs.action_mask
                if hasattr(sim, "_node_warm_capacities"):
                    warm_mask = warm_mask & (sim._node_warm_capacities > 0)
                warm_indices = np.where(warm_mask)[0]
                if len(warm_indices) > 0:
                    best_warm = min(warm_indices, key=lambda n: sim._get_rtt(sim._node_names[n]))
                    node_actions[env_idx] = best_warm
                    prewarm_actions[env_idx] = 0
                else:
                    if hasattr(sim, "_node_warm_capacities"):
                        n_act = node_actions[env_idx]
                        if sim._node_warm_capacities[n_act] <= 0:
                            compute_nodes = np.where((sim._node_warm_capacities > 0) & obs.action_mask)[0]
                            if len(compute_nodes) > 0:
                                best_compute = min(compute_nodes, key=lambda n: sim._get_rtt(sim._node_names[n]))
                                node_actions[env_idx] = best_compute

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

            if step_info.fn_name:
                fn_entry = per_fn_accum.setdefault(
                    step_info.fn_name, {"total": 0.0, "cold": 0.0, "rtt_sum": 0.0}
                )
                fn_entry["total"]   += 1.0
                fn_entry["cold"]    += float(step_info.cold_start)
                fn_entry["rtt_sum"] += float(step_info.rtt_ms)

            for term_name, term_value in info["reward_breakdown"].items():
                breakdown_accum.setdefault(term_name, []).append(term_value)

            if done:
                episodes_completed += 1

        steps_taken += vec_env.num_envs

    lat_arr = np.array(latencies) if latencies else np.array([0.0])

    return EvalReport(
        num_episodes=episodes_completed,
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        success_rate=float(np.mean(successes)) if successes else 0.0,
        cold_start_rate=float(np.mean(cold_starts)) if cold_starts else 0.0,
        sla_violation_rate=float(np.mean(sla_violations)) if sla_violations else 0.0,
        mean_latency_ms=float(np.mean(lat_arr)),
        p95_latency_ms=float(np.percentile(lat_arr, 95)),
        p99_latency_ms=float(np.percentile(lat_arr, 99)),
        mean_cpu_utilization=float(np.mean(cpu_utils)) if cpu_utils else 0.0,
        mean_mem_utilization=float(np.mean(mem_utils)) if mem_utils else 0.0,
        prewarm_rate=float(np.mean(prewarms)) if prewarms else 0.0,
        excessive_prewarm_rate=float(np.mean(excessive_prewarms)) if excessive_prewarms else 0.0,
        failure_rate=float(np.mean(failures)) if failures else 0.0,
        inference_overhead_ms=float(np.mean(inference_times_ms)) if inference_times_ms else 0.0,
        reward_breakdown={k: float(np.mean(v)) for k, v in breakdown_accum.items()},
        per_fn_stats=per_fn_accum,
    )


if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Evaluate PPO Serverless Scheduler Policy")
    parser.add_argument(
        "--use-faassim", action="store_true",
        help="Evaluate on real faas-sim adapter (Huawei trace + ether RTT)"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints_rl/best.pt",
        help="Path to checkpoint file to evaluate (default: checkpoints_rl/best.pt)"
    )
    parser.add_argument(
        "--episodes", type=int, default=5,
        help="Number of evaluation episodes (default: 5)"
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to append a CSV results row (e.g. results/ppo_results.csv)"
    )
    parser.add_argument(
        "--label", type=str, default="PPO-RL (Ours)",
        help="Strategy label written to the CSV (default: 'PPO-RL (Ours)')"
    )
    parser.add_argument(
        "--continuous", action="store_true", default=True,
        help="Run continuous single pass over all trace requests without reset (default: True)"
    )
    parser.add_argument(
        "--no-continuous", action="store_false", dest="continuous",
        help="Disable continuous mode and use fixed-length episodes"
    )
    parser.add_argument(
        "--max-time", type=float, default=3600.0,
        help="Simulation time window in seconds (default: 3600.0, pass 86400.0 for 24h)"
    )
    parser.add_argument(
        "--trace", type=str, default=None,
        help="Path to Huawei trace CSV (default: None, uses old sim/huawei-data/day_00.csv)"
    )
    parser.add_argument(
        "--max-warm-per-node", type=int, default=None,
        help="Optional uniform warm container capacity override across all nodes (default: None, uses node tier capacities)"
    )
    parser.add_argument(
        "--max-warm-cloud", type=int, default=5,
        help="Maximum warm containers allowed on Cloud nodes (default: 5)"
    )
    parser.add_argument(
        "--max-warm-edge", type=int, default=2,
        help="Maximum warm containers allowed on Edge nodes (default: 2)"
    )
    parser.add_argument(
        "--max-warm-iot", type=int, default=0,
        help="Maximum warm containers allowed on IoT gateways (default: 0)"
    )
    parser.add_argument(
        "--forecast-gate-prewarm", action="store_true", default=None,
        help="If set, only commit prewarm action when forecast cold-start risk > threshold (default: True from config)"
    )
    parser.add_argument(
        "--no-forecast-gate-prewarm", action="store_false", dest="forecast_gate_prewarm",
        help="Disable forecast risk gating for prewarm actions"
    )
    parser.add_argument(
        "--prewarm-threshold", type=float, default=0.5,
        help="Bernoulli probability threshold for deterministic prewarm decisions (default: 0.5)"
    )
    parser.add_argument(
        "--cache-affinity", action="store_true", default=False,
        help="Enable warm container cache affinity routing (default: False, pure RL decides routing)"
    )
    parser.add_argument(
        "--no-cache-affinity", action="store_false", dest="cache_affinity",
        help="Disable warm container cache affinity routing (pure RL decides routing)"
    )
    args = parser.parse_args()

    config = Config()
    from state_encoder import load_node_embeddings
    from train import build_vec_env, build_faassim_vec_env

    embeddings = load_node_embeddings(
        config.env.node_embeddings_path, config.env.num_nodes, config.env.node_embedding_dim
    )

    gate_prewarm = (
        args.forecast_gate_prewarm
        if args.forecast_gate_prewarm is not None
        else config.env.forecast_gate_prewarm
    )

    if args.use_faassim:
        eval_vec_env = build_faassim_vec_env(
            config,
            embeddings,
            base_seed=999,
            max_time_s=args.max_time,
            trace_path=args.trace,
            max_warm_per_node=args.max_warm_per_node,
            forecast_gate_prewarm=gate_prewarm,
            max_warm_cloud=args.max_warm_cloud,
            max_warm_edge=args.max_warm_edge,
            max_warm_iot=args.max_warm_iot,
        )
        if args.continuous:
            total_requests = len(eval_vec_env.envs[0].simulator._trace)
            config.env.episode_length = total_requests
            num_episodes = 1
            logging.info("Continuous mode: episode_length set to full trace length (%d requests, 0 resets)", total_requests)
        else:
            num_episodes = args.episodes
        logging.info("Evaluating on FaasSimAdapter (Huawei trace + ether topology)")
    else:
        eval_vec_env = build_vec_env(config, embeddings, base_seed=999)
        num_episodes = args.episodes
        logging.info("Evaluating on LightweightClusterSimulator (synthetic)")

    agent = PPOAgent(config)
    if os.path.exists(args.checkpoint):
        agent.load(args.checkpoint)
        logging.info(f"Loaded checkpoint: {args.checkpoint}")
    else:
        logging.warning(f"Checkpoint not found at {args.checkpoint}. Evaluating untrained policy.")

    report = evaluate_policy(
        agent, eval_vec_env, num_episodes=num_episodes, config=config,
        prewarm_threshold=args.prewarm_threshold, cache_affinity=args.cache_affinity
    )

    print("\n" + "="*70)
    print("  POLICY EVALUATION REPORT")
    print("="*70)
    print(f"  Completed Episodes:           {report.num_episodes}")
    print(f"  Mean Reward per Step:         {report.mean_reward:.4f}")
    print(f"  Success Rate (Served):        {report.success_rate * 100:.2f}%")
    print(f"  Cold Start Rate:              {report.cold_start_rate * 100:.2f}%")
    print(f"  SLA Violation Rate (Stretch > 1.25x): {report.sla_violation_rate * 100:.2f}%")
    print(f"  Mean E2E Latency:             {report.mean_latency_ms:.2f} ms")
    print(f"  P95  E2E Latency:             {report.p95_latency_ms:.2f} ms")
    print(f"  P99  E2E Latency:             {report.p99_latency_ms:.2f} ms")
    print(f"  Mean CPU Utilization:         {report.mean_cpu_utilization * 100:.2f}%")
    print(f"  Mean RAM Utilization:         {report.mean_mem_utilization * 100:.2f}%")
    print(f"  Prewarm Action Rate:          {report.prewarm_rate * 100:.2f}%")
    print(f"  Excessive Prewarm Rate:       {report.excessive_prewarm_rate * 100:.2f}%")
    print(f"  Request Failure Rate:         {report.failure_rate * 100:.2f}%")
    print(f"  Inference Overhead (mean):    {report.inference_overhead_ms:.3f} ms")
    print("-" * 70)
    print("  Detailed Reward Breakdown:")
    for k, v in report.reward_breakdown.items():
        print(f"    {k:<25}: {v:+.4f}")
    print("="*70)

    if args.csv:
        report.save_csv(args.csv, strategy_label=args.label)
