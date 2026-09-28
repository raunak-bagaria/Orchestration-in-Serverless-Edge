"""
orchestrator.py
===============
Unified End-to-End Orchestrator for Serverless Edge Scheduling.

Coordinates the 4 core system components:
  1. Component 1 (Transformer v2): Predictive workload forecasts (μ, λ, P_cold, σ)
  2. Component 2 (GAT Context Engine): 128-dim topological node context embeddings
  3. Component 3 (PPO RL Scheduler): Policy network for target node selection & container prewarming
  4. Component 4 (FaasSim Simulation): High-fidelity Huawei trace execution & ether RTT network simulation

Usage:
  python orchestrator.py [--episodes N] [--render-metrics]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Dict, Any

import numpy as np
import torch

# Ensure local modules (rl, gat, sim) are importable
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "rl"))
sys.path.insert(0, os.path.join(ROOT_DIR, "gat"))
sys.path.insert(0, os.path.join(ROOT_DIR, "sim"))
sys.path.insert(0, os.path.join(ROOT_DIR, "sim", "faas-sim"))

from config import Config
from ppo import PPOAgent
from faassim_adapter import FaasSimAdapter
from state_encoder import load_node_embeddings
from evaluate import evaluate_policy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("Orchestrator")


class ServerlessOrchestrator:
    """Unified runtime coordinator orchestrating Transformer, GAT, RL Agent, and FaasSim."""

    def __init__(
        self,
        checkpoint_path: str = "rl/checkpoints_rl/best.pt",
        start_time_s: float = 0.0,
        max_time_s: float = 86400.0,
    ):
        logger.info("=" * 70)
        logger.info(" INITIALIZING SERVERLESS EDGE ORCHESTRATOR ")
        logger.info("=" * 70)

        self.config = Config()
        
        # 1. Load GAT context embeddings
        logger.info("[Component 2] Loading GAT topological node embeddings (128-dim)…")
        self.embeddings = load_node_embeddings(
            self.config.env.node_embeddings_path,
            self.config.env.num_nodes,
            self.config.env.node_embedding_dim,
            self.config.env.node_embeddings_manifest_path,
        )
        logger.info(f"  Loaded GAT embeddings matrix: {self.embeddings.shape}")

        # 2. Initialize FaasSim Adapter with Transformer_v2 forecast integration
        logger.info(f"[Component 1 & 4] Initializing FaasSim Adapter for trace [{start_time_s}s - {max_time_s}s]…")
        self.simulator = FaasSimAdapter(
            env_config=self.config.env,
            node_embeddings=self.embeddings,
            start_time_s=start_time_s,
            max_time_s=max_time_s,
            seed=42,
        )
        logger.info(f"  FaasSim initialized with {self.simulator.num_nodes} cluster nodes.")

        # Require exact alignment; positional truncation would associate an
        # embedding with the wrong physical node.
        if self.simulator.num_nodes != self.embeddings.shape[0]:
            raise ValueError(
                f"Topology has {self.simulator.num_nodes} nodes but embeddings have "
                f"{self.embeddings.shape[0]} rows"
            )

        # 3. Load PPO RL Scheduler Agent
        logger.info("[Component 3] Initializing PPO RL Scheduler Agent…")
        self.agent = PPOAgent(self.config)
        full_ckpt_path = os.path.join(ROOT_DIR, checkpoint_path)
        if os.path.exists(full_ckpt_path):
            self.agent.load(full_ckpt_path)
            logger.info(f"  Loaded trained PPO policy checkpoint: {full_ckpt_path}")
        else:
            logger.warning(f"  Checkpoint not found at {full_ckpt_path}, running with initial policy.")

        logger.info("=" * 70)
        logger.info(" ORCHESTRATOR READY FOR RUNTIME EXECUTION ")
        logger.info("=" * 70)

    def run_simulation(self, num_episodes: int = 1, continuous: bool = True) -> Dict[str, Any]:
        """Runs end-to-end orchestration across the loaded trace."""
        from environment import VecEnv, ServerlessSchedulingEnv

        if continuous:
            total_requests = len(self.simulator._trace)
            self.config.env.episode_length = total_requests
            num_episodes = 1
            logger.info(f"\nStarting Continuous Orchestrated Simulation (1 single pass over all {total_requests} trace requests, 0 resets)…")
        else:
            logger.info(f"\nStarting End-to-End Orchestrated Simulation Loop ({num_episodes} episodes of {self.config.env.episode_length} steps)…")

        vec_env = VecEnv([ServerlessSchedulingEnv(self.simulator, self.config.reward)])

        start_t = time.time()
        report = evaluate_policy(self.agent, vec_env, num_episodes=num_episodes, config=self.config)
        elapsed_t = time.time() - start_t

        self._print_summary_report(report, elapsed_t)
        return report

    def _print_summary_report(self, report, elapsed_seconds: float):
        print("\n" + "=" * 70)
        print("  END-TO-END ORCHESTRATION PERFORMANCE REPORT")
        print("=" * 70)
        print(f"  Execution Time:               {elapsed_seconds:.2f} s")
        print(f"  Completed Episodes:           {report.num_episodes}")
        print(f"  Mean RL Reward per Step:      {report.mean_reward:.4f}")
        print(f"  Request Success Rate:         {report.success_rate * 100:.2f}%")
        print(f"  Cold Start Rate:              {report.cold_start_rate * 100:.2f}%")
        print(f"  SLA Violation Rate (>200ms):  {report.sla_violation_rate * 100:.2f}%")
        print(f"  Mean E2E Request Latency:     {report.mean_latency_ms:.2f} ms")
        print(f"  Mean Cluster CPU Load:        {report.mean_cpu_utilization * 100:.2f}%")
        print(f"  Mean Cluster RAM Load:        {report.mean_mem_utilization * 100:.2f}%")
        print(f"  Prewarm Action Rate:          {report.prewarm_rate * 100:.2f}%")
        print(f"  Request Failure Rate:         {report.failure_rate * 100:.2f}%")
        print("-" * 70)
        print("  Reward Term Breakdown:")
        for term, val in report.reward_breakdown.items():
            print(f"    {term:<25}: {val:+.4f}")
        
        if report.per_fn_stats:
            print("-" * 70)
            print(f"  {'Function':<25} | {'Phase 3 (PPO+GAT)':<22} | {'Avg RTT':<10}")
            print(f"  {'':<25} | {'Cold/Total':<22} | {'':<10}")
            print("  " + "-" * 65)
            sorted_fns = sorted(report.per_fn_stats.keys())
            for fn in sorted_fns:
                st = report.per_fn_stats[fn]
                tot = int(st["total"])
                cold = int(st["cold"])
                pct = (cold / tot * 100.0) if tot > 0 else 0.0
                avg_rtt = (st["rtt_sum"] / tot) if tot > 0 else 0.0
                cold_str = f"{cold}/{tot} ({pct:5.1f}%)"
                print(f"  {fn:<25} | {cold_str:<22} | {avg_rtt:7.1f}ms")
        print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Serverless Edge Orchestrator Entrypoint")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to execute (if non-continuous)")
    parser.add_argument("--checkpoint", type=str, default="rl/checkpoints_rl/best.pt", help="Path to RL checkpoint")
    parser.add_argument("--start-time", type=float, default=0.0, help="Trace start time in seconds (default: 0.0)")
    parser.add_argument("--max-time", type=float, default=86400.0, help="Trace end time in seconds (default: 86400.0 for 24h full trace)")
    parser.add_argument("--non-continuous", action="store_true", help="Force periodic episode resets instead of 1 continuous run over all requests")
    args = parser.parse_args()

    orchestrator = ServerlessOrchestrator(
        checkpoint_path=args.checkpoint,
        start_time_s=args.start_time,
        max_time_s=args.max_time
    )
    orchestrator.run_simulation(num_episodes=args.episodes, continuous=not args.non_continuous)


if __name__ == "__main__":
    main()
