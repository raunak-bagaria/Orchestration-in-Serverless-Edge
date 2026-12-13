"""
eval_ablations.py
==================
Runs the three ablation studies for the paper (§6.4):

  Ablation 1 — No GAT:
      PPO policy evaluated with zero node embeddings (128-dim zeros).
      Measures the isolated contribution of topological context.

  Ablation 2 — No Forecast:
      PPO policy evaluated with zero forecast features (4-dim zeros).
      Measures the isolated contribution of temporal prediction.

  Ablation 3 — No warm_for_current_fn:
      Requires a checkpoint trained WITHOUT column 7 in live_metric_dim.
      Measures the isolated contribution of per-function warm-state tracking.
      Pass --ablation3-checkpoint <path> and --ablation3-live-dim 7 to enable.

Usage (from Orchestration-in-Serverless-Edge/rl/):
  PYTHONPATH=../sim/faas-sim:../sim:. ../sim/.venv/bin/python eval_ablations.py \\
      --use-faassim --episodes 3 \\
      --csv results/ablation_results.csv

  # To also run ablation 3 with an old checkpoint:
  PYTHONPATH=../sim/faas-sim:../sim:. ../sim/.venv/bin/python eval_ablations.py \\
      --use-faassim --episodes 3 \\
      --ablation3-checkpoint checkpoints_rl/pre_fn_state_fix.pt \\
      --csv results/ablation_results.csv
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch

from config import Config
from evaluate import evaluate_policy
from ppo import PPOAgent
from state_encoder import load_node_embeddings
from train import build_faassim_vec_env, build_vec_env

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def _run_ablation(
    label: str,
    config: Config,
    embeddings: np.ndarray,
    num_episodes: int,
    use_faassim: bool,
    checkpoint: str,
    override_embeddings: np.ndarray | None = None,
    zero_forecast: bool = False,
    csv_path: str | None = None,
    max_time: float = 3600.0,
    continuous: bool = True,
    trace_path: str | None = None,
    max_warm_per_node: int | None = None,
    forecast_gate_prewarm: bool = False,
    max_warm_cloud: int | None = None,
    max_warm_edge: int | None = None,
    max_warm_iot: int | None = None,
    cache_affinity: bool = False,
    disable_prewarm: bool = False,
) -> None:
    """
    Load a checkpoint and run evaluation with optional feature overrides.

    override_embeddings: if not None, replace the node embedding matrix used
        during inference (does NOT affect the model weights).
    zero_forecast: if True, monkey-patch the state encoder to emit zeros for
        the forecast slice of every node feature vector.
    """
    log.info("=" * 60)
    log.info("  ABLATION: %s", label)
    log.info("=" * 60)

    # Build env
    base_seed = 999
    if use_faassim:
        vec_env = build_faassim_vec_env(
            config,
            embeddings,
            base_seed=base_seed,
            max_time_s=max_time,
            trace_path=trace_path,
            max_warm_per_node=max_warm_per_node,
            forecast_gate_prewarm=forecast_gate_prewarm,
            max_warm_cloud=max_warm_cloud,
            max_warm_edge=max_warm_edge,
            max_warm_iot=max_warm_iot,
        )
        if continuous:
            total_requests = len(vec_env.envs[0].simulator._trace)
            config.env.episode_length = total_requests
            num_episodes = 1
            log.info("Continuous mode: episode_length set to full trace length (%d requests, 0 resets)", total_requests)
        log.info("Env: FaasSimAdapter (Huawei trace + ether topology)")
    else:
        vec_env = build_vec_env(config, embeddings, base_seed=base_seed)
        log.info("Env: LightweightClusterSimulator (synthetic)")

    agent = PPOAgent(config)
    if os.path.exists(checkpoint):
        agent.load(checkpoint)
        log.info("Loaded checkpoint: %s", checkpoint)
    else:
        log.warning("Checkpoint %s not found — using untrained weights.", checkpoint)

    # Patch embeddings in state_encoder if requested
    if override_embeddings is not None:
        agent.state_encoder.node_embeddings = override_embeddings
        log.info("  Node embeddings overridden with zeros (no-GAT ablation)")

    # Patch forecast slice to zeros if requested
    if zero_forecast:
        _patch_zero_forecast(agent, config)
        log.info("  Forecast features zeroed out (no-forecast ablation)")

    report = evaluate_policy(
        agent, vec_env, num_episodes=num_episodes, config=config,
        cache_affinity=cache_affinity, disable_prewarm=disable_prewarm
    )

    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    print(f"  Cold Start Rate:    {report.cold_start_rate * 100:.2f}%")
    print(f"  SLA Violation Rate: {report.sla_violation_rate * 100:.2f}%")
    print(f"  Mean E2E Latency:   {report.mean_latency_ms:.2f} ms")
    print(f"  P95 Latency:        {report.p95_latency_ms:.2f} ms")
    print(f"  P99 Latency:        {report.p99_latency_ms:.2f} ms")
    print(f"  Inference Overhead: {report.inference_overhead_ms:.3f} ms")
    print(f"{'─'*60}\n")

    if csv_path:
        report.save_csv(csv_path, strategy_label=label)


def _patch_zero_forecast(agent: PPOAgent, config: Config) -> None:
    """
    Monkey-patch the state_encoder's encode_batch so the forecast slice
    (first `forecast_feature_dim` columns of every node feature) is set to
    zero, simulating the absence of Transformer predictions.

    StateEncoder layout (from state_encoder.py line 83-85):
      [forecast(4) | live_metrics(8) | GAT_embedding(128)]
    So forecast occupies columns 0 .. forecast_feature_dim - 1.
    """
    orig_encode = agent.state_encoder.encode_batch
    fdim = config.env.forecast_feature_dim   # = 4

    def _zero_forecast_encode(observations):
        node_features_np, action_mask_np = orig_encode(observations)
        # node_features_np: (num_envs, num_nodes, node_feature_dim)
        # Forecast is the first `fdim` columns
        node_features_np[..., :fdim] = 0.0
        return node_features_np, action_mask_np

    agent.state_encoder.encode_batch = _zero_forecast_encode


def main():
    parser = argparse.ArgumentParser(description="Ablation studies for the paper §6.4")
    parser.add_argument("--use-faassim", action="store_true",
                        help="Use FaasSimAdapter (Huawei trace + ether RTT)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints_rl/best.pt",
                        help="Primary checkpoint (with all features active)")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes per ablation (default: 3)")
    parser.add_argument("--csv", type=str, default=None,
                        help="CSV path to append results (optional)")
    parser.add_argument(
        "--ablation3-checkpoint", type=str, default=None,
        help="Checkpoint trained WITHOUT warm_for_current_fn (live_metric_dim=7). "
             "If not provided, ablation 3 is skipped."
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
        help="If set, only commit prewarm action when forecast cold-start risk > 0.5 (default: True from config)"
    )
    parser.add_argument(
        "--no-forecast-gate-prewarm", action="store_false", dest="forecast_gate_prewarm",
        help="Disable forecast risk gating for prewarm actions"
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

    embeddings = load_node_embeddings(
        config.env.node_embeddings_path, config.env.num_nodes, config.env.node_embedding_dim
    )

    gate_prewarm = (
        args.forecast_gate_prewarm
        if args.forecast_gate_prewarm is not None
        else config.env.forecast_gate_prewarm
    )

    # ── Ablation 1: No GAT Embeddings ────────────────────────────────────────
    zero_embeddings = np.zeros_like(embeddings)
    _run_ablation(
        label="Abl-1: No GAT (zero embeddings)",
        config=config,
        embeddings=zero_embeddings,        # feed zeros to environment build
        num_episodes=args.episodes,
        use_faassim=args.use_faassim,
        checkpoint=args.checkpoint,
        override_embeddings=zero_embeddings,  # also override in state_encoder
        zero_forecast=False,
        csv_path=args.csv,
        max_time=args.max_time,
        continuous=args.continuous,
        trace_path=args.trace,
        max_warm_per_node=args.max_warm_per_node,
        forecast_gate_prewarm=gate_prewarm,
        max_warm_cloud=args.max_warm_cloud,
        max_warm_edge=args.max_warm_edge,
        max_warm_iot=args.max_warm_iot,
        cache_affinity=args.cache_affinity,
    )

    # ── Ablation 2: No Forecast ───────────────────────────────────────────────
    _run_ablation(
        label="Abl-2: No Forecast (zero forecast vec & no prewarm)",
        config=config,
        embeddings=embeddings,
        num_episodes=args.episodes,
        use_faassim=args.use_faassim,
        checkpoint=args.checkpoint,
        override_embeddings=None,
        zero_forecast=True,
        disable_prewarm=True,
        csv_path=args.csv,
        max_time=args.max_time,
        continuous=args.continuous,
        trace_path=args.trace,
        max_warm_per_node=args.max_warm_per_node,
        forecast_gate_prewarm=gate_prewarm,
        max_warm_cloud=args.max_warm_cloud,
        max_warm_edge=args.max_warm_edge,
        max_warm_iot=args.max_warm_iot,
        cache_affinity=args.cache_affinity,
    )

    # ── Ablation 3: No warm_for_current_fn ───────────────────────────────────
    if args.ablation3_checkpoint:
        # Build a config variant that matches the old checkpoint's dimensions
        abl3_config = Config()
        abl3_config.env.live_metric_dim = args.ablation3_live_dim
        # Recompute model input dim
        abl3_config.model.node_feature_dim = abl3_config.env.node_feature_dim

        _run_ablation(
            label="Abl-3: No warm_for_fn feature (7-dim live metrics)",
            config=abl3_config,
            embeddings=embeddings,
            num_episodes=args.episodes,
            use_faassim=args.use_faassim,
            checkpoint=args.ablation3_checkpoint,
            override_embeddings=None,
            zero_forecast=False,
            csv_path=args.csv,
            max_time=args.max_time,
            continuous=args.continuous,
            trace_path=args.trace,
            max_warm_per_node=args.max_warm_per_node,
            forecast_gate_prewarm=gate_prewarm,
            max_warm_cloud=args.max_warm_cloud,
            max_warm_edge=args.max_warm_edge,
            max_warm_iot=args.max_warm_iot,
            cache_affinity=args.cache_affinity,
        )
    else:
        log.info(
            "Ablation 3 skipped — pass --ablation3-checkpoint to enable.\n"
            "  (Needs a checkpoint trained before the warm_for_current_fn feature was added.)"
        )

    log.info("All ablations complete.")


if __name__ == "__main__":
    main()
