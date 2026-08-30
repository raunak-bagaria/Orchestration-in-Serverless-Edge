"""
faassim_adapter.py
==================
Implements ClusterSimulatorInterface backed by real data from:
  - Huawei day_00.csv (real request timestamps, cold-start costs, exec times)
  - ether topology (real per-hop network RTT, computed once and cached)
  - openb_node_list_all_node.csv (real cloud node specs)

Design: We drive the trace request-by-request instead of using SimPy's
full sim.run(). Each step() pops one request from the sorted trace,
routes it to the RL-chosen node, computes realistic latency using the
same three-term formula as ColdStartAwareSimulator in phase2-demo.py
(network RTT + cold-start penalty + execution time), and updates a
per-node state model. This gives the RL agent training fidelity
equivalent to faas-sim without requiring coroutine-level SimPy pausing.

Usage:
    PYTHONPATH=../sim/faas-sim python train.py --use-faassim
"""

from __future__ import annotations

import os
import sys
import random
import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

# ── faas-sim / ether imports ────────────────────────────────────────────────
SIM_DIR = os.path.join(os.path.dirname(__file__), "..", "sim")
sys.path.insert(0, os.path.join(SIM_DIR, "faas-sim"))
sys.path.insert(0, SIM_DIR)

from ether.core import Node, Capacity, Connection
from ether.cell import LANCell, UpDownLink
from ether.qos import latency as qos_latency

# ── RL imports ───────────────────────────────────────────────────────────────
from config import EnvConfig, RewardConfig
from environment import ClusterSimulatorInterface, Observation
from reward import StepInfo

logger = logging.getLogger(__name__)

# ── Constants matching phase2-demo.py ────────────────────────────────────────
IDLE_TIMEOUT_S = 15.0          # seconds idle before container goes cold
MS_TO_S        = 1 / 1000.0
NUM_IOT        = 200

HUAWEI_CSV = os.path.join(SIM_DIR, "huawei-data", "day_00.csv")
NODE_CSV   = os.path.join(SIM_DIR, "openb_node_list_all_node.csv")


# =============================================================================
# Topology builder (mirrors build_full_topology from phase2-demo.py)
# =============================================================================
def _build_topology():
    """Returns (topology, ordered_node_names) matching node_embeddings.pt row order."""
    from sim.topology import Topology
    from skippy.core.utils import parse_size_string

    t = Topology()
    cloud_names: List[str] = []
    edge_names:  List[str] = []
    iot_names:   List[str] = []
    pop_names: List[str] = []

    # Cloud — from CSV
    if os.path.exists(NODE_CSV):
        df = pd.read_csv(NODE_CSV)
        cloud_ether = []
        for _, row in df.iterrows():
            name = str(row["sn"])
            cap  = Capacity(cpu_millis=int(row["cpu_milli"]),
                            memory=parse_size_string(f"{int(row['memory_mib'])}Mi"))
            cloud_ether.append(Node(name, capacity=cap))
            cloud_names.append(name)
    else:
        cloud_ether = [Node(f"cloud-node-{i}", capacity=Capacity(cpu_millis=64000, memory=256*(1<<30)))
                       for i in range(1524)]
        cloud_names = [n.name for n in cloud_ether]

    for idx, rack in enumerate([cloud_ether[i:i+40] for i in range(0, len(cloud_ether), 40)]):
        bh = f"cloud_rack_{idx}"
        LANCell(rack, backhaul=bh).materialize(t)
        t.add_connection(Connection(bh, "internet_cloud", latency=0.5))

    # Edge
    rng = random.Random(42)
    pop_latencies = [10.0, 15.0, 25.0, 35.0, 50.0]
    pop_backhauls = []
    for pop_idx in range(5):
        pop_names.append(f"internet_edge_pop_{pop_idx}")
        pop_nodes = []
        for j in range(10):
            i = pop_idx * 10 + j
            name = f"edge-{i}"
            cap  = Capacity(cpu_millis=rng.choice([4000, 8000, 16000]),
                            memory=rng.choice([16, 32, 64])*(1<<30))
            pop_nodes.append(Node(name, capacity=cap))
            edge_names.append(name)
        bh = pop_names[-1]
        LANCell(pop_nodes, backhaul=bh).materialize(t)
        pop_backhauls.append(bh)
        t.add_connection(Connection(bh, "internet_cloud", latency=pop_latencies[pop_idx]))

    # IoT
    for i in range(NUM_IOT):
        name = f"iot-gw-{i}"
        cap  = Capacity(cpu_millis=2000, memory=2*(1<<30))
        iot  = Node(name, capacity=cap)
        pop  = pop_backhauls[i % len(pop_backhauls)]
        LANCell([iot], backhaul=UpDownLink(50, 10, backhaul=pop,
                                           latency_dist=qos_latency.mobile_isp)).materialize(t)
        iot_names.append(name)

    t.init_docker_registry()
    ordered_names = cloud_names + edge_names + iot_names
    return t, ordered_names

# Runtime-only topology drift: periodically degrades a POP, marks edge nodes offline/recovering,
# and reassigns nearby gateways to adjacent POPs, simulating realistic edge churn in latency and reachability
# without changing the static node-embedding inputs that the GAT and policy consume.


class TopologyDriftManager:
    """Minutes-scale topology drift: offline/recovering/healthy states + local gateway handoff."""

    def __init__(
        self,
        pop_names: List[str],
        edge_nodes: List[str],
        iot_gateways: List[str],
        seed: int = 42,
        # Small churn: frequent local outages or link degradation, roughly every 1-5 minutes.
        small_churn_window: tuple[float, float] = (60.0, 300.0),
        # Moderate drift: POP degradation or temporary cluster instability, roughly every 10-30 minutes.
        moderate_drift_window: tuple[float, float] = (600.0, 1800.0),
        # Large drift: whole-region disconnects or re-routing changes, roughly every 30-120 minutes.
        large_drift_window: tuple[float, float] = (1800.0, 7200.0),
        # During recovery, a node is visible but degraded and slower to return to full health.
        recovering_multiplier: float = 2.5,
        # While offline, a node effectively becomes unusable and is treated as a hard path disruption.
        offline_multiplier: float = 10.0,
        # Number of edge nodes to take offline/recover together within the same POP-level event.
        node_failure_count: int = 2,
        # Number of nearby gateways to reassigned to adjacent POPs during one handoff event.
        gateway_handoff_count: int = 2,
    ):
        self.rng = random.Random(seed)
        self.pop_names = list(pop_names)
        self.edge_nodes = list(edge_nodes)
        self.iot_gateways = list(iot_gateways)
        self.small_churn_window = small_churn_window
        self.moderate_drift_window = moderate_drift_window
        self.large_drift_window = large_drift_window
        self.recovering_multiplier = recovering_multiplier
        self.offline_multiplier = offline_multiplier
        self.node_failure_count = node_failure_count
        self.gateway_handoff_count = gateway_handoff_count
        self.edge_pop = {n: self.pop_names[i % len(self.pop_names)] for i, n in enumerate(self.edge_nodes)}
        self.iot_pop = {g: self.pop_names[self.rng.randrange(len(self.pop_names))] for g in self.iot_gateways}
        self.node_state = {n: "healthy" for n in self.edge_nodes}
        self.link_delay = {p: 1.0 for p in self.pop_names}
        self.schedule: List[dict] = []
        self.next_drift_time = 0.0
        self.topology_version = 0

    def reset(self, sim_time_s: float = 0.0):
        self.node_state = {n: "healthy" for n in self.edge_nodes}
        self.link_delay = {p: 1.0 for p in self.pop_names}
        self.iot_pop = {g: self.pop_names[self.rng.randrange(len(self.pop_names))] for g in self.iot_gateways}
        self.schedule = []
        self.topology_version = 0
        self.next_drift_time = sim_time_s + self._sample_interval()

    def _sample_interval(self) -> float:
        bucket = self.rng.random()
        if bucket < 0.6:
            lo, hi = self.small_churn_window
        elif bucket < 0.9:
            lo, hi = self.moderate_drift_window
        else:
            lo, hi = self.large_drift_window
        return self.rng.uniform(lo, hi)

    def _adjacent_pop(self, pop_name: str) -> str:
        idx = self.pop_names.index(pop_name)
        return self.pop_names[(idx + 1) % len(self.pop_names)]

    def is_online(self, node_name: str) -> bool:
        return node_name not in self.node_state or self.node_state.get(node_name, "healthy") != "offline"

    def latency_multiplier(self, node_name: str) -> float:
        state = self.node_state.get(node_name, "healthy")
        if state == "recovering":
            return self.recovering_multiplier
        if state == "offline":
            return self.offline_multiplier
        return self.link_delay.get(self.edge_pop.get(node_name, self.pop_names[0]), 1.0)

    def update(self, sim_time_s: float):
        if sim_time_s < self.next_drift_time:
            return None

        pop = self.rng.choice(self.pop_names)
        candidates = [n for n, p in self.edge_pop.items() if p == pop]
        if candidates:
            changed = self.rng.sample(candidates, min(self.node_failure_count, len(candidates)))
            for node in changed:
                state = self.node_state.get(node, "healthy")
                if state == "healthy":
                    self.node_state[node] = "offline"
                elif state == "offline":
                    self.node_state[node] = "recovering"
                else:
                    self.node_state[node] = "healthy"
            self.link_delay[pop] = self.rng.uniform(1.5, 5.0)

        gw_candidates = [g for g, p in self.iot_pop.items() if p == pop]
        for gw in self.rng.sample(gw_candidates, min(self.gateway_handoff_count, len(gw_candidates))) if gw_candidates else []:
            self.iot_pop[gw] = self._adjacent_pop(pop)

        event = {
            "time_s": float(sim_time_s),
            "pop": pop,
            "nodes": sorted(candidates if 'candidates' in locals() else []),
            "gateways": sorted(gw_candidates if 'gw_candidates' in locals() else []),
            "changes": {n: self.node_state.get(n, "healthy") for n in (candidates if 'candidates' in locals() else [])},
            "version": self.topology_version,
        }
        self.schedule.append(event)
        self.topology_version += 1
        self.next_drift_time = sim_time_s + self._sample_interval()
        return event


# =============================================================================
# Huawei trace loader
# =============================================================================
def _load_trace(max_time_s: float = 3600.0, start_time_s: float = 0.0, max_fns: int = 20) -> pd.DataFrame:
    """
    Returns a DataFrame sorted by 'time' with columns:
        time, fn_name, cold_cost_s, exec_time_s
    Only the top-`max_fns` functions by invocation count are included.
    """
    df = pd.read_csv(HUAWEI_CSV, usecols=["time", "funcName",
                                           "totalCost_cold_start", "schedulingCost"])
    df = df.dropna(subset=["time", "funcName"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    df = df[(df["time"] >= start_time_s) & (df["time"] <= max_time_s)].sort_values("time").reset_index(drop=True)

    top_fns = set(df["funcName"].value_counts().head(max_fns).index.astype(str))
    df["fn_name"] = df["funcName"].apply(
        lambda v: f"huawei-fn-{v}" if str(v) in top_fns else "huawei-fn-tail"
    )
    df["cold_cost_s"]  = df["totalCost_cold_start"].fillna(1.0).clip(lower=0.01)
    df["exec_time_s"]  = df["schedulingCost"].fillna(0.1).clip(lower=0.01)
    return df[["time", "fn_name", "cold_cost_s", "exec_time_s"]]


# =============================================================================
# Per-node state model
# =============================================================================
class NodeStateModel:
    """Maintains lightweight per-node utilization/queue/container state."""

    def __init__(self, num_nodes: int, seed: int = 42):
        self.num_nodes = num_nodes
        self.rng = np.random.default_rng(seed)
        self.cpu_util       = np.zeros(num_nodes, dtype=np.float32)
        self.mem_util       = np.zeros(num_nodes, dtype=np.float32)
        self.queue_length   = np.zeros(num_nodes, dtype=np.float32)
        self.warm_containers = np.zeros(num_nodes, dtype=np.int32)
        self.active_containers = np.zeros(num_nodes, dtype=np.int32)
        self.running_functions = np.zeros(num_nodes, dtype=np.int32)
        # CPU capacities (milliCPUs) for hard-cap masking
        self.cpu_capacity_millis = np.full(num_nodes, 8000, dtype=np.float32)

    def reset(self):
        self.cpu_util[:]        = self.rng.uniform(0.05, 0.25, self.num_nodes)
        self.mem_util[:]        = self.rng.uniform(0.05, 0.25, self.num_nodes)
        self.queue_length[:]    = 0.0
        self.warm_containers[:] = self.rng.integers(0, 3, self.num_nodes)
        self.active_containers[:] = 0
        self.running_functions[:] = 0

    def set_capacities(self, node_names: List[str], csv_path: str):
        """Populate real CPU capacities from CSV for accurate masking."""
        if not os.path.exists(csv_path):
            return
        df = pd.read_csv(csv_path)
        name_to_cpu = {str(r["sn"]): int(r["cpu_milli"]) for _, r in df.iterrows()}
        for i, name in enumerate(node_names):
            if name in name_to_cpu:
                self.cpu_capacity_millis[i] = name_to_cpu[name]

    def node_metrics_array(self) -> np.ndarray:
        idle = np.maximum(self.warm_containers - self.running_functions, 0)
        return np.stack([
            self.cpu_util,
            self.mem_util,
            self.queue_length,
            self.active_containers.astype(np.float32),
            self.warm_containers.astype(np.float32),
            self.running_functions.astype(np.float32),
            idle.astype(np.float32),
        ], axis=1).astype(np.float32)

    def action_mask(self, hard_threshold: float = 0.95) -> np.ndarray:
        return (self.cpu_util < hard_threshold) & (self.mem_util < hard_threshold)

    def apply_action(self, node_id: int, prewarm: int,
                     cold_start: bool, decay: float = 0.9
                     ) -> Tuple[float, float, float]:
        """Update state for chosen node; decay all others. Returns (cpu_after, mem_after, q_delta)."""
        prev_q = float(self.queue_length[node_id])

        if cold_start:
            self.active_containers[node_id] += 1
        else:
            self.warm_containers[node_id] = max(0, self.warm_containers[node_id] - 1)

        self.running_functions[node_id] += 1
        if prewarm == 1:
            self.warm_containers[node_id] += 1

        new_q = max(0.0, prev_q - 1.0) + float(np.random.poisson(0.2))
        self.queue_length[node_id] = new_q

        self.cpu_util[node_id] = min(1.0, self.cpu_util[node_id] * decay + 0.05)
        self.mem_util[node_id] = min(1.0, self.mem_util[node_id] * decay + (0.04 + 0.01 * prewarm))
        self.running_functions[node_id] = max(0, self.running_functions[node_id] - 1)

        # Decay untouched nodes
        mask = np.ones(self.num_nodes, dtype=bool)
        mask[node_id] = False
        self.cpu_util[mask] *= decay
        self.mem_util[mask] *= decay
        self.queue_length[mask] = np.maximum(0.0, self.queue_length[mask] - 1.0)

        return (float(self.cpu_util[node_id]),
                float(self.mem_util[node_id]),
                new_q - prev_q)


# =============================================================================
# Main Adapter
# =============================================================================
class FaasSimAdapter(ClusterSimulatorInterface):
    """
    ClusterSimulatorInterface backed by real Huawei trace + ether topology.

    Each step() corresponds to one FaaS invocation from the trace:
      1. Look up the request's cold-start cost and exec time from the Huawei CSV.
      2. Compute network RTT from a random IoT gateway to the chosen node
         using the pre-cached ether routing table.
      3. Determine warm/cold status via per-function last-invocation tracking.
      4. Compute realistic three-term latency (same formula as phase2-demo.py).
      5. Update the per-node state model and return Observation + StepInfo.
    """

    def __init__(
        self,
        env_config: EnvConfig,
        node_embeddings: np.ndarray,
        max_time_s: float = 3600.0,
        start_time_s: float = 0.0,
        seed: int = 42,
    ):
        self.config          = env_config
        self.node_embeddings = node_embeddings
        self.max_time_s      = max_time_s
        self.start_time_s    = start_time_s
        self.rng             = random.Random(seed)
        self.np_rng          = np.random.default_rng(seed)

        logger.info("FaasSimAdapter: building ether topology (1774 nodes)…")
        self._topology, self._node_names = _build_topology()
        self.num_nodes = len(self._node_names)
        if self.num_nodes != env_config.num_nodes:
            logger.warning(
                "Topology has %d nodes but EnvConfig.num_nodes=%d — updating config to match.",
                self.num_nodes, env_config.num_nodes
            )
            env_config.num_nodes = self.num_nodes

        self._pop_names = [f"internet_edge_pop_{i}" for i in range(5)]
        self._edge_names = [f"edge-{i}" for i in range(50)]
        self._iot_names = [f"iot-gw-{i}" for i in range(NUM_IOT)]
        self._topology_drift = TopologyDriftManager(self._pop_names, self._edge_names, self._iot_names, seed=seed + 7)

        # name → row index (for fast lookup of chosen node in step())
        self._name_to_idx = {n: i for i, n in enumerate(self._node_names)}

        # Pre-cache IoT → node RTTs (random sample to keep memory bounded)
        logger.info("FaasSimAdapter: pre-computing network RTT cache…")
        self._rtt_cache: dict = {}
        self._precompute_rtt_sample()

        logger.info(f"FaasSimAdapter: loading Huawei trace (time window: [{start_time_s}s, {max_time_s}s])…")
        self._trace = _load_trace(max_time_s=max_time_s, start_time_s=start_time_s)
        self._request_iter = iter([])  # reset() initialises this
        self._step_count   = 0
        self._trace_idx    = 0

        # Container warm/cold tracking per function (sim-time in seconds)
        self._last_invocation: dict = {}
        self._warm_set: set = set()      # pre-warmed function names
        self._sim_time: float = 0.0

        # Per-node dynamic state
        self._node_state = NodeStateModel(self.num_nodes, seed=seed)
        self._node_state.set_capacities(self._node_names, NODE_CSV)

        # Load transformer_v2 predictions for real forecast vectors
        self._predictions_table = self._load_transformer_predictions()
        self._current_forecast = self._make_forecast(0)

    # ------------------------------------------------------------------
    # Transformer_v2 Forecast Loader
    # ------------------------------------------------------------------
    def _load_transformer_predictions(self) -> dict[int, np.ndarray]:
        """Loads transformer_v2/predictions.csv into a function_idx -> forecast_vector dict."""
        preds_csv = os.path.join(os.path.dirname(__file__), "..", "transformer_v2", "predictions.csv")
        if not os.path.exists(preds_csv):
            logger.warning("transformer_v2/predictions.csv not found, using fallback forecasts.")
            return {}

        df = pd.read_csv(preds_csv)
        # Filter for minute_offset == 1 (1-minute ahead forecast horizon)
        offset_1 = df[df["minute_offset"] == 1]
        table: dict[int, np.ndarray] = {}

        for _, row in offset_1.iterrows():
            fn_idx = int(row["function_idx"])
            mean = float(row["mean"])
            std = float(row["std"])
            cold_risk = float(row["cold_start_risk"])
            arrival_rate = max(0.01, mean / 60.0)

            # [expected_requests, arrival_rate, cold_start_probability, sigma]
            table[fn_idx] = np.array([mean, arrival_rate, cold_risk, std], dtype=np.float32)

        logger.info("FaasSimAdapter: Loaded %d real function forecasts from transformer_v2/predictions.csv", len(table))
        return table

    # ------------------------------------------------------------------
    # RTT pre-computation
    # ------------------------------------------------------------------
    def _precompute_rtt_sample(self):
        """Cache RTT from 5 sample IoT gateways to all non-IoT nodes."""
        iot_samples = [f"iot-gw-{i}" for i in range(0, NUM_IOT, NUM_IOT // 5)]
        for src in iot_samples:
            for dst_name in self._node_names:
                if dst_name.startswith("iot"):
                    continue
                key = (src, dst_name)
                try:
                    route = self._topology.route_by_node_name(src, dst_name)
                    self._rtt_cache[key] = route.rtt * MS_TO_S
                except Exception:
                    self._rtt_cache[key] = 0.035  # fallback 35 ms

    def _get_rtt(self, node_name: str) -> float:
        src = f"iot-gw-{self.rng.randint(0, NUM_IOT - 1)}"
        sample_src = f"iot-gw-{(int(src.split('-')[-1]) // (NUM_IOT // 5)) * (NUM_IOT // 5)}"
        base = self._rtt_cache.get((sample_src, node_name), 0.035)
        if not self._topology_drift.is_online(node_name):
            return base * 10.0
        return base * self._topology_drift.latency_multiplier(node_name)

    # ------------------------------------------------------------------
    # Forecast helpers
    # ------------------------------------------------------------------
    def _make_forecast(self, trace_idx: int) -> np.ndarray:
        """Build a 4-dim forecast vector [expected_requests, arrival_rate, cold_start_probability, sigma]
        from transformer_v2 predictions.csv for the function in the current trace row.
        """
        if trace_idx >= len(self._trace):
            return np.array([1.0, 0.016, 0.3, 0.5], dtype=np.float32)

        row = self._trace.iloc[trace_idx]
        fn_name = str(row["fn_name"])  # e.g., 'huawei-fn-210'

        # Extract integer function ID if present
        fn_id = None
        if fn_name.startswith("huawei-fn-") and fn_name != "huawei-fn-tail":
            try:
                fn_id = int(fn_name.replace("huawei-fn-", ""))
            except ValueError:
                pass

        if fn_id is not None and fn_id in self._predictions_table:
            return self._predictions_table[fn_id]

        # Fallback heuristic if function not in predictions table
        cold_prob = float(np.clip(row["cold_cost_s"] / 5.0, 0.0, 1.0))
        arrival_rate = 1.0 / max(0.1, float(row["exec_time_s"]))
        sigma = float(row["cold_cost_s"]) * 0.1
        return np.array([1.0, arrival_rate, cold_prob, sigma], dtype=np.float32)

    # ------------------------------------------------------------------
    # ClusterSimulatorInterface
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.rng = random.Random(seed)
            self.np_rng = np.random.default_rng(seed)

        self._trace_idx       = 0
        self._step_count      = 0
        self._sim_time        = float(self.start_time_s)
        self._last_invocation = {}
        self._node_state.reset()
        self._topology_drift.reset(self.start_time_s)
        self._current_forecast = self._make_forecast(0)

        return self._make_observation()

    def step(self, node_id: int, prewarm: int) -> Tuple[Observation, StepInfo, bool]:
        row = self._trace.iloc[self._trace_idx]
        self._sim_time = float(row["time"])
        self._topology_drift.update(self._sim_time)

        mask = self._node_state.action_mask()
        mask = mask & np.array([self._topology_drift.is_online(n) for n in self._node_names], dtype=bool)
        forecast = self._current_forecast

        if not mask[node_id]:
            # Invalid action: treat as failed request
            info = StepInfo(
                success=False,
                latency_ms=self.config.sla_latency_ms * 5.0,
                cold_start=True,
                sla_violated=True,
                node_cpu_util_after=float(self._node_state.cpu_util[node_id]),
                node_mem_util_after=float(self._node_state.mem_util[node_id]),
                queue_length_delta=0.0,
                prewarm_action=int(prewarm),
                prewarm_justified=bool(forecast[2] > 0.5),
                idle_warm_containers=int(max(
                    self._node_state.warm_containers[node_id]
                    - self._node_state.running_functions[node_id], 0)),
                failure=True,
                migration=False,
            )
        else:
            fn_name    = str(row["fn_name"])
            cold_cost  = float(row["cold_cost_s"])
            exec_time  = float(row["exec_time_s"])
            node_name  = self._node_names[node_id]

            # Advance sim clock
            self._sim_time = float(row["time"])

            # 1. Network RTT
            rtt_s = self._get_rtt(node_name)

            # 2. Cold/warm decision
            # If function hasn't been invoked recently AND hasn't been pre-warmed, it's cold.
            last = self._last_invocation.get(fn_name, -9999.0)
            was_idle = (self._sim_time - last) > IDLE_TIMEOUT_S
            
            # Expire warm set entries that exceeded idle timeout
            if was_idle and fn_name in self._warm_set:
                self._warm_set.remove(fn_name)

            # Pre-warm action (prewarm == 1) pre-warms the container prior to serving, avoiding cold start!
            if prewarm == 1:
                self._warm_set.add(fn_name)

            is_cold = was_idle and (fn_name not in self._warm_set)

            # 3. Total latency (mirrors ColdStartAwareSimulator.invoke)
            latency_s  = rtt_s + (cold_cost if is_cold else 0.0) + exec_time
            latency_ms = latency_s * 1000.0
            sla_ok     = latency_ms <= self.config.sla_latency_ms

            # 4. Update warm/cold tracking
            self._last_invocation[fn_name] = self._sim_time

            # 5. Update node state
            cpu_after, mem_after, q_delta = self._node_state.apply_action(
                node_id, prewarm, cold_start=is_cold
            )
            idle_warm = int(max(
                self._node_state.warm_containers[node_id]
                - self._node_state.running_functions[node_id], 0))

            info = StepInfo(
                success=True,
                latency_ms=float(latency_ms),
                cold_start=bool(is_cold),
                sla_violated=not sla_ok,
                node_cpu_util_after=cpu_after,
                node_mem_util_after=mem_after,
                queue_length_delta=float(q_delta),
                prewarm_action=int(prewarm),
                prewarm_justified=bool(forecast[2] > 0.5),
                idle_warm_containers=idle_warm,
                failure=False,
                migration=False,
                fn_name=fn_name,
                rtt_ms=float(rtt_s * 1000.0),
            )

        # Advance trace pointer
        self._trace_idx = min(self._trace_idx + 1, len(self._trace) - 1)
        self._step_count += 1
        done = (self._step_count >= self.config.episode_length
                or self._trace_idx >= len(self._trace) - 1)

        self._current_forecast = self._make_forecast(self._trace_idx)
        return self._make_observation(), info, done

    # ------------------------------------------------------------------
    def _make_observation(self) -> Observation:
        mask = self._node_state.action_mask()
        mask = mask & np.array([self._topology_drift.is_online(n) for n in self._node_names], dtype=bool)
        return Observation(
            forecast=self._current_forecast,
            node_metrics=self._node_state.node_metrics_array(),
            node_embeddings=self.node_embeddings,
            action_mask=mask,
        )
