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
from typing import Any, List, Tuple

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
        pop_nodes = []
        for j in range(10):
            i = pop_idx * 10 + j
            name = f"edge-{i}"
            cap  = Capacity(cpu_millis=rng.choice([4000, 8000, 16000]),
                            memory=rng.choice([16, 32, 64])*(1<<30))
            pop_nodes.append(Node(name, capacity=cap))
            edge_names.append(name)
        bh = f"internet_edge_pop_{pop_idx}"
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
    # Row order in node_embeddings.pt: cloud first, then edge, then IoT
    ordered_names = cloud_names + edge_names + iot_names
    return t, ordered_names


# =============================================================================
# Huawei trace loader
# =============================================================================
def _load_trace(
    trace_path: str = HUAWEI_CSV,
    max_time_s: float = 3600.0,
    start_time_s: float = 0.0,
    max_fns: int = 20,
    normalize_time: bool = True,
) -> pd.DataFrame:
    """
    Returns a DataFrame sorted by 'time' with columns:
        time, fn_name, cold_cost_s, exec_time_s
    Only the top-`max_fns` functions by invocation count are included.
    """
    df = pd.read_csv(trace_path, usecols=["time", "funcName",
                                           "totalCost_cold_start", "schedulingCost"])
    df = df.dropna(subset=["time", "funcName"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    if normalize_time and len(df) > 0:
        base_time = df["time"].min()
        df["time"] = df["time"] - base_time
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
        # Warm container capacities per node (IoT: 0, Edge: 2, Cloud: 5)
        self.warm_capacities = np.ones(num_nodes, dtype=np.int32)

    def reset(self):
        self.cpu_util[:]        = self.rng.uniform(0.05, 0.25, self.num_nodes)
        self.mem_util[:]        = self.rng.uniform(0.05, 0.25, self.num_nodes)
        self.queue_length[:]    = 0.0
        self.warm_containers[:] = 0
        self.active_containers[:] = 0
        self.running_functions[:] = 0

    def sync_container_state(self, warm_containers: dict[tuple[int, str], float]) -> None:
        """Mirror node/function container state into aggregate RL metrics."""
        self.warm_containers[:] = 0
        for node_id, _fn_name in warm_containers:
            self.warm_containers[node_id] += 1

    def set_warm_capacities(self, warm_capacities: np.ndarray) -> None:
        """Set warm capacities to mask out non-compute nodes (e.g. IoT gateways)."""
        self.warm_capacities = np.asarray(warm_capacities, dtype=np.int32)

    def set_capacities(self, node_names: List[str], csv_path: str):
        """Populate real CPU capacities from CSV for accurate masking."""
        if not os.path.exists(csv_path):
            return
        df = pd.read_csv(csv_path)
        name_to_cpu = {str(r["sn"]): int(r["cpu_milli"]) for _, r in df.iterrows()}
        for i, name in enumerate(node_names):
            if name in name_to_cpu:
                self.cpu_capacity_millis[i] = name_to_cpu[name]

    def node_metrics_array(self, fn_name: str = "", warm_containers_dict: dict | None = None) -> np.ndarray:
        idle = np.maximum(self.warm_containers - self.running_functions, 0)
        # Build per-node indicator: 1.0 if the *current function* has a warm
        # container on that node, 0.0 otherwise.  This is the key signal the
        # orchestrator was missing: an aggregate warm_containers count doesn't
        # tell you whether THIS specific function is warm on a given node.
        if fn_name and warm_containers_dict is not None:
            warm_for_fn = np.array(
                [(i, fn_name) in warm_containers_dict for i in range(self.num_nodes)],
                dtype=np.float32,
            )
        else:
            warm_for_fn = np.zeros(self.num_nodes, dtype=np.float32)
        return np.stack([
            self.cpu_util,
            self.mem_util,
            self.queue_length,
            self.active_containers.astype(np.float32),
            self.warm_containers.astype(np.float32),
            self.running_functions.astype(np.float32),
            idle.astype(np.float32),
            warm_for_fn,
        ], axis=1).astype(np.float32)

    def action_mask(self, hard_threshold: float = 0.95) -> np.ndarray:
        compute_capable = self.warm_capacities > 0
        return compute_capable & (self.cpu_util < hard_threshold) & (self.mem_util < hard_threshold)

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
        trace_path: str | None = None,
        max_time_s: float = 3600.0,
        start_time_s: float = 0.0,
        seed: int = 42,
        forecast_provider: Any | None = None,
        max_warm_per_node: int | None = None,
        forecast_gate_prewarm: bool | None = None,
        max_warm_cloud: int | None = None,
        max_warm_edge: int | None = None,
        max_warm_iot: int | None = None,
    ):
        self.config          = env_config
        self.node_embeddings = node_embeddings
        self.trace_path      = trace_path or HUAWEI_CSV
        self.max_time_s      = max_time_s
        self.start_time_s    = start_time_s
        self.rng             = random.Random(seed)
        self.np_rng          = np.random.default_rng(seed)
        self.forecast_provider = forecast_provider
        self._last_forecast_refresh_time = float("-inf")
        self.forecast_gate_prewarm = (
            forecast_gate_prewarm if forecast_gate_prewarm is not None else getattr(env_config, "forecast_gate_prewarm", False)
        )

        logger.info("FaasSimAdapter: building ether topology (1773 compute nodes)…")
        self._topology, self._node_names = _build_topology()
        self.num_nodes = len(self._node_names)
        if self.num_nodes != env_config.num_nodes:
            logger.warning(
                "Topology has %d nodes but EnvConfig.num_nodes=%d — updating config to match.",
                self.num_nodes, env_config.num_nodes
            )
            env_config.num_nodes = self.num_nodes

        # Heterogeneous node tier warm container capacities:
        # Cloud: 5, Edge: 2, IoT: 0 (or overridden via args / uniform override)
        c_cloud = max_warm_cloud if max_warm_cloud is not None else getattr(env_config, "max_warm_cloud", 5)
        c_edge  = max_warm_edge  if max_warm_edge  is not None else getattr(env_config, "max_warm_edge", 2)
        c_iot   = max_warm_iot   if max_warm_iot   is not None else getattr(env_config, "max_warm_iot", 0)
        uniform_override = max_warm_per_node if max_warm_per_node is not None else getattr(env_config, "max_warm_per_node", None)

        self._node_warm_capacities = np.zeros(self.num_nodes, dtype=np.int32)
        for i, name in enumerate(self._node_names):
            if uniform_override is not None:
                self._node_warm_capacities[i] = uniform_override
            elif name.startswith("iot-"):
                self._node_warm_capacities[i] = c_iot
            elif name.startswith("edge-"):
                self._node_warm_capacities[i] = c_edge
            else:
                self._node_warm_capacities[i] = c_cloud

        # name → row index (for fast lookup of chosen node in step())
        self._name_to_idx = {n: i for i, n in enumerate(self._node_names)}

        # Pre-cache IoT → node RTTs (random sample to keep memory bounded)
        logger.info("FaasSimAdapter: pre-computing network RTT cache…")
        self._rtt_cache: dict = {}
        self._precompute_rtt_sample()

        logger.info(f"FaasSimAdapter: loading Huawei trace {self.trace_path} (time window: [{start_time_s}s, {max_time_s}s])…")
        self._trace = _load_trace(trace_path=self.trace_path, max_time_s=max_time_s, start_time_s=start_time_s)
        self._request_iter = iter([])  # reset() initialises this
        self._step_count   = 0
        self._trace_idx    = 0

        # Container state is scoped to the selected node and function.
        self._warm_containers: dict[tuple[int, str], float] = {}
        self._sim_time: float = 0.0

        # Per-node dynamic state
        self._node_state = NodeStateModel(self.num_nodes, seed=seed)
        self._node_state.set_capacities(self._node_names, NODE_CSV)
        self._node_state.set_warm_capacities(self._node_warm_capacities)

        # Load transformer_v2 predictions for real forecast vectors
        self._predictions_table = self._load_transformer_predictions()
        self._current_forecast = self._make_forecast(0)

    def _manage_warm_container(self, node_id: int, fn_name: str, sim_time: float) -> None:
        """
        Maintains warm container state per (node, fn) under heterogeneous node tier constraints:
        IoT: 0 containers max, Edge: 2 containers max, Cloud: 5 containers max.
        If node has reached its tier capacity, applies LRU eviction.
        """
        cap = int(self._node_warm_capacities[node_id])
        if cap <= 0:
            return

        key = (node_id, fn_name)
        if key in self._warm_containers:
            self._warm_containers[key] = sim_time
            return

        # Check existing warm containers on this node
        node_containers = [
            (k, t) for k, t in self._warm_containers.items() if k[0] == node_id
        ]
        if len(node_containers) >= cap:
            # LRU eviction: find oldest container on this node
            oldest_key = min(node_containers, key=lambda item: item[1])[0]
            del self._warm_containers[oldest_key]

        self._warm_containers[key] = sim_time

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
        # Use nearest cached IoT source
        sample_src = f"iot-gw-{(int(src.split('-')[-1]) // (NUM_IOT // 5)) * (NUM_IOT // 5)}"
        return self._rtt_cache.get((sample_src, node_name), 0.035)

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

        if fn_id is not None and len(self._predictions_table) > 0:
            slot_id = fn_id if fn_id in self._predictions_table else (fn_id % len(self._predictions_table))
            if slot_id in self._predictions_table:
                return self._predictions_table[slot_id]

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
        self._sim_time        = 0.0
        self._warm_containers = {}
        self._last_forecast_refresh_time = float("-inf")
        self._node_state.reset()
        self._current_forecast = self._make_forecast(0)

        return self._make_observation()

    def step(self, node_id: int, prewarm: int) -> Tuple[Observation, StepInfo, bool]:
        mask = self._node_state.action_mask()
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
            row        = self._trace.iloc[self._trace_idx]
            fn_name    = str(row["fn_name"])
            cold_cost  = float(row["cold_cost_s"])
            exec_time  = float(row["exec_time_s"])
            node_name  = self._node_names[node_id]

            # Advance sim clock
            self._sim_time = float(row["time"])
            self._refresh_forecast_provider()
            forecast = self._forecast_for_request(fn_name)

            # 1. Network RTT
            rtt_s = self._get_rtt(node_name)

            # 2. Cold/warm decision. Expiration is based on simulated time.
            self._expire_warm_containers(self._sim_time)
            container_key = (node_id, fn_name)

            # Check if container is already warm from prior invocation/prewarm
            already_warm = container_key in self._warm_containers

            # 3. Apply capacity and forecast gating on prewarm action
            effective_prewarm = prewarm
            node_warm_cap = int(self._node_warm_capacities[node_id])

            # IoT nodes have capacity=0 and can never host warm containers
            if node_warm_cap <= 0:
                effective_prewarm = 0

            threshold = getattr(self.config, "prewarm_forecast_threshold", 0.5)
            if self.forecast_gate_prewarm and effective_prewarm == 1:
                if float(forecast[2]) <= threshold:
                    effective_prewarm = 0

            # Proactive prewarm eliminates the cold start on nodes with capacity
            if already_warm:
                is_cold = False
            elif effective_prewarm == 1 and node_warm_cap > 0:
                is_cold = False
            else:
                is_cold = True

            # 4. Total latency (mirrors ColdStartAwareSimulator.invoke)
            latency_s  = rtt_s + (cold_cost if is_cold else 0.0) + exec_time
            latency_ms = latency_s * 1000.0
            sla_deadline_s = max(
                getattr(self.config, "sla_stretch_factor", 1.25) * exec_time,
                exec_time + getattr(self.config, "sla_slack_ms", 50.0) / 1000.0
            )
            sla_ok = latency_s <= sla_deadline_s

            # 5. Keep the selected function container warm after service (and apply prewarm budget)
            self._manage_warm_container(node_id, fn_name, self._sim_time)

            # 6. Update node state
            cpu_after, mem_after, q_delta = self._node_state.apply_action(
                node_id, effective_prewarm, cold_start=is_cold
            )
            self._node_state.sync_container_state(self._warm_containers)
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
                prewarm_action=int(effective_prewarm),
                prewarm_justified=bool(float(forecast[2]) > threshold and not already_warm),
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

        if self.forecast_provider is None:
            self._current_forecast = self._make_forecast(self._trace_idx)
        return self._make_observation(), info, done

    def _refresh_forecast_provider(self) -> None:
        """Refresh an injected provider once per configured simulation interval."""
        if self.forecast_provider is None:
            return
        interval = max(float(self.config.transformer_refresh_interval_s), 1.0)
        if self._sim_time - self._last_forecast_refresh_time < interval:
            return
        refresh = getattr(self.forecast_provider, "refresh", None)
        if refresh is None:
            raise TypeError("forecast_provider must expose refresh(sim_time, trace, trace_idx)")
        refresh(self._sim_time, self._trace, self._trace_idx)
        self._last_forecast_refresh_time = self._sim_time

    def _forecast_for_request(self, fn_name: str) -> np.ndarray:
        """Read the latest provider forecast for one function."""
        if self.forecast_provider is None:
            return self._current_forecast
        forecast = self.forecast_provider.forecast(fn_name, self._sim_time)
        values = np.asarray(forecast, dtype=np.float32)
        if values.shape != (self.config.forecast_feature_dim,):
            raise ValueError(
                f"forecast provider returned shape {values.shape}, expected "
                f"({self.config.forecast_feature_dim},)"
            )
        self._current_forecast = values
        return values

    def _expire_warm_containers(self, sim_time: float) -> None:
        """Remove node/function containers idle longer than the timeout."""
        expired = [
            key for key, last_used in self._warm_containers.items()
            if sim_time - last_used > IDLE_TIMEOUT_S
        ]
        for key in expired:
            del self._warm_containers[key]

    def warm_container_state(self) -> dict[tuple[int, str], float]:
        """Return a copy of active node/function warm-container state."""
        return dict(self._warm_containers)

    # ------------------------------------------------------------------
    def _make_observation(self) -> Observation:
        # Identify the function for the NEXT request (what the agent is about
        # to schedule) so the warm_for_current_fn column reflects the right fn.
        if self._trace_idx < len(self._trace):
            next_fn_name = str(self._trace.iloc[self._trace_idx]["fn_name"])
        else:
            next_fn_name = ""
        return Observation(
            forecast=self._current_forecast,
            node_metrics=self._node_state.node_metrics_array(
                fn_name=next_fn_name,
                warm_containers_dict=self._warm_containers,
            ),
            node_embeddings=self.node_embeddings,
            action_mask=self._node_state.action_mask(),
        )

