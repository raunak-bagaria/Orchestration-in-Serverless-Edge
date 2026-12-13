"""
eval_baselines.py
=================
Unified baseline evaluation script for the paper's Section 5.3 & 6.

Runs SIX scheduling strategies on the same Huawei trace + ether topology
and saves all metrics to results/baseline_results.csv.

Strategies:
  1. RANDOM            — random feasible placement (from phase2-demo.py)
  2. ROUND_ROBIN       — cycle through schedulable nodes in order
  3. LEAST_LOADED      — route to feasible node with lowest current CPU load
  4. CLOSEST_NODE      — greedy proximity: lowest RTT from a random IoT origin
  5. PREDICTIVE        — Component 1 forecast alerts drive edge placement + pre-warming
  6. GAT_PREDICTIVE    — Component 2: GAT contextual scores + forecast pre-warming

Metrics collected per strategy:
  - Total invocations
  - Cold start count & rate (%)
  - Mean / P95 / P99 end-to-end latency (s)
  - SLA violation rate (latency > SLA_MS / 1000 s)
  - Mean network RTT (ms)

NOTE: this file is a self-contained copy of the simulation infrastructure
from phase2-demo.py (unchanged) + gat_scheduler.py (unchanged) plus the new
schedulers and extended metrics. The originals are intentionally not modified.

Usage:
  cd Orchestration-in-Serverless-Edge/sim
  PYTHONPATH=faas-sim python eval_baselines.py [--max-time 3600] [--out results/baseline_results.csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from skippy.core.utils import parse_size_string

from ether.core import Node, Capacity, Connection
from ether.cell import LANCell, UpDownLink
from ether.qos import latency as qos_latency

from skippy.core.clustercontext import ClusterContext
from skippy.core.model import SchedulingResult, Pod

from sim.benchmark import Benchmark
from sim.core import Environment
from sim.docker import ImageProperties
from sim.faas import (
    Function, FunctionContainer, FunctionDeployment, FunctionImage,
    FunctionRequest, FunctionReplica, FunctionSimulator, SimulatorFactory,
    FunctionState, KubernetesResourceConfiguration, ScalingConfiguration,
)
from sim.faassim import Simulation
from sim.topology import Topology

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SIM_DIR     = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SIM_DIR)
_GAT_DIR     = os.path.join(_PROJECT_DIR, "gat")

HUAWEI_CSV      = os.path.join(_SIM_DIR, "huawei-data",   "day_00.csv")
FORECAST_CSV    = os.path.join(_SIM_DIR, "forecast_output", "cold_start_alerts.csv")
PREDICTIONS_CSV = os.path.join(_PROJECT_DIR, "transformer_v2", "predictions.csv")
NODE_CSV        = os.path.join(_SIM_DIR, "openb_node_list_all_node.csv")
GAT_SCORES      = os.path.join(_GAT_DIR,  "gat_scores.json")

# ---------------------------------------------------------------------------
# Constants (mirror phase2-demo.py exactly)
# ---------------------------------------------------------------------------
IDLE_TIMEOUT = 15.0    # seconds idle → container goes cold
MS_TO_S      = 1 / 1000.0
NUM_IOT      = 200
SLA_S        = 0.200   # 200 ms SLA threshold (seconds)

CONTAINER_IMAGES = [
    ("image-classifier-cpu", "120M", "x86"),
    ("image-classifier-cpu", "110M", "arm32"),
    ("data-aggregator",       "30M",  "x86"),
    ("data-aggregator",       "28M",  "arm32"),
]
_LANGS = ["python3", "python3", "nodejs", "java", "python3"]


# =============================================================================
# 1. NODE MODEL (identical to phase2-demo.py)
# =============================================================================
@dataclass
class NodeSpec:
    name: str
    num_cpus: int
    ram: str
    arch: str = "x86"
    server_type: str = "generic"
    extra_labels: Dict[str, str] = field(default_factory=dict)

    def to_ether_node(self) -> Node:
        capacity = Capacity(cpu_millis=self.num_cpus * 1000,
                            memory=parse_size_string(self.ram))
        labels = {
            "ether.edgerun.io/type":  self.server_type,
            "ether.edgerun.io/model": self.server_type,
            **self.extra_labels,
        }
        return Node(self.name, capacity=capacity, arch=self.arch, labels=labels)


def load_nodes_from_csv(path: str = NODE_CSV) -> List[NodeSpec]:
    if not os.path.exists(path):
        return [NodeSpec(f"cloud-{i}", 64, "256G", server_type="cloud-server") for i in range(5)]
    df = pd.read_csv(path)
    specs = []
    for _, row in df.iterrows():
        gpu_count = int(row.get("gpu", 0) or 0)
        gpu_model = str(row.get("model", "") or "").strip()
        extra: Dict[str, str] = {}
        if gpu_count > 0:
            extra["ether.edgerun.io/capabilities/gpu"] = gpu_model or "unknown"
            extra["ether.edgerun.io/gpu_count"] = str(gpu_count)
        specs.append(NodeSpec(
            name=str(row["sn"]),
            num_cpus=int(row["cpu_milli"]) // 1000,
            ram=f"{int(row['memory_mib'])}Mi",
            server_type="gpu-server" if gpu_count > 0 else "cloud-server",
            extra_labels=extra,
        ))
    return specs


def build_full_topology(num_edge: int = 50, num_iot: int = 200) -> Topology:
    t = Topology()
    cloud_ether = [s.to_ether_node() for s in load_nodes_from_csv()]

    for idx, rack in enumerate([cloud_ether[i:i+40] for i in range(0, len(cloud_ether), 40)]):
        bh = f"cloud_rack_{idx}"
        LANCell(rack, backhaul=bh).materialize(t)
        t.add_connection(Connection(bh, "internet_cloud", latency=0.5))

    rng = random.Random(42)
    edge_ether = [
        NodeSpec(f"edge-{i}", rng.choice([4, 8, 16]), rng.choice(["16G", "32G", "64G"]),
                 server_type="edge-server").to_ether_node()
        for i in range(num_edge)
    ]
    pop_latencies = [10.0, 15.0, 25.0, 35.0, 50.0]
    pop_backhauls = []
    for pop_idx, pop_nodes in enumerate([edge_ether[i::5] for i in range(5)]):
        if not pop_nodes:
            continue
        bh = f"internet_edge_pop_{pop_idx}"
        LANCell(pop_nodes, backhaul=bh).materialize(t)
        pop_backhauls.append(bh)
        t.add_connection(Connection(bh, "internet_cloud", latency=pop_latencies[pop_idx]))

    for i in range(num_iot):
        iot = NodeSpec(f"iot-gw-{i}", 2, "2G", arch="arm32",
                       server_type="iot-gateway").to_ether_node()
        pop = pop_backhauls[i % len(pop_backhauls)] if pop_backhauls else "internet_cloud"
        LANCell([iot], backhaul=UpDownLink(
            50, 10, backhaul=pop, latency_dist=qos_latency.mobile_isp
        )).materialize(t)

    t.init_docker_registry()
    print(f"  Topology: {len(t.get_nodes())} nodes, {len(t.get_links())} links")
    return t


# =============================================================================
# 2. EXTENDED COLD-START-AWARE SIMULATOR (adds per-invocation latency tracking)
# =============================================================================
class ColdStartAwareSimulator(FunctionSimulator):
    """
    Mirrors phase2-demo.py's ColdStartAwareSimulator exactly, but adds:
      - per-invocation total latency list (for P95/P99)
      - SLA violation counter
    """
    last_invocation: Dict[str, float] = {}
    warm_set: set = set()
    cold_start_counts: Dict[str, int] = {}
    total_counts: Dict[str, int] = {}
    network_latencies: Dict[str, list] = {}
    all_e2e_latencies: List[float] = []    # NEW: for P95/P99
    sla_violations: int = 0                # NEW: count of SLA breaches
    _route_cache: Dict[tuple, float] = {}

    def __init__(self, cold_start_s: float, exec_time_s: float):
        self.cold_start_s = cold_start_s
        self.exec_time_s  = max(0.01, exec_time_s)

    def deploy(self, env, replica):
        yield env.timeout(0.5)

    def startup(self, env, replica):
        yield env.timeout(0)

    def setup(self, env, replica):
        yield env.timeout(0)

    def invoke(self, env, replica, request):
        fn  = request.name
        now = env.now

        ColdStartAwareSimulator.total_counts[fn] = \
            ColdStartAwareSimulator.total_counts.get(fn, 0) + 1

        # 1. Network RTT
        net_s = 0.0
        try:
            src = f"iot-gw-{random.randint(0, NUM_IOT - 1)}"
            dst = replica.node.ether_node.name
            key = (src, dst)
            if key in ColdStartAwareSimulator._route_cache:
                net_s = ColdStartAwareSimulator._route_cache[key]
            else:
                route = env.topology.route_by_node_name(src, dst)
                net_s = route.rtt * MS_TO_S
                ColdStartAwareSimulator._route_cache[key] = net_s
        except Exception:
            pass

        ColdStartAwareSimulator.network_latencies.setdefault(fn, []).append(net_s)
        yield env.timeout(net_s)

        # 2. Cold-start penalty
        last   = ColdStartAwareSimulator.last_invocation.get(fn, -9999.0)
        is_cold = (now - last) > IDLE_TIMEOUT and fn not in ColdStartAwareSimulator.warm_set
        cold_s  = 0.0
        if is_cold:
            ColdStartAwareSimulator.cold_start_counts[fn] = \
                ColdStartAwareSimulator.cold_start_counts.get(fn, 0) + 1
            cold_s = self.cold_start_s
            yield env.timeout(cold_s)

        # 3. Execution time
        exec_s = self.exec_time_s * random.uniform(0.9, 1.1)
        yield env.timeout(exec_s)

        ColdStartAwareSimulator.last_invocation[fn] = env.now

        # Record total E2E for percentile calculation
        e2e_s = net_s + cold_s + exec_s
        ColdStartAwareSimulator.all_e2e_latencies.append(e2e_s)
        sla_deadline_s = max(1.25 * exec_s, exec_s + 0.050)
        if e2e_s > sla_deadline_s:
            ColdStartAwareSimulator.sla_violations += 1

    def teardown(self, env, replica):
        yield env.timeout(0)

    @classmethod
    def reset(cls):
        cls.last_invocation    = {}
        cls.warm_set           = set()
        cls.cold_start_counts  = {}
        cls.total_counts       = {}
        cls.network_latencies  = {}
        cls.all_e2e_latencies  = []
        cls.sla_violations     = 0
        cls._route_cache       = {}


class ColdStartSimFactory(SimulatorFactory):
    def __init__(self, cold_costs, exec_times):
        self.cold_costs = cold_costs
        self.exec_times = exec_times

    def create(self, env, fn):
        return ColdStartAwareSimulator(
            self.cold_costs.get(fn.image, 1.0),
            self.exec_times.get(fn.image, 0.1),
        )


# =============================================================================
# 3. WORKLOAD LOADER (identical to phase2-demo.py)
# =============================================================================
def load_workload(path, max_fns=20, max_time_s=3600.0, normalize_time=True):
    df = pd.read_csv(path, usecols=["time", "funcName", "totalCost_cold_start", "schedulingCost"])
    df = df.dropna(subset=["time", "funcName"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    if normalize_time and len(df) > 0:
        base_time = df["time"].min()
        df["time"] = df["time"] - base_time
    df = df[df["time"] <= max_time_s].sort_values("time")

    tracked = set(df["funcName"].value_counts().head(max_fns).index.astype(str))
    df["dep"] = df["funcName"].apply(
        lambda v: f"huawei-fn-{v}" if str(v) in tracked else "huawei-fn-tail"
    )

    deployments, arrivals, cold_costs, exec_times = [], {}, {}, {}
    for dep_name, g in df.groupby("dep", sort=False):
        avg_cold = float(g["totalCost_cold_start"].mean())
        avg_exec = float(g["schedulingCost"].mean()) if "schedulingCost" in g else 0.1
        heavy    = avg_cold >= 1.0
        img      = "image-classifier-cpu" if heavy else "data-aggregator"
        cold_costs[img] = max(cold_costs.get(img, 0), avg_cold)
        exec_times[img] = max(exec_times.get(img, 0), avg_exec)

        image = FunctionImage(image=img)
        res   = KubernetesResourceConfiguration.create_from_str(
            cpu="500m" if heavy else "100m",
            memory="512Mi" if heavy else "128Mi",
        )
        fn  = Function(dep_name, fn_images=[image],
                       labels={"lang": _LANGS[hash(dep_name) % len(_LANGS)]})
        ctr = FunctionContainer(
            image, resource_config=res,
            labels={"placement/tier": "cloud" if heavy else "edge",
                    "placement/gpu": "false"},
        )
        sc = ScalingConfiguration()
        sc.scale_min = 1
        sc.scale_max = 8 if heavy else 12
        deployments.append(FunctionDeployment(fn, [ctr], sc))
        arrivals[dep_name] = g["time"].astype(float).tolist()

    return deployments, arrivals, cold_costs, exec_times


# =============================================================================
# 4. BENCHMARK (identical to phase2-demo.py)
# =============================================================================
def trace_trigger(env, dep, times):
    last = 0.0
    for t in times:
        wait = max(0.0, t - last)
        if wait > 0:
            yield env.timeout(wait)
        env.process(env.faas.invoke(FunctionRequest(dep.name)))
        last = t


class DemoBenchmark(Benchmark):
    def __init__(self, csv, max_t=3600.0):
        self.csv   = csv
        self.max_t = max_t

    def setup(self, env):
        for img, sz, arch in CONTAINER_IMAGES:
            env.container_registry.put(ImageProperties(img, parse_size_string(sz), arch=arch))

    def run(self, env):
        deps, plan, _, _ = load_workload(self.csv, max_time_s=self.max_t)
        for d in deps:
            yield from env.faas.deploy(d)
        for d in deps:
            yield env.process(env.faas.poll_available_replica(d.name))
        procs = []
        for d in deps:
            if arr := plan.get(d.name, []):
                procs.append(env.process(trace_trigger(env, d, arr)))
        for p in procs:
            yield p


# =============================================================================
# 5. SCHEDULERS
# =============================================================================
def _pod_reqs(pod):
    cpu, mem = 0, 0
    for c in pod.spec.containers:
        r = c.resources.requests or {}
        cpu += r.get("cpu", c.resources.default_milli_cpu_request)
        mem += r.get("memory", 0)
    return cpu, mem


# ── 5.1 Random (from phase2-demo.py) ─────────────────────────────────────────
class RandomScheduler:
    """Baseline: random feasible placement."""
    def __init__(self, cluster):
        self.cluster = cluster

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes   = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        return SchedulingResult(random.choice(feasible), len(feasible), [])

    @staticmethod
    def create(env):
        return RandomScheduler(env.cluster)


# ── 5.2 Round Robin (NEW) ─────────────────────────────────────────────────────
class RoundRobinScheduler:
    """
    Cycles through all schedulable nodes in a fixed order, skipping nodes
    that don't have enough resources for the pod. No awareness of RTT, warm
    containers, or forecasts — a classic stateless load-balancing baseline.
    """
    _counter: int = 0

    def __init__(self, cluster):
        self.cluster = cluster

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes    = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        chosen = feasible[RoundRobinScheduler._counter % len(feasible)]
        RoundRobinScheduler._counter += 1
        return SchedulingResult(chosen, len(feasible), [])

    @staticmethod
    def create(env):
        RoundRobinScheduler._counter = 0
        return RoundRobinScheduler(env.cluster)


# ── 5.3 Least Loaded (NEW) ───────────────────────────────────────────────────
class LeastLoadedScheduler:
    """
    Routes to the feasible node with the lowest current CPU allocation
    (allocatable.cpu_millis — used cpu_millis).  Models a simple load-aware
    balancer that knows nothing about network topology or warm containers.
    """
    def __init__(self, cluster):
        self.cluster = cluster

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes    = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        # Highest remaining (allocatable) CPU = least loaded
        chosen = max(feasible, key=lambda n: n.allocatable.cpu_millis)
        return SchedulingResult(chosen, len(feasible), [])

    @staticmethod
    def create(env):
        return LeastLoadedScheduler(env.cluster)


# ── 5.4 Closest Node / Greedy Proximity (NEW) ────────────────────────────────
class ClosestNodeScheduler:
    """
    Greedy proximity: for each request, picks the feasible node with the
    lowest RTT from a randomly sampled IoT gateway source.  Uses the same
    ether route cache as ColdStartAwareSimulator so lookups are O(1) after
    the first traversal.

    This isolates the benefit of network-proximity routing from any warm-state
    or forecast awareness — a node may have a great RTT but still incur a
    cold start.
    """
    def __init__(self, cluster, topology):
        self.cluster  = cluster
        self.topology = topology
        self._cache: Dict[Tuple[str, str], float] = {}

    def _rtt(self, src: str, dst: str) -> float:
        key = (src, dst)
        if key not in self._cache:
            try:
                route = self.topology.route_by_node_name(src, dst)
                self._cache[key] = route.rtt * MS_TO_S
            except Exception:
                self._cache[key] = 999.0  # unreachable → penalise
        return self._cache[key]

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes    = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        src = f"iot-gw-{random.randint(0, NUM_IOT - 1)}"
        chosen = min(feasible, key=lambda n: self._rtt(src, n.name))
        return SchedulingResult(chosen, len(feasible), [])

    @staticmethod
    def create_factory(topology):
        def _create(env):
            return ClosestNodeScheduler(env.cluster, topology)
        return _create


# ── 5.5 Predictive / Component 1 (from phase2-demo.py) ───────────────────────
class PredictiveScheduler:
    """High-risk fns → edge nodes; rest → cloud. Pre-warming via warm_set."""
    def __init__(self, cluster):
        self.cluster       = cluster
        self.high_risk_fns = self._load_high_risk()

    @staticmethod
    def _load_high_risk() -> set:
        return load_high_risk_functions(threshold=0.5)

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes    = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        edge_nodes  = [n for n in feasible if "edge"  in n.name]
        cloud_nodes = [n for n in feasible if "cloud" in n.name]
        fn_name     = pod.name.rsplit("-pod-", 1)[0] if "-pod-" in pod.name else ""
        if fn_name in self.high_risk_fns and edge_nodes:
            chosen = random.choice(edge_nodes)
        elif cloud_nodes:
            chosen = random.choice(cloud_nodes)
        else:
            chosen = random.choice(feasible)
        return SchedulingResult(chosen, len(feasible), [])

    @staticmethod
    def create(env):
        return PredictiveScheduler(env.cluster)


# ── 5.6 GAT-Augmented Predictive / Component 2 (from gat_scheduler.py) ───────
class GATAwarePredictiveScheduler:
    """
    Uses pre-computed GAT embedding norms from gat_scores.json together with
    the forecast CSV to route high-risk functions to the best-scored edge node.
    """
    def __init__(self, cluster):
        self.cluster       = cluster
        self.high_risk_fns = self._load_high_risk()
        self.gat_scores    = self._load_gat_scores()

    @staticmethod
    def _load_high_risk(threshold: float = 0.5) -> set:
        return load_high_risk_functions(threshold=threshold)

    @staticmethod
    def _load_gat_scores() -> dict:
        if not os.path.exists(GAT_SCORES):
            print(f"[GATScheduler] WARNING: {GAT_SCORES} not found — falling back to heuristic scoring.")
            return {}
        import json
        with open(GAT_SCORES) as f:
            scores = json.load(f)
        print(f"[GATScheduler] Loaded GAT scores for {len(scores)} nodes")
        return scores

    def _best_node(self, candidates):
        if not self.gat_scores:
            return random.choice(candidates)
        return max(candidates, key=lambda n: self.gat_scores.get(n.name, 0.0))

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.0005)
        nodes    = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        fn_name     = pod.name.rsplit("-pod-", 1)[0] if "-pod-" in pod.name else ""
        is_high_risk = fn_name in self.high_risk_fns
        edge_nodes   = [n for n in feasible if "edge"  in n.name]
        cloud_nodes  = [n for n in feasible if "cloud" in n.name]
        if is_high_risk and edge_nodes:
            chosen = self._best_node(edge_nodes)
        elif cloud_nodes:
            chosen = self._best_node(cloud_nodes)
        else:
            chosen = self._best_node(feasible)
        return SchedulingResult(chosen, len(feasible), [])

    @staticmethod
    def create(env):
        return GATAwarePredictiveScheduler(env.cluster)


# =============================================================================
# 6. LOAD FORECAST (from transformer_v2/predictions.csv with fallback)
# =============================================================================
def load_high_risk_functions(threshold: float = 0.5) -> set:
    if os.path.exists(PREDICTIONS_CSV):
        try:
            df = pd.read_csv(PREDICTIONS_CSV)
            o1 = df[df["minute_offset"] == 1]
            fns = o1[o1["cold_start_risk"] > threshold]["function_idx"].unique()
            return {f"huawei-fn-{int(f)}" for f in fns}
        except Exception as e:
            print(f"  [load_high_risk] Warning loading {PREDICTIONS_CSV}: {e}")
    if os.path.exists(FORECAST_CSV):
        try:
            df = pd.read_csv(FORECAST_CSV)
            thresh_pct = threshold * 100.0 if threshold <= 1.0 else threshold
            fns = df[df["cold_start_risk_pct"] > thresh_pct]["func"].unique()
            return {f"huawei-fn-{int(f)}" for f in fns}
        except Exception:
            pass
    return set()


# =============================================================================
# 7. RUN ONE SIMULATION
# =============================================================================
def run_sim(label: str, scheduler_factory, topology, max_time_s: float = 3600.0,
            use_prewarming: bool = False, trace_path: str = HUAWEI_CSV) -> dict:
    """Run one simulation episode and return a metrics dict."""
    print(f"\n  RUNNING: {label}")
    ColdStartAwareSimulator.reset()

    if use_prewarming:
        ColdStartAwareSimulator.warm_set = load_high_risk_functions()
        print(f"  Pre-warming {len(ColdStartAwareSimulator.warm_set)} high-risk functions")

    benchmark = DemoBenchmark(trace_path, max_t=max_time_s)
    sim       = Simulation(topology, benchmark)

    _, _, cc, et = load_workload(trace_path, max_time_s=max_time_s)
    sim.env.simulator_factory = ColdStartSimFactory(cc, et)
    sim.create_scheduler      = scheduler_factory

    t0 = time.time()
    sim.run()
    wall = time.time() - t0
    print(f"  Completed in {wall:.1f}s wall-clock")

    df         = sim.env.metrics.extract_dataframe("invocations")
    cold_stats = dict(ColdStartAwareSimulator.cold_start_counts)
    total_stats= dict(ColdStartAwareSimulator.total_counts)
    net_stats  = {fn: sum(v) / len(v)
                  for fn, v in ColdStartAwareSimulator.network_latencies.items() if v}
    all_e2e    = list(ColdStartAwareSimulator.all_e2e_latencies)
    sla_viol   = int(ColdStartAwareSimulator.sla_violations)

    total_inv  = sum(total_stats.values())
    total_cold = sum(cold_stats.values())
    cold_rate  = (total_cold / total_inv * 100) if total_inv > 0 else 0.0
    sla_rate   = (sla_viol / total_inv * 100) if total_inv > 0 else 0.0
    avg_net_ms = (sum(net_stats.values()) / len(net_stats) * 1000) if net_stats else 0.0

    avg_wait = df["t_wait"].mean() if (df is not None and not df.empty) else 0.0
    avg_exec = df["t_exec"].mean() if (df is not None and not df.empty) else 0.0
    mean_e2e = avg_wait + avg_exec

    p95_e2e = float(np.percentile(all_e2e, 95)) if all_e2e else 0.0
    p99_e2e = float(np.percentile(all_e2e, 99)) if all_e2e else 0.0

    metrics = {
        "strategy":        label,
        "total_inv":       total_inv,
        "cold_starts":     total_cold,
        "cold_rate_pct":   round(cold_rate,  2),
        "sla_violations":  sla_viol,
        "sla_viol_pct":    round(sla_rate,   2),
        "mean_e2e_s":      round(mean_e2e,   4),
        "p95_e2e_s":       round(p95_e2e,    4),
        "p99_e2e_s":       round(p99_e2e,    4),
        "avg_net_rtt_ms":  round(avg_net_ms, 2),
        "wall_time_s":     round(wall,        1),
    }

    print(f"  Total invocations: {total_inv}")
    print(f"  Cold starts:       {total_cold}  ({cold_rate:.1f}%)")
    print(f"  SLA violations:    {sla_viol}  ({sla_rate:.1f}%)")
    print(f"  Mean E2E:          {mean_e2e:.4f} s")
    print(f"  P95  E2E:          {p95_e2e:.4f} s")
    print(f"  P99  E2E:          {p99_e2e:.4f} s")
    print(f"  Avg Net RTT:       {avg_net_ms:.1f} ms")

    return metrics


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Baseline evaluation for the paper")
    parser.add_argument("--max-time", type=float, default=3600.0,
                        help="Simulation window in seconds (default: 3600 = 1 hour)")
    parser.add_argument("--out", type=str, default="results/baseline_results.csv",
                        help="Output CSV path (default: results/baseline_results.csv)")
    parser.add_argument("--trace", type=str, default=HUAWEI_CSV,
                        help=f"Path to trace CSV (default: {HUAWEI_CSV})")
    parser.add_argument("--strategies", nargs="+",
                        choices=["random", "round_robin", "least_loaded",
                                 "closest_node", "predictive", "gat"],
                        default=["random", "round_robin", "least_loaded",
                                 "closest_node", "predictive", "gat"],
                        help="Which strategies to run (default: all)")
    args = parser.parse_args()

    print("=" * 70)
    print("  BASELINE EVALUATION — ML-Driven Serverless Edge Orchestration")
    print(f"  Trace:    {args.trace}  ({int(args.max_time)}s window)")
    print(f"  Topology: 1,774 nodes (1,524 cloud + 50 edge + 200 IoT)")
    print(f"  SLA:      Relative Stretch Factor (1.25x + 50ms slack)")
    print(f"  Output:   {args.out}")
    print("=" * 70)

    print("\nBuilding topology…")
    topo = build_full_topology(num_edge=50, num_iot=200)

    results = []
    max_t   = args.max_time

    strategy_map = {
        "random":       (RandomScheduler.create,           False),
        "round_robin":  (RoundRobinScheduler.create,       False),
        "least_loaded": (LeastLoadedScheduler.create,      False),
        "closest_node": (ClosestNodeScheduler.create_factory(topo), False),
        "predictive":   (PredictiveScheduler.create,       True),
        "gat":          (GATAwarePredictiveScheduler.create, True),
    }

    labels = {
        "random":       "Random",
        "round_robin":  "RoundRobin",
        "least_loaded": "LeastLoaded",
        "closest_node": "ClosestNode",
        "predictive":   "Predictive (Component1)",
        "gat":          "GAT+Predictive (Component2)",
    }

    for key in args.strategies:
        factory, prewarm = strategy_map[key]
        m = run_sim(labels[key], factory, topo,
                    max_time_s=max_t, use_prewarming=prewarm, trace_path=args.trace)
        results.append(m)

    # Save CSV
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n{'='*70}")
    print(f"  Results saved → {args.out}")
    print(f"{'='*70}")

    # Summary table
    print(f"\n{'Strategy':<28} | {'ColdRate%':>9} | {'SLA_Viol%':>9} | "
          f"{'MeanE2E_s':>9} | {'P95_s':>7} | {'P99_s':>7} | {'NetRTT_ms':>9}")
    print("-" * 90)
    for m in results:
        print(f"  {m['strategy']:<26} | {m['cold_rate_pct']:>9.1f} | {m['sla_viol_pct']:>9.1f} | "
              f"{m['mean_e2e_s']:>9.4f} | {m['p95_e2e_s']:>7.4f} | {m['p99_e2e_s']:>7.4f} | "
              f"{m['avg_net_rtt_ms']:>9.1f}")


if __name__ == "__main__":
    main()

