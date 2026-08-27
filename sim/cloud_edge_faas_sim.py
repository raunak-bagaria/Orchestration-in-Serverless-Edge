"""
Cloud-Edge FaaS Simulation
==========================
Uses `ether` to build a synthetic multi-tier network topology (IoT → Edge → Cloud)
and `faas-sim` to simulate a serverless function execution environment on top of it.

Topology layout (Realistic POPs and Racks)
---------------
IoT devices (Raspberry Pi/ARM32)
    └─[mobile link, ~30 ms]─► Regional Edge POPs
Edge servers (Distributed x86 boxes)
    └─[LAN, ~0.3 ms]─► Regional Edge POPs
    └─[WAN, 10-50 ms]─► Core Cloud
Cloud servers (Grouped in Top-of-Rack Switches)
    └─[LAN, ~0.2 ms]─► Cloud Rack Switch
    └─[LAN, ~0.5 ms]─► Core Cloud
"""

import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

import pandas as pd
from skippy.core.utils import parse_size_string

# ── ether imports ────────────────────────────────────────────────────────────
from ether.core import Node, Capacity, Connection
from ether.cell import LANCell, UpDownLink
from ether.qos import latency as qos_latency

# ── skippy scheduler interface ───────────────────────────────────────────────
from skippy.core.clustercontext import ClusterContext
from skippy.core.model import SchedulingResult, Pod, Capacity as SkippyCapacity

# ── faas-sim imports ─────────────────────────────────────────────────────────
from sim import docker
from sim.benchmark import Benchmark
from sim.core import Environment
from sim.docker import ImageProperties
from sim.faas import (
    Function,
    FunctionContainer,
    FunctionDeployment,
    FunctionImage,
    FunctionRequest,
    KubernetesResourceConfiguration,
    ScalingConfiguration,
)
from sim.faassim import Simulation
from sim.metrics import Metrics
from sim.topology import Topology

logging.basicConfig(
    level=logging.WARNING,          # set to DEBUG to see verbose sim output
    format="%(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("cloud_edge_sim")

NODE_CSV = os.path.join(os.path.dirname(__file__), "openb_node_list_all_node.csv")
# IMPORTANT: Change the path to wherever the huawei dataset is present, the R5 folder
HUAWEI_WORKLOAD_CSV = os.path.join(os.path.dirname(__file__), "huawei-data", "day_00.csv")

# =============================================================================
# 1. NODE MODEL & DATA GENERATION
# =============================================================================

@dataclass
class NodeSpec:
    """Describes a compute node in the simulation."""
    name: str
    num_cpus: int                   # logical cores
    ram: str                        # e.g. "8G", "64G", "512Mi"
    arch: str = "x86"
    server_type: str = "generic"    # e.g. "cloud-vm", "edge-server", "iot-gateway"
    extra_labels: Dict[str, str] = field(default_factory=dict)

    def to_ether_node(self) -> Node:
        capacity = Capacity(
            cpu_millis=self.num_cpus * 1000,
            memory=parse_size_string(self.ram),
        )
        labels = {
            "ether.edgerun.io/type": self.server_type,
            "ether.edgerun.io/model": self.server_type,
            **self.extra_labels,
        }
        return Node(self.name, capacity=capacity, arch=self.arch, labels=labels)

def load_nodes_from_csv(path: str = NODE_CSV) -> List[NodeSpec]:
    """Reads cloud node representations from openb_node_list_all_node.csv"""
    if not os.path.exists(path):
        logger.warning(f"CSV not found: {path}. Returning empty list.")
        return []
    
    df = pd.read_csv(path)
    specs: List[NodeSpec] = []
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
            arch="x86",
            server_type="gpu-server" if gpu_count > 0 else "cloud-server",
            extra_labels=extra,
        ))
    return specs

def generate_edge_nodes(num_nodes: int = 50) -> List[NodeSpec]:
    """Synethetically generate generic edge servers for the topology."""
    nodes = []
    # Seed for determinism over synthetic generation
    rng = random.Random(42)
    for i in range(num_nodes):
        nodes.append(NodeSpec(
            f"edge-{i}", 
            num_cpus=rng.choice([4, 8, 16]),
            ram=rng.choice(["16G", "32G", "64G"]),
            arch="x86",
            server_type="edge-server"
        ))
    return nodes

def generate_iot_nodes(num_nodes: int = 200) -> List[NodeSpec]:
    """Synthetically generate IoT gateways."""
    nodes = []
    for i in range(num_nodes):
        nodes.append(NodeSpec(
            f"iot-gw-{i}",
            num_cpus=2,
            ram="2G",
            arch="arm32",
            server_type="iot-gateway"
        ))
    return nodes

# Backwards compatibility lists for test scripts
EDGE_NODES = generate_edge_nodes(50)
IOT_NODES = generate_iot_nodes(200)

# =============================================================================
# 2. TOPOLOGY BUILDER
# =============================================================================

def build_topology(
    cloud_nodes: List[NodeSpec],
    edge_nodes: List[NodeSpec],
    iot_nodes: List[NodeSpec],
) -> Topology:
    """
    Constructs a realistic three-tier hierarchical graph topology:
    - Cloud nodes are segregated into discrete switch racks (intra-DC logic)
    - Edge nodes are distributed into semi-isolated Regional POPs
    - IoT nodes connect into random edge POPs using mobile links
    """
    t = Topology()

    # ── Cloud tier ────────────────────────────────────────────────────────────
    cloud_ether = [spec.to_ether_node() for spec in cloud_nodes]
    
    # Rack-based Cloud Data Center (group into switches of 40 servers)
    nodes_per_rack = 40
    racks = [cloud_ether[i:i + nodes_per_rack] for i in range(0, len(cloud_ether), nodes_per_rack)]
    
    for idx, rack_nodes in enumerate(racks):
        rack_bh = f"cloud_rack_{idx}"
        LANCell(rack_nodes, backhaul=rack_bh).materialize(t)
        # Connect rack switch to the main dataset core
        t.add_connection(Connection(rack_bh, "internet_cloud", latency=0.5))

    # ── Edge tier ─────────────────────────────────────────────────────────────
    # Distribute edge nodes into multiple Regional POPs (Points of Presence)
    num_pops = 5
    edge_ether = [spec.to_ether_node() for spec in edge_nodes]
    edge_pops = [edge_ether[i::num_pops] for i in range(num_pops)]
    pop_backhauls = []
    
    # Assign varying WAN latencies back to cloud (e.g., POP 0 is close, POP 4 is far)
    pop_latencies = [10.0, 15.0, 25.0, 35.0, 50.0]
    
    for pop_idx, pop_nodes in enumerate(edge_pops):
        if not pop_nodes: continue
        pop_bh = f"internet_edge_pop_{pop_idx}"
        LANCell(pop_nodes, backhaul=pop_bh).materialize(t)
        pop_backhauls.append(pop_bh)
        
        # Connect Edge POP directly to the Cloud internet hub
        t.add_connection(Connection(pop_bh, "internet_cloud", latency=pop_latencies[pop_idx % len(pop_latencies)]))

    # ── IoT tier ──────────────────────────────────────────────────────────────
    # Distribute IoT nodes across the different Edge POPs
    for idx, spec in enumerate(iot_nodes):
        iot_node = spec.to_ether_node()
        
        # Assign to a POP cyclically
        assigned_pop = pop_backhauls[idx % len(pop_backhauls)] if pop_backhauls else "internet_cloud"
        
        # Mobile Uplink simulation with stochastic QoS latency
        mobile_uplink = UpDownLink(
            bw_down=50,
            bw_up=10,
            backhaul=assigned_pop,
            latency_dist=qos_latency.mobile_isp,
        )
        LANCell([iot_node], backhaul=mobile_uplink).materialize(t)

    # ── Docker registry ───────────────────────────────────────────────────────
    t.init_docker_registry()

    return t

# =============================================================================
# 3. FAAS SIMULATION WORKLOAD & DEPLOYMENTS (DUMMY EXECUTION FOR NOW)
# =============================================================================

# Container Images
CONTAINER_IMAGES = [
    ("image-classifier-cpu", "120M", "x86"),
    ("image-classifier-cpu", "110M", "arm32"),
    ("data-aggregator",       "30M",  "x86"),
    ("data-aggregator",       "28M",  "arm32"),
]

# Language runtimes used by Huawei functions.
# These drive RainbowCake's LANG-layer cross-function reuse.
# A seeded hash assigns a deterministic runtime to each function name.
_LANG_RUNTIMES = ["python3", "python3", "nodejs", "java", "python3"]  # weighted towards python3

def _fn_lang(fn_name: str) -> str:
    """Deterministically assign a language runtime from the function name."""
    return _LANG_RUNTIMES[hash(fn_name) % len(_LANG_RUNTIMES)]

def make_huawei_deployment(fn_name: str, tier: str, heavy: bool) -> FunctionDeployment:
    if heavy:
        image = FunctionImage(image="image-classifier-cpu")
        resource_cfg = KubernetesResourceConfiguration.create_from_str(cpu="500m", memory="512Mi")
        scale_max = 8
    else:
        image = FunctionImage(image="data-aggregator")
        resource_cfg = KubernetesResourceConfiguration.create_from_str(cpu="100m", memory="128Mi")
        scale_max = 12

    fn = Function(fn_name, fn_images=[image], labels={"lang": _fn_lang(fn_name)})
    container = FunctionContainer(
        image,
        resource_config=resource_cfg,
        labels={"placement/tier": tier, "placement/gpu": "false"},
    )

    scale_cfg = ScalingConfiguration()
    scale_cfg.scale_min = 1
    scale_cfg.scale_max = scale_max
    return FunctionDeployment(fn, [container], scale_cfg)

def load_huawei_workload(path: str, max_functions: int = 20, max_time_s: float = 360000.0) -> Tuple[List[FunctionDeployment], Dict[str, List[float]], Dict[str, int]]:
    """Builds an event trace from the Huawei dataset."""
    if not os.path.exists(path):
        return [], {}, {}

    df = pd.read_csv(path, usecols=["time", "funcName", "totalCost_cold_start"])
    df = df.dropna(subset=["time", "funcName"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    if max_time_s and max_time_s > 0:
        df = df[df["time"] <= max_time_s]
    df = df.sort_values("time")
    counts = df["funcName"].value_counts()
    tracked = set(counts.head(max_functions).index.astype(str))

    def normalize_fn_name(v) -> str:
        fn = str(v)
        return f"huawei-fn-{fn}" if fn in tracked else "huawei-fn-tail"

    df["deployment_name"] = df["funcName"].map(normalize_fn_name)
    grouped = df.groupby("deployment_name", sort=False)
    
    invocations_by_deployment: Dict[str, List[float]] = {}
    requests_by_deployment: Dict[str, int] = {}
    deployments: List[FunctionDeployment] = []

    for dep_name, g in grouped:
        mean_cost = float(g["totalCost_cold_start"].mean()) if "totalCost_cold_start" in g else 0.0
        heavy = mean_cost >= 1.0
        deployments.append(make_huawei_deployment(dep_name, tier="cloud" if heavy else "edge", heavy=heavy))
        invocations_by_deployment[dep_name] = g["time"].astype(float).tolist()
        requests_by_deployment[dep_name] = len(g)

    return deployments, invocations_by_deployment, requests_by_deployment

def trace_function_trigger(env: Environment, deployment: FunctionDeployment, arrivals_s: List[float]):
    last = 0.0
    for when in arrivals_s:
        wait = max(0.0, when - last)
        if wait > 0:
            yield env.timeout(wait)
        env.process(env.faas.invoke(FunctionRequest(deployment.name)))
        last = when

class CloudEdgeBenchmark(Benchmark):
    def __init__(self, workload_csv: str = HUAWEI_WORKLOAD_CSV):
        self.workload_csv = workload_csv
        self.max_workload_time_s = float(os.getenv("HUAWEI_MAX_WORKLOAD_TIME_S", "360000.0"))
        self.invocation_plan = {}
        self.request_counts = {}

    def setup(self, env: Environment):
        registry: docker.ContainerRegistry = env.container_registry
        for image, size, arch in CONTAINER_IMAGES:
            registry.put(ImageProperties(image, parse_size_string(size), arch=arch))

    def run(self, env: Environment):
        deployments, self.invocation_plan, self.request_counts = load_huawei_workload(
            self.workload_csv, max_functions=20, max_time_s=self.max_workload_time_s
        )

        for dep in deployments:
            yield from env.faas.deploy(dep)
        for dep in deployments:
            yield env.process(env.faas.poll_available_replica(dep.name))

        processes = []
        for dep in deployments:
            if arrivals := self.invocation_plan.get(dep.name, []):
                processes.append(env.process(trace_function_trigger(env, dep, arrivals)))

        for p in processes:
            yield p

# =============================================================================
# 4. CUSTOM SCHEDULER (DUMMY PLACEHOLDER FOR FUTURE RL AGENT)
# =============================================================================

class CloudEdgeScheduler:
    SLEEP_MIN, SLEEP_MAX = 0.001, 0.010
    
    def __init__(self, cluster: ClusterContext):
        self.cluster = cluster
        self._sched_times: List[float] = []

    def schedule(self, pod: Pod) -> SchedulingResult:
        _t_start = time.perf_counter()
        time.sleep(random.uniform(self.SLEEP_MIN, self.SLEEP_MAX))
        
        nodes = self.cluster.list_nodes()
        req_cpu, req_mem = self._pod_requirements(pod)
        
        feasible = [n for n in nodes if n.allocatable.cpu_millis >= req_cpu and n.allocatable.memory >= req_mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for pod {pod.name!r}")
            
        best_node = random.choice(feasible) # Default Dummy placement
        self._sched_times.append(time.perf_counter() - _t_start)
        return SchedulingResult(best_node, len(feasible), [])

    @staticmethod
    def _pod_requirements(pod: Pod):
        cpu, mem = 0, 0
        for container in pod.spec.containers:
            req = container.resources.requests or {}
            cpu += req.get("cpu", container.resources.default_milli_cpu_request)
            mem += req.get("memory", 0)
        return cpu, mem

    @staticmethod
    def create(env: Environment) -> "CloudEdgeScheduler":
        return CloudEdgeScheduler(env.cluster)

# =============================================================================
# 5. ENTRY POINT & SUMMARY
# =============================================================================

def print_results(sim: Simulation):
    print("\n" + "=" * 60)
    print("  SIMULATION TOPOLOGY SUMMARY")
    print("=" * 60)
    
    topology: Topology = sim.topology
    
    print("\n[Topology Stats]")
    print(f"  Nodes: {len(topology.get_nodes())}")
    print(f"  Links: {len(topology.get_links())}")
    print(f"  Edges: {topology.number_of_edges()}")

    print("\n[Execution Metrics]")
    metrics = sim.env.metrics
    df = metrics.extract_dataframe('invocations')
    
    if df is not None and not df.empty:
        total_reqs = len(df)
        # Any request that had to wait more than 0.5s is considered a cold start
        # (Network delay + scheduler overhead is typically < 0.1s; cold starts take seconds)
        cold_starts = len(df[df['t_wait'] > 0.5])
        cold_start_rate = (cold_starts / total_reqs) * 100
        
        avg_wait = df['t_wait'].mean()
        avg_exec = df['t_exec'].mean()
        avg_total = avg_wait + avg_exec
        
        print(f"  Total Invocations:         {total_reqs}")
        print(f"  Cold Start Rate:           {cold_start_rate:.2f}% ({cold_starts} cold starts)")
        print(f"  Average Wait Time:         {avg_wait:.3f} s (Includes Network Routing & Cold Starts)")
        print(f"  Average Execution Time:    {avg_exec:.3f} s")
        print(f"  Average End-to-End Latency:{avg_total:.3f} s")
        
        print("\n[Per-Function Latency (Top 10)]")
        print(f"  {'Function Name':<25} | {'Reqs':>6} | {'Avg Wait':>8} | {'Avg Exec':>8} | {'Avg Total':>9}")
        print("  " + "-" * 67)
        
        per_fn = df.groupby('function_name').agg(
            invocations=('t_wait', 'count'),
            avg_wait=('t_wait', 'mean'),
            avg_exec=('t_exec', 'mean')
        ).sort_values('invocations', ascending=False).head(10)
        
        for fn, row in per_fn.iterrows():
            total_lat = row['avg_wait'] + row['avg_exec']
            print(f"  {fn:<25} | {int(row['invocations']):>6d} | {row['avg_wait']:>7.3f}s | {row['avg_exec']:>7.3f}s | {total_lat:>8.3f}s")
    else:
        print("  No invocations recorded.")
        
    print("\n" + "=" * 60 + "\n")

def main():
    print("Loading nodes from CSV …")
    cloud_nodes = load_nodes_from_csv()
    
    print("Building realistic topology …")
    topology = build_topology(cloud_nodes, EDGE_NODES, IOT_NODES)
    
    if os.path.exists(HUAWEI_WORKLOAD_CSV):
        print("Starting dummy Huawei FaaS simulation (RL Agent target) …")
        benchmark = CloudEdgeBenchmark(workload_csv=HUAWEI_WORKLOAD_CSV)
        sim = Simulation(topology, benchmark)
        sim.create_scheduler = CloudEdgeScheduler.create
        sim.run()
        print_results(sim)
    else:
        print("Huawei dataset not found. Simulation skipped. Topology generated successfully.")

if __name__ == "__main__":
    main()
