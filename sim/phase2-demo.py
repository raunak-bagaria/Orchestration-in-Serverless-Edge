"""
Demo Comparison: Baseline vs. Predictive Orchestration
=======================================================
Runs the faas-sim simulation twice on the same Huawei trace:

  1. BASELINE  — random node placement, no forecasting, no pre-warming
  2. PREDICTIVE — Component 1's cold_start_alerts.csv drives:
                  (a) placement: high-risk functions → edge nodes (lower RTT)
                  (b) pre-warming: high-risk functions never go cold

End-to-End Latency is composed of THREE real components:
  E2E = Network RTT (IoT → replica node via ether topology)
      + Cold-Start penalty (from Huawei trace totalCost_cold_start)
      + Execution time (from Huawei trace schedulingCost)

The topology is therefore ACTIVE — network routing latency is measured
for every single invocation, not just a fixed overhead.

Usage:
  PYTHONPATH=faas-sim python demo_comparison.py
"""

import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import List, Dict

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

logging.basicConfig(level=logging.WARNING, format="%(levelname)-8s %(name)s: %(message)s")
logger = logging.getLogger("demo")

HUAWEI_CSV = os.path.join(os.path.dirname(__file__), "huawei-data", "day_00.csv")
FORECAST_CSV = os.path.join(os.path.dirname(__file__), "forecast_output", "cold_start_alerts.csv")
NODE_CSV = os.path.join(os.path.dirname(__file__), "openb_node_list_all_node.csv")

# If a function hasn't been invoked within this many sim-seconds, it's "cold"
IDLE_TIMEOUT = 15.0

# RTT is in ms from ether — convert to seconds for simulation time
MS_TO_S = 1 / 1000.0

# Number of IoT gateways (request origins)
NUM_IOT = 200


# =============================================================================
# 1. TOPOLOGY (1774 nodes: 1524 cloud + 50 edge + 200 IoT)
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
        capacity = Capacity(cpu_millis=self.num_cpus * 1000, memory=parse_size_string(self.ram))
        labels = {
            "ether.edgerun.io/type": self.server_type,
            "ether.edgerun.io/model": self.server_type,
            **self.extra_labels,
        }
        return Node(self.name, capacity=capacity, arch=self.arch, labels=labels)



def load_nodes_from_csv(path: str = NODE_CSV) -> List[NodeSpec]:
    """Load cloud nodes from openb_node_list_all_node.csv."""
    if not os.path.exists(path):
        logger.warning("CSV not found: %s — using 5 synthetic cloud nodes", path)
        return [NodeSpec(f"cloud-{i}", 64, "256G", server_type="cloud-server") for i in range(5)]
    df = pd.read_csv(path)
    specs = []
    for _, row in df.iterrows():
        gpu_count = int(row.get("gpu", 0) or 0)
        gpu_model = str(row.get("model", "") or "").strip()
        extra = {}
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
    """
    Full 1774-node topology matching cloud_edge_faas_sim.py:
      - Cloud: all nodes from openb_node_list_all_node.csv (grouped into racks of 40)
      - Edge:  50 synthetic servers across 5 POPs with varying WAN latencies
      - IoT:   200 ARM32 gateways on mobile uplinks
    """
    t = Topology()
    cloud_nodes = load_nodes_from_csv()
    cloud_ether = [s.to_ether_node() for s in cloud_nodes]

    # Cloud racks (40 servers per rack switch)
    for idx, rack in enumerate([cloud_ether[i:i+40] for i in range(0, len(cloud_ether), 40)]):
        bh = f"cloud_rack_{idx}"
        LANCell(rack, backhaul=bh).materialize(t)
        t.add_connection(Connection(bh, "internet_cloud", latency=0.5))

    # Edge POPs with varying WAN latencies
    rng = random.Random(42)
    edge_ether = [NodeSpec(f"edge-{i}", rng.choice([4, 8, 16]), rng.choice(["16G", "32G", "64G"]),
                           server_type="edge-server").to_ether_node() for i in range(num_edge)]
    pop_latencies = [10.0, 15.0, 25.0, 35.0, 50.0]
    pop_backhauls = []
    for pop_idx, pop_nodes in enumerate([edge_ether[i::5] for i in range(5)]):
        if not pop_nodes:
            continue
        bh = f"internet_edge_pop_{pop_idx}"
        LANCell(pop_nodes, backhaul=bh).materialize(t)
        pop_backhauls.append(bh)
        t.add_connection(Connection(bh, "internet_cloud", latency=pop_latencies[pop_idx]))

    # IoT gateways
    for i in range(num_iot):
        iot = NodeSpec(f"iot-gw-{i}", 2, "2G", arch="arm32", server_type="iot-gateway").to_ether_node()
        pop = pop_backhauls[i % len(pop_backhauls)] if pop_backhauls else "internet_cloud"
        LANCell([iot], backhaul=UpDownLink(50, 10, backhaul=pop,
                                           latency_dist=qos_latency.mobile_isp)).materialize(t)

    t.init_docker_registry()
    print(f"  Topology built: {len(t.get_nodes())} nodes, {len(t.get_links())} links")
    return t


# =============================================================================
# 2. COLD-START-AWARE + NETWORK-LATENCY-AWARE FUNCTION SIMULATOR
# =============================================================================
class ColdStartAwareSimulator(FunctionSimulator):
    """
    Models end-to-end latency with three real components:

    1. Network RTT:  route from a random IoT source → the replica's node,
                     measured from the actual ether topology graph.
                     Routes are cached after first computation.
    2. Cold-start:   if the function has been idle > IDLE_TIMEOUT, pay the
                     full cold-start cost from the Huawei trace.
    3. Execution:    warm execution time from the Huawei trace (with jitter).

    The 'warm_set' contains function names pre-warmed by Component 1 —
    these never pay the cold-start penalty.
    """

    # ── Class-level shared state (reset between simulation runs) ─────────────
    last_invocation: Dict[str, float] = {}
    warm_set: set = set()
    cold_start_counts: Dict[str, int] = {}
    total_counts: Dict[str, int] = {}
    network_latencies: Dict[str, list] = {}
    _route_cache: Dict[tuple, float] = {}   # (src, dst) → rtt_seconds

    def __init__(self, cold_start_s: float, exec_time_s: float):
        self.cold_start_s = cold_start_s
        self.exec_time_s = max(0.01, exec_time_s)

    def deploy(self, env, replica):
        yield env.timeout(0.5)    # fixed image-pull overhead

    def startup(self, env, replica):
        yield env.timeout(0)

    def setup(self, env, replica):
        yield env.timeout(0)

    def invoke(self, env, replica, request):
        fn = request.name
        now = env.now

        ColdStartAwareSimulator.total_counts[fn] = \
            ColdStartAwareSimulator.total_counts.get(fn, 0) + 1

        # ── 1. Network RTT (cached) ───────────────────────────────────────────
        net_latency_s = 0.0
        try:
            source_iot = f"iot-gw-{random.randint(0, NUM_IOT - 1)}"
            dest_node  = replica.node.ether_node.name
            cache_key  = (source_iot, dest_node)

            if cache_key in ColdStartAwareSimulator._route_cache:
                net_latency_s = ColdStartAwareSimulator._route_cache[cache_key]
            else:
                route = env.topology.route_by_node_name(source_iot, dest_node)
                net_latency_s = route.rtt * MS_TO_S
                ColdStartAwareSimulator._route_cache[cache_key] = net_latency_s
        except Exception:
            pass

        if fn not in ColdStartAwareSimulator.network_latencies:
            ColdStartAwareSimulator.network_latencies[fn] = []
        ColdStartAwareSimulator.network_latencies[fn].append(net_latency_s)
        yield env.timeout(net_latency_s)

        # ── 2. Cold-start penalty ──────────────────────────────────────────────
        last = ColdStartAwareSimulator.last_invocation.get(fn, -9999.0)
        is_cold = (now - last) > IDLE_TIMEOUT and fn not in ColdStartAwareSimulator.warm_set

        if is_cold:
            ColdStartAwareSimulator.cold_start_counts[fn] = \
                ColdStartAwareSimulator.cold_start_counts.get(fn, 0) + 1
            yield env.timeout(self.cold_start_s)

        # ── 3. Warm execution time ─────────────────────────────────────────────
        yield env.timeout(self.exec_time_s * random.uniform(0.9, 1.1))

        ColdStartAwareSimulator.last_invocation[fn] = env.now

    def teardown(self, env, replica):
        yield env.timeout(0)

    @classmethod
    def reset(cls):
        cls.last_invocation = {}
        cls.warm_set = set()
        cls.cold_start_counts = {}
        cls.total_counts = {}
        cls.network_latencies = {}
        cls._route_cache = {}   # cleared between runs so topology changes take effect


class ColdStartSimFactory(SimulatorFactory):
    def __init__(self, cold_costs, exec_times):
        self.cold_costs = cold_costs
        self.exec_times = exec_times

    def create(self, env, fn):
        cc = self.cold_costs.get(fn.image, 1.0)
        et = self.exec_times.get(fn.image, 0.1)
        return ColdStartAwareSimulator(cc, et)


# =============================================================================
# 3. WORKLOAD LOADER
# =============================================================================
CONTAINER_IMAGES = [
    ("image-classifier-cpu", "120M", "x86"),
    ("image-classifier-cpu", "110M", "arm32"),
    ("data-aggregator",       "30M",  "x86"),
    ("data-aggregator",       "28M",  "arm32"),
]
_LANGS = ["python3", "python3", "nodejs", "java", "python3"]


def load_workload(path, max_fns=20, max_time_s=3600.0):
    df = pd.read_csv(path, usecols=["time", "funcName", "totalCost_cold_start", "schedulingCost"])
    df = df.dropna(subset=["time", "funcName"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    df = df[df["time"] <= max_time_s].sort_values("time")

    tracked = set(df["funcName"].value_counts().head(max_fns).index.astype(str))
    df["dep"] = df["funcName"].apply(
        lambda v: f"huawei-fn-{v}" if str(v) in tracked else "huawei-fn-tail"
    )

    deployments, arrivals = [], {}
    cold_costs, exec_times = {}, {}

    for dep_name, g in df.groupby("dep", sort=False):
        avg_cold = float(g["totalCost_cold_start"].mean())
        avg_exec = float(g["schedulingCost"].mean()) if "schedulingCost" in g else 0.1
        heavy = avg_cold >= 1.0
        img = "image-classifier-cpu" if heavy else "data-aggregator"

        cold_costs[img] = max(cold_costs.get(img, 0), avg_cold)
        exec_times[img] = max(exec_times.get(img, 0), avg_exec)

        image = FunctionImage(image=img)
        res = KubernetesResourceConfiguration.create_from_str(
            cpu="500m" if heavy else "100m",
            memory="512Mi" if heavy else "128Mi"
        )
        fn = Function(dep_name, fn_images=[image],
                      labels={"lang": _LANGS[hash(dep_name) % len(_LANGS)]})
        ctr = FunctionContainer(
            image, resource_config=res,
            labels={"placement/tier": "cloud" if heavy else "edge", "placement/gpu": "false"}
        )
        sc = ScalingConfiguration()
        sc.scale_min = 1
        sc.scale_max = 8 if heavy else 12
        deployments.append(FunctionDeployment(fn, [ctr], sc))
        arrivals[dep_name] = g["time"].astype(float).tolist()

    return deployments, arrivals, cold_costs, exec_times


# =============================================================================
# 4. BENCHMARK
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
        self.csv = csv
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


class RandomScheduler:
    """
    Baseline: picks a random feasible node regardless of function type or location.
    Heavy functions (cold_start >= 1s) may end up on cloud nodes far from IoT origin,
    adding unnecessary network latency.
    """
    def __init__(self, cluster):
        self.cluster = cluster

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")
        return SchedulingResult(random.choice(feasible), len(feasible), [])

    @staticmethod
    def create(env):
        return RandomScheduler(env.cluster)


class PredictiveScheduler:
    """
    Uses Component 1's cold_start_alerts.csv to make smarter placement:

    - High-risk functions (cold_start_risk > 60%) → placed on EDGE nodes.
      Rationale: these functions will be kept warm anyway (pre-warming), and
      edge nodes are closer to IoT request origins → lower network RTT.

    - Low-risk / heavy functions → placed on CLOUD nodes.
      Rationale: cloud has more CPU/memory for compute-intensive cold starts.
    """
    def __init__(self, cluster):
        self.cluster = cluster
        self.high_risk_fns = self._load_high_risk()

    @staticmethod
    def _load_high_risk() -> set:
        if not os.path.exists(FORECAST_CSV):
            return set()
        df = pd.read_csv(FORECAST_CSV)
        fns = df[df["cold_start_risk_pct"] > 60.0]["func"].unique()
        return {f"huawei-fn-{int(f)}" for f in fns}

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.001)
        nodes = self.cluster.list_nodes()
        cpu, mem = _pod_reqs(pod)
        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")

        edge_nodes  = [n for n in feasible if "edge"  in n.name]
        cloud_nodes = [n for n in feasible if "cloud" in n.name]

        # Derive the function name from the pod name (faas-sim format: "<fn>-pod-<id>")
        fn_name = pod.name.rsplit("-pod-", 1)[0] if "-pod-" in pod.name else ""

        if fn_name in self.high_risk_fns and edge_nodes:
            # High-risk → edge: shorter RTT from IoT, and we'll pre-warm it
            chosen = random.choice(edge_nodes)
        elif cloud_nodes:
            # Everything else → cloud: more resources
            chosen = random.choice(cloud_nodes)
        else:
            chosen = random.choice(feasible)

        return SchedulingResult(chosen, len(feasible), [])

    @staticmethod
    def create(env):
        return PredictiveScheduler(env.cluster)


# =============================================================================
# 6. LOAD FORECAST CSV
# =============================================================================
def load_high_risk_functions(threshold=50.0) -> set:
    """Return function names predicted to have cold_start_risk > threshold."""
    if not os.path.exists(FORECAST_CSV):
        return set()
    df = pd.read_csv(FORECAST_CSV)
    fns = df[df["cold_start_risk_pct"] > threshold]["func"].unique()
    return {f"huawei-fn-{int(f)}" for f in fns}


# =============================================================================
# 7. RUN SIMULATION
# =============================================================================
def run_sim(mode, topology, max_time_s=86400.0):
    print(f"\n  RUNNING: {mode.upper()}")

    ColdStartAwareSimulator.reset()

    if mode == "predictive":
        ColdStartAwareSimulator.warm_set = load_high_risk_functions()
        print(f"  Pre-warming {len(ColdStartAwareSimulator.warm_set)} high-risk functions")

    benchmark = DemoBenchmark(HUAWEI_CSV, max_t=max_time_s)
    sim = Simulation(topology, benchmark)

    _, _, cc, et = load_workload(HUAWEI_CSV, max_time_s=max_time_s)
    sim.env.simulator_factory = ColdStartSimFactory(cc, et)
    sim.create_scheduler = PredictiveScheduler.create if mode == "predictive" else RandomScheduler.create

    t0 = time.time()
    sim.run()
    wall = time.time() - t0
    print(f"  Completed in {wall:.1f}s wall-clock")

    df = sim.env.metrics.extract_dataframe('invocations')
    cold_stats  = dict(ColdStartAwareSimulator.cold_start_counts)
    total_stats = dict(ColdStartAwareSimulator.total_counts)
    net_stats   = {fn: sum(v)/len(v) for fn, v in ColdStartAwareSimulator.network_latencies.items() if v}

    return df, cold_stats, total_stats, net_stats


# =============================================================================
# 8. RESULTS PRINTING
# =============================================================================
def print_summary(label, df, colds, totals, net_stats):
    total_inv  = sum(totals.values())
    total_cold = sum(colds.values())
    rate       = (total_cold / total_inv * 100) if total_inv > 0 else 0

    avg_net  = sum(net_stats.values()) / len(net_stats) if net_stats else 0
    avg_wait = df['t_wait'].mean() if df is not None and not df.empty else 0
    avg_exec = df['t_exec'].mean() if df is not None and not df.empty else 0
    # t_exec in faas-sim captures the full invoke() time: network + cold start + execution
    avg_e2e  = avg_wait + avg_exec

    print(f"\n  [{label}]")
    print(f"    Total Invocations:          {total_inv}")
    print(f"    Cold Starts:                {total_cold} ({rate:.1f}%)")
    print(f"    Avg Network RTT:            {avg_net*1000:.1f} ms  ({avg_net:.4f} s)")
    print(f"    Avg Scheduling Wait:        {avg_wait:.4f} s")
    print(f"    Avg End-to-End Latency:     {avg_e2e:.4f} s")
    return avg_e2e, total_cold, total_inv


def main():
    MAX_TIME = 86400.0     # full 24-hour day trace

    print("Building full topology (this may take a few seconds)...")
    topo = build_full_topology(num_edge=50, num_iot=200)

    print("="*70)
    print("  COMPONENT 1 DEMO: Baseline vs. Predictive Orchestration")
    print(f"  Trace:    Huawei day_00.csv (FULL DAY — {int(MAX_TIME)}s / 24 hours, top 20 functions)")
    print(f"  Topology: 1774 nodes (1524 cloud + 50 edge + 200 IoT)")
    print(f"  E2E Latency = Network RTT + Cold-Start Penalty + Execution Time")
    print(f"  Idle timeout: {IDLE_TIMEOUT}s")
    print("="*70)

    df_b, cold_b, total_b, net_b = run_sim("baseline",   topo, max_time_s=MAX_TIME)
    df_p, cold_p, total_p, net_p = run_sim("predictive", topo, max_time_s=MAX_TIME)

    print(f"\n{'='*70}")
    print("  COMPARISON RESULTS")
    print(f"{'='*70}")

    e2e_b, nc_b, ni_b = print_summary("BASELINE",   df_b, cold_b, total_b, net_b)
    e2e_p, nc_p, ni_p = print_summary("PREDICTIVE", df_p, cold_p, total_p, net_p)

    lat_improv  = ((e2e_b - e2e_p) / e2e_b * 100) if e2e_b > 0 else 0
    cold_reduc  = ((nc_b  - nc_p)  / nc_b  * 100) if nc_b  > 0 else 0
    net_improv  = ((sum(net_b.values())/len(net_b) if net_b else 0) -
                   (sum(net_p.values())/len(net_p) if net_p else 0)) * 1000  # in ms

    print(f"\n  [IMPROVEMENT]")
    print(f"    Cold Start Reduction:       {cold_reduc:+.1f}%")
    print(f"    Network RTT Reduction:      {net_improv:+.1f} ms")
    print(f"    End-to-End Latency Reduction: {lat_improv:+.2f}%")

    # ── Per-function breakdown ──────────────────────────────────────────────
    all_fns = sorted(set(list(total_b.keys()) + list(total_p.keys())))
    print(f"\n  {'Function':<25} | {'Baseline':>22} | {'Predictive':>22} | {'Avg RTT B':>9} | {'Avg RTT P':>9}")
    print(f"  {'':25} | {'Cold/Total':>22} | {'Cold/Total':>22} | {'':>9} | {'':>9}")
    print(f"  {'-'*97}")
    for fn in all_fns[:18]:
        bc = cold_b.get(fn, 0); bt = total_b.get(fn, 0)
        pc = cold_p.get(fn, 0); pt = total_p.get(fn, 0)
        br = net_b.get(fn, 0) * 1000  # ms
        pr = net_p.get(fn, 0) * 1000  # ms
        print(f"  {fn:<25} | {bc:>3}/{bt:<3} ({bc/bt*100 if bt else 0:>5.1f}%) | "
              f"{pc:>3}/{pt:<3} ({pc/pt*100 if pt else 0:>5.1f}%) | "
              f"{br:>7.1f}ms | {pr:>7.1f}ms")

    # print(f"\n{'='*70}")
    # print("  NOTE: Network RTT is computed per-invocation from ether topology.")
    # print("  PredictiveScheduler places high-risk functions on edge nodes,")
    # print("  reducing their RTT vs. cloud placement in the baseline.")
    # print(f"{'='*70}")


if __name__ == "__main__":
    main()