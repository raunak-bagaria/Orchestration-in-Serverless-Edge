"""
GAT-Aware Predictive Scheduler for FaaS Simulation
=====================================================
Loads pre-computed GAT contextual scores from gat_scores.json (produced by
gat/precompute_scores.py) and uses them for topology-aware node selection.

No PyTorch import required — scores are loaded from JSON at startup.
"""

import os
import sys
import json
import time
import random
import pandas as pd

from skippy.core.model import SchedulingResult

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
GAT_DIR = os.path.join(os.path.dirname(SIM_DIR), "gat")

FORECAST_CSV = os.path.join(SIM_DIR, "forecast_output", "cold_start_alerts.csv")
GAT_SCORES_JSON = os.path.join(GAT_DIR, "gat_scores.json")


class GATAwarePredictiveScheduler:
    """
    Predictive Scheduler augmented with pre-computed GAT Contextual Scores.
    Scores are loaded from gat_scores.json (no PyTorch needed at runtime).
    """

    def __init__(self, cluster):
        self.cluster = cluster
        self.high_risk_fns = self._load_high_risk()
        self.gat_scores = self._load_gat_scores()

    @staticmethod
    def _load_high_risk(threshold=60.0) -> set:
        """Load functions predicted by Component 1 to have high cold start risk."""
        if not os.path.exists(FORECAST_CSV):
            return set()
        try:
            df = pd.read_csv(FORECAST_CSV)
            fns = df[df["cold_start_risk_pct"] > threshold]["func"].unique()
            return {f"huawei-fn-{int(f)}" for f in fns}
        except Exception:
            return set()

    @staticmethod
    def _load_gat_scores() -> dict:
        """Load pre-computed GAT embedding norms from JSON."""
        if not os.path.exists(GAT_SCORES_JSON):
            print(f"[GATScheduler] WARNING: {GAT_SCORES_JSON} not found — falling back to heuristic scoring.")
            return {}
        with open(GAT_SCORES_JSON) as f:
            scores = json.load(f)
        print(f"[GATScheduler] Loaded GAT scores for {len(scores)} nodes from gat_scores.json")
        return scores

    def _best_node(self, candidates):
        """Select the node with the highest GAT contextual score among candidates."""
        if not self.gat_scores:
            return random.choice(candidates)

        best = max(candidates, key=lambda n: self.gat_scores.get(n.name, 0.0))
        return best

    def schedule(self, pod) -> SchedulingResult:
        time.sleep(0.0005)
        nodes = self.cluster.list_nodes()

        # Calculate pod resource requirements
        cpu, mem = 0, 0
        for c in pod.spec.containers:
            r = c.resources.requests or {}
            cpu += r.get("cpu", c.resources.default_milli_cpu_request)
            mem += r.get("memory", 0)

        feasible = [n for n in nodes
                    if n.allocatable.cpu_millis >= cpu and n.allocatable.memory >= mem]
        if not feasible:
            raise RuntimeError(f"No feasible node for {pod.name}")

        fn_name = pod.name.rsplit("-pod-", 1)[0] if "-pod-" in pod.name else ""
        is_high_risk = fn_name in self.high_risk_fns

        edge_nodes = [n for n in feasible if "edge" in n.name]
        cloud_nodes = [n for n in feasible if "cloud" in n.name]

        # High-risk functions → best-scored edge node (lower latency, pre-warmed)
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
