"""Export topology-aligned GAT embeddings for the RL runtime."""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

GAT_DIR = Path(__file__).resolve().parent
ROOT_DIR = GAT_DIR.parent
for path in (ROOT_DIR / "rl", ROOT_DIR / "sim", ROOT_DIR / "sim" / "faas-sim"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from faassim_adapter import NODE_CSV, _build_topology
from fine_tune_gat import FineTunedGATContextEncoder

FINETUNED_PATH = GAT_DIR / "gat_finetuned.pt"
PRETRAINED_PATH = GAT_DIR / "model.pt"


def _endpoint_name(endpoint) -> str:
    return str(getattr(endpoint, "name", endpoint))


def _extract_edges(topology, node_names: list[str]) -> tuple[list[tuple[str, str]], dict]:
    """Project ether's helper-node graph onto compute-node connectivity."""
    node_set = set(node_names)
    pairs: list[tuple[str, str]] = []
    latencies: dict[tuple[str, str], float] = {}

    # ether represents physical links, switches, and backhauls as graph
    # vertices. Walk through those helper vertices to obtain a compute-node
    # graph for the GAT, while retaining the adapter's compute-node ordering.
    for source_name in node_names:
        source_node = topology.find_node(source_name)
        if source_node is None:
            raise ValueError(f"Runtime topology is missing node {source_name}")
        queue = deque([(source_node, 0)])
        visited = {source_node}
        while queue:
            current, depth = queue.popleft()
            if depth >= 6:
                continue
            for neighbor in topology.neighbors(current):
                neighbor_name = _endpoint_name(neighbor)
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                if neighbor_name in node_set:
                    if neighbor_name != source_name:
                        pairs.append((source_name, neighbor_name))
                    continue
                queue.append((neighbor, depth + 1))

    if not pairs:
        raise RuntimeError("The runtime topology produced no compute-node edges")
    return sorted(set(pairs)), latencies


def generate_full_topology_features():
    """Return real node names, seven features, and the real topology edges."""
    topology, node_names = _build_topology()
    edge_pairs, edge_latencies = _extract_edges(topology, node_names)
    name_to_index = {name: index for index, name in enumerate(node_names)}

    cloud_specs = {}
    if os.path.exists(NODE_CSV):
        frame = pd.read_csv(NODE_CSV)
        for _, row in frame.iterrows():
            cloud_specs[str(row["sn"])] = (
                float(row["cpu_milli"]),
                float(row["memory_mib"]),
                float(row.get("gpu", 0) or 0),
            )

    capacities = []
    for name in node_names:
        if name in cloud_specs:
            cpu, memory, gpu = cloud_specs[name]
        elif name.startswith("edge-"):
            cpu, memory, gpu = 8000.0, 32.0 * 1024.0, 0.0
        elif name.startswith("iot-gw-"):
            cpu, memory, gpu = 2000.0, 2.0 * 1024.0, 0.0
        else:
            raise ValueError(f"Unknown runtime node name: {name}")
        capacities.append((cpu, memory, float(gpu > 0)))

    cpu_max = max(cpu for cpu, _, _ in capacities)
    memory_max = max(memory for _, memory, _ in capacities)
    in_degree = np.zeros(len(node_names), dtype=np.float32)
    out_degree = np.zeros(len(node_names), dtype=np.float32)
    latency_sum = np.zeros(len(node_names), dtype=np.float32)
    latency_count = np.zeros(len(node_names), dtype=np.float32)
    edge_indices = []

    for source_name, destination_name in edge_pairs:
        source = name_to_index[source_name]
        destination = name_to_index[destination_name]
        edge_indices.extend(((source, destination), (destination, source)))
        out_degree[source] += 1
        in_degree[destination] += 1
        latency = edge_latencies.get((source_name, destination_name), 0.0)
        latency_sum[source] += latency
        latency_sum[destination] += latency
        latency_count[source] += 1
        latency_count[destination] += 1

    degree_max = max(float(in_degree.max()), float(out_degree.max()), 1.0)
    features = []
    for index, name in enumerate(node_names):
        cpu, memory, gpu = capacities[index]
        tier = 0.0 if name in cloud_specs else 0.5 if name.startswith("edge-") else 1.0
        mean_latency = latency_sum[index] / max(latency_count[index], 1.0)
        features.append([
            cpu / cpu_max,
            memory / memory_max,
            tier,
            gpu,
            in_degree[index] / degree_max,
            out_degree[index] / degree_max,
            mean_latency,
        ])

    return (
        node_names,
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(edge_indices, dtype=torch.long).t().contiguous(),
    )


def generate_node_embeddings():
    model = FineTunedGATContextEncoder(num_extended_features=7, hidden_dim=128)
    if FINETUNED_PATH.exists():
        checkpoint = torch.load(FINETUNED_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_pretrained_weights(str(PRETRAINED_PATH))
    model.eval()

    node_names, features, edge_index = generate_full_topology_features()
    with torch.no_grad():
        embeddings = model(features, edge_index)
    return node_names, embeddings


def export_all():
    node_names, embeddings = generate_node_embeddings()
    embedding_dir = GAT_DIR / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "node_names": node_names,
        "embedding_dim": int(embeddings.shape[1]),
    }

    torch.save(embeddings, embedding_dir / "node_embeddings_128d.pt")
    torch.save(embeddings, GAT_DIR / "node_embeddings_128d.pt")
    torch.save(embeddings, ROOT_DIR / "rl" / "node_embeddings.pt")
    np.save(embedding_dir / "node_embeddings_128d.npy", embeddings.numpy())
    torch.save(
        {name: embeddings[index] for index, name in enumerate(node_names)},
        embedding_dir / "node_embeddings_dict.pt",
    )
    (embedding_dir / "node_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (GAT_DIR / "node_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT_DIR / "rl" / "node_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Exported {len(node_names)} topology-aligned nodes with shape {tuple(embeddings.shape)}")


if __name__ == "__main__":
    export_all()
