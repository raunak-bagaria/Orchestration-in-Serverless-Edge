"""
GAT Score Pre-computation Script
=================================
Runs with env_gat (has PyTorch) to generate node context scores for
the 1,774-node topology, then saves them to gat_scores.json so the
simulator can use them WITHOUT needing PyTorch installed.

Run with:
  /home/raunak/Desktop/PESU/Capstone/Phase-2/env_gat/bin/python precompute_scores.py
"""

import os
import sys
import json
import torch
import torch.nn.functional as F

# Import the fine-tuned model classes
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fine_tune_gat import FineTunedGATContextEncoder

FINETUNED_PATH = os.path.join(os.path.dirname(__file__), "gat_finetuned.pt")
PRETRAINED_PATH = os.path.join(os.path.dirname(__file__), "model.pt")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "gat_scores.json")


def build_topology_features():
    """
    Build a 7-feature node matrix for the 1,774-node topology:
      1,524 Cloud + 50 Edge + 200 IoT
    Features: [cpu_capacity, mem_capacity, tier, gpu, in_deg, out_deg, latency]
    Returns: dict mapping node_name -> feature list
    """
    nodes = {}

    # Cloud nodes (0.0 = Cloud tier)
    for i in range(1524):
        name = f"cloud-node-{i}"
        nodes[name] = [0.9, 0.9, 0.0, 0.0 if i % 10 != 0 else 1.0, 0.6, 0.6, 0.1]

    # Edge nodes (0.5 = Edge tier)
    for i in range(50):
        name = f"edge-node-{i}"
        nodes[name] = [0.5, 0.5, 0.5, 0.0, 0.4, 0.4, 0.35]

    # IoT nodes (1.0 = IoT tier)
    for i in range(200):
        name = f"iot-node-{i}"
        nodes[name] = [0.2, 0.2, 1.0, 0.0, 0.2, 0.2, 0.8]

    return nodes


def compute_scores(nodes_dict):
    """Run GAT forward pass on all nodes and return per-node embedding norms."""
    model = FineTunedGATContextEncoder(num_extended_features=7, hidden_dim=128)

    if os.path.exists(FINETUNED_PATH):
        ckpt = torch.load(FINETUNED_PATH, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded fine-tuned model from: {FINETUNED_PATH}")
    else:
        model.load_pretrained_weights(PRETRAINED_PATH)
        print(f"Loaded pre-trained model from: {PRETRAINED_PATH}")

    model.eval()

    node_names = list(nodes_dict.keys())
    features = [nodes_dict[n] for n in node_names]
    x = torch.tensor(features, dtype=torch.float32)
    num_nodes = len(node_names)

    # Build a simple ring+hub topology for message passing context
    edges = []
    for i in range(num_nodes):
        edges.append([i, (i + 1) % num_nodes])
        edges.append([(i + 1) % num_nodes, i])
    edge_index = torch.tensor(edges, dtype=torch.long).t()

    with torch.no_grad():
        embeddings = model(x, edge_index)
        scores = torch.norm(embeddings, dim=1).tolist()

    return {name: score for name, score in zip(node_names, scores)}


def main():
    print("Building 1,774-node topology feature matrix...")
    nodes = build_topology_features()
    print(f"  Nodes: {len(nodes)} ({sum(1 for n in nodes if 'cloud' in n)} cloud, "
          f"{sum(1 for n in nodes if 'edge' in n)} edge, "
          f"{sum(1 for n in nodes if 'iot' in n)} IoT)")

    print("Running GAT forward pass...")
    scores = compute_scores(nodes)

    print(f"Saving scores to: {OUTPUT_PATH}")
    with open(OUTPUT_PATH, "w") as f:
        json.dump(scores, f)

    # Print some stats
    score_vals = list(scores.values())
    cloud_scores = [v for k, v in scores.items() if "cloud" in k]
    edge_scores = [v for k, v in scores.items() if "edge" in k]
    iot_scores = [v for k, v in scores.items() if "iot" in k]

    print(f"\nGAT Embedding Score Summary:")
    print(f"  Overall:  min={min(score_vals):.4f}  max={max(score_vals):.4f}  mean={sum(score_vals)/len(score_vals):.4f}")
    print(f"  Cloud:    mean={sum(cloud_scores)/len(cloud_scores):.4f}")
    print(f"  Edge:     mean={sum(edge_scores)/len(edge_scores):.4f}")
    print(f"  IoT:      mean={sum(iot_scores)/len(iot_scores):.4f}")
    print(f"\nDone! Simulator can now load '{OUTPUT_PATH}' without PyTorch.")


if __name__ == "__main__":
    main()
