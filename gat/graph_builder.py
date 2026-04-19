import pandas as pd
import glob
import torch
import numpy as np

def test_graph_construction():
    print("--- 1. Loading MSMetrics (Authoritative Node List) ---")
    ms_files = glob.glob("data/MSMetrics/*.csv")
    df_ms = pd.read_csv(ms_files[0], on_bad_lines='skip', low_memory=False)

    df_ms['cpu_utilization'] = pd.to_numeric(df_ms['cpu_utilization'], errors='coerce')
    df_ms['memory_utilization'] = pd.to_numeric(df_ms['memory_utilization'], errors='coerce')

    # Average metrics across all time windows per microservice, drop any rows with NaN
    node_features = df_ms.groupby('msname')[['cpu_utilization', 'memory_utilization']].mean().dropna()
    monitored_nodes = set(node_features.index)
    print(f"Found {len(monitored_nodes)} fully monitored microservices with real CPU/Memory metrics.")

    print("\n--- 2. Loading and Filtering CallGraph ---")
    cg_files = glob.glob("data/CallGraph/*.csv")
    df_cg = pd.read_csv(cg_files[0], on_bad_lines='skip', low_memory=False)

    # Drop UNKNOWN endpoints first, then drop edges where either node is unmonitored
    df_cg = df_cg[(df_cg['um'] != 'UNKNOWN') & (df_cg['dm'] != 'UNKNOWN')]
    df_cg = df_cg[df_cg['um'].isin(monitored_nodes) & df_cg['dm'].isin(monitored_nodes)]
    print(f"Retained {len(df_cg)} edges after dropping all unmonitored node endpoints.")

    print("\n--- 3. Building Node ID Mapper ---")
    # Only enumerate nodes that actually appear in the filtered edges
    unique_nodes = sorted(set(df_cg['um'].unique()).union(set(df_cg['dm'].unique())))
    node_to_id = {node_name: i for i, node_name in enumerate(unique_nodes)}
    num_nodes = len(node_to_id)
    print(f"Final graph has {num_nodes} nodes (all with real feature data).")

    print("\n--- 4. Constructing PyG edge_index ---")
    source_nodes = df_cg['um'].map(node_to_id).values
    target_nodes = df_cg['dm'].map(node_to_id).values
    edge_index = torch.tensor(np.array([source_nodes, target_nodes]), dtype=torch.long)
    print(f"edge_index shape: {edge_index.shape}")

    print("\n--- 5. Building Node Feature Matrix (x) ---")
    x = torch.zeros((num_nodes, 2), dtype=torch.float)
    for node_name, node_id in node_to_id.items():
        cpu = node_features.loc[node_name, 'cpu_utilization']
        mem = node_features.loc[node_name, 'memory_utilization']
        x[node_id, 0] = float(cpu)
        x[node_id, 1] = float(mem)

    print(f"Node feature matrix 'x' shape: {x.shape}")
    print(f"CPU utilization range:    [{x[:, 0].min():.4f}, {x[:, 0].max():.4f}]")
    print(f"Memory utilization range: [{x[:, 1].min():.4f}, {x[:, 1].max():.4f}]")

    print("\n--- 6. Creating Final PyG Data Object ---")
    from torch_geometric.data import Data
    data = Data(x=x, edge_index=edge_index)
    print("GRAPH FULLY CONSTRUCTED (zero missing features)!")
    print(data)
    return data

if __name__ == "__main__":
    test_graph_construction()
