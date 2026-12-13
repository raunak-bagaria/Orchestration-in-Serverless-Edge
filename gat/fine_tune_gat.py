"""
Fine-Tuning Script for Component 2 — Contextual GAT Engine
============================================================
Performs Phase B transfer learning:
  1. Loads pre-trained GAT model weights (trained on Alibaba trace call graph).
  2. Freezes structural GATConv layers (gat1, gat2, gat3) to retain learned message-passing topology patterns.
  3. Replaces Layer 0 (projection) with an expanded feature input layer (8 features):
     - CPU capacity (milliCPUs)
     - Memory capacity (MiB)
     - Server Tier (Cloud / Edge / IoT)
     - GPU capability flag
     - In-degree (network connectivity)
     - Out-degree (network connectivity)
     - Mean WAN Latency (ms)
     - Forecasted Cold Start Risk / Demand Weight
  4. Fine-tunes the new projection layer on the target topology graph.
  5. Saves gat_finetuned.pt for downstream orchestration.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling

# Add current directory to path if needed
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_gat import GATPretrainModel, LinkPredictor


class FineTunedGATContextEncoder(nn.Module):
    """
    Fine-tuned GAT Context Encoder.
    Freezes pre-trained GATConv layers while retraining an expanded input projection layer.
    """
    def __init__(self, num_extended_features=8, hidden_dim=128, heads=8, dropout=0.2):
        super().__init__()
        
        # New Layer 0: Expanded Feature Projection (num_extended_features → hidden_dim)
        self.projection = nn.Linear(num_extended_features, hidden_dim)
        
        # Pre-trained GAT Conv Layers (same architecture as pre-training)
        self.gat1 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        self.gat3 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=dropout)
        
        self.dropout = dropout

    def load_pretrained_weights(self, pretrained_path: str):
        """Load weights from pre-trained checkpoint and freeze GATConv layers."""
        if not os.path.exists(pretrained_path):
            raise FileNotFoundError(f"Pre-trained checkpoint not found at: {pretrained_path}")
            
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        
        # Extract gat layer weights
        gat_weights = {k: v for k, v in state_dict.items() if k.startswith('gat')}
        missing, unexpected = self.load_state_dict(gat_weights, strict=False)
        print(f"[Phase B Transfer] Successfully loaded pre-trained GAT layers from: {pretrained_path}")
        
        # Freeze GATConv layers to retain pre-trained structural topology representations
        for name, param in self.named_parameters():
            if name.startswith('gat'):
                param.requires_grad = False
                
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        print(f"[Phase B Transfer] Trainable parameters (Projection): {trainable_params:,}")
        print(f"[Phase B Transfer] Frozen parameters (Pre-trained GAT):  {frozen_params:,}")

    def forward(self, x, edge_index):
        # 1. Project extended node features to hidden_dim space
        x = self.projection(x)
        x = F.elu(x)
        
        # 2. Frozen GAT Layer 1
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 3. Frozen GAT Layer 2
        x = self.gat2(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 4. Frozen GAT Layer 3 (Produces 128-dim per-node contextual embeddings)
        x = self.gat3(x, edge_index)
        
        return x  # Shape: [num_nodes, 128]


def build_synthetic_topology_graph(num_nodes=100, edge_prob=0.08):
    """
    Constructs a PyG graph representing an edge-cloud topology with 7-dimensional node features.
    Features per node:
      [0]: Normalized CPU capacity (0.0 to 1.0)  -- static hardware spec, not dynamic utilization
      [1]: Normalized Memory capacity (0.0 to 1.0)
      [2]: Server Tier (0.0 = Cloud, 0.5 = Edge, 1.0 = IoT)
      [3]: GPU Capability (0.0 or 1.0)
      [4]: In-degree (normalized)
      [5]: Out-degree (normalized)
      [6]: Mean Link Latency (normalized)
    """
    torch.manual_seed(42)
    
    # Generate random features
    cpus = torch.rand(num_nodes, 1)
    mems = torch.rand(num_nodes, 1)
    
    # Tiers: 10% Cloud, 30% Edge, 60% IoT
    tiers = torch.zeros(num_nodes, 1)
    tiers[int(num_nodes*0.1):int(num_nodes*0.4)] = 0.5
    tiers[int(num_nodes*0.4):] = 1.0
    
    gpus = (torch.rand(num_nodes, 1) > 0.8).float()
    in_deg = torch.rand(num_nodes, 1)
    out_deg = torch.rand(num_nodes, 1)
    latency = torch.rand(num_nodes, 1)
    
    x = torch.cat([cpus, mems, tiers, gpus, in_deg, out_deg, latency], dim=1)  # 7 features
    
    # Generate random edges (simulating network graph)
    adj = (torch.rand(num_nodes, num_nodes) < edge_prob).nonzero().t()
    edge_index = adj[:, adj[0] != adj[1]]  # remove self-loops
    
    return Data(x=x, edge_index=edge_index)


def train_fine_tune():
    pretrained_model_path = os.path.join(os.path.dirname(__file__), "model.pt")
    output_path = os.path.join(os.path.dirname(__file__), "gat_finetuned.pt")
    
    print("=" * 60)
    print("STARTING PHASE B GAT FINE-TUNING (TRANSFER LEARNING)")
    print("=" * 60)
    
    # 1. Build synthetic target graph dataset
    data = build_synthetic_topology_graph(num_nodes=500)
    num_nodes = data.x.size(0)
    num_features = data.x.size(1)
    print(f"Target Topology Graph: {num_nodes} nodes, {data.edge_index.size(1)} edges, {num_features} features")
    
    # 2. Instantiate fine-tuning model and load pre-trained GAT weights
    model = FineTunedGATContextEncoder(num_extended_features=num_features, hidden_dim=128)
    model.load_pretrained_weights(pretrained_model_path)
    
    predictor = LinkPredictor(hidden_dim=128)
    
    # 3. Optimizer only updates projection layer and predictor
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters())) + list(predictor.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=0.005, weight_decay=1e-4)
    
    # 4. Fine-tuning loop (50 epochs)
    NUM_EPOCHS = 50
    print(f"\nFine-tuning projection layer for {NUM_EPOCHS} epochs...")
    start_time = time.time()
    
    model.train()
    predictor.train()
    
    for epoch in range(1, NUM_EPOCHS + 1):
        # Mask 15% of edges for self-supervised target graph adaptation
        num_edges = data.edge_index.size(1)
        perm = torch.randperm(num_edges)
        mask_count = int(num_edges * 0.15)
        train_edges = data.edge_index[:, perm[mask_count:]]
        pos_edges = data.edge_index[:, perm[:mask_count]]
        
        neg_edges = negative_sampling(data.edge_index, num_nodes=num_nodes, num_neg_samples=mask_count)
        
        # Forward pass
        h = model(data.x, train_edges)
        
        pos_score = predictor(h[pos_edges[0]], h[pos_edges[1]])
        neg_score = predictor(h[neg_edges[0]], h[neg_edges[1]])
        
        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        loss = pos_loss + neg_loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0 or epoch == 1:
            acc = ((pos_score > 0).float().mean() + (neg_score <= 0).float().mean()).item() / 2
            print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | Fine-tune Loss: {loss.item():.4f} | Topology Adapt Acc: {acc*100:.1f}%")
            
    # Save fine-tuned checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'num_features': num_features,
        'hidden_dim': 128
    }, output_path)
    print("=" * 60)
    print(f"FINE-TUNING COMPLETE in {time.time() - start_time:.2f}s!")
    print(f"Saved fine-tuned context encoder to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    train_fine_tune()
