"""
GAT Pre-training Script for Component 2 — Contextual Engine
============================================================
Architecture (from build plan):
  - Layer 0: Feature Projection (2 → 128)
  - Layer 1: GATConv (8 heads x 16 dim = 128) + ELU + dropout(0.2)
  - Layer 2: GATConv (8 heads x 16 dim = 128) + ELU + dropout(0.2)
  - Layer 3: GATConv (1 head x 128 dim = 128) — final embeddings

Pre-training task: Self-supervised Link Prediction
  - Mask 15% of edges, train GAT to predict them from node embeddings
  - This teaches the model "which nodes are likely connected" — directly
    relevant to routing decisions in Component 3.

Input: Data(x=[4786, 2], edge_index=[2, 1114442])
Output: gat_pretrained.pt (saved model weights)
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import negative_sampling
import numpy as np
import time
import os

# ============================================================
# 1. GAT MODEL DEFINITION
# ============================================================
class GATPretrainModel(torch.nn.Module):
    """
    3-layer GAT with a learnable projection layer.
    Outputs per-node embeddings h_i ∈ R^128.
    """
    def __init__(self, in_features, hidden_dim=128, heads=8, dropout=0.2):
        super().__init__()
        
        # Layer 0: Feature Projection (in_features → hidden_dim)
        # This is the layer that gets REPLACED during fine-tuning
        self.projection = torch.nn.Linear(in_features, hidden_dim)
        
        # Layer 1: Multi-head GAT (8 heads × 16 dim = 128)
        self.gat1 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        
        # Layer 2: Multi-head GAT (8 heads × 16 dim = 128)
        self.gat2 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        
        # Layer 3: Single-head GAT (1 head × 128 = 128) — final embedding
        self.gat3 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=dropout)
        
        self.dropout = dropout
    
    def forward(self, x, edge_index):
        # Project raw features into embedding space
        x = self.projection(x)
        x = F.elu(x)
        
        # GAT Layer 1
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # GAT Layer 2
        x = self.gat2(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # GAT Layer 3 (final embeddings)
        x = self.gat3(x, edge_index)
        
        return x  # Shape: [num_nodes, 128]


# ============================================================
# 2. LINK PREDICTION DECODER
# ============================================================
class LinkPredictor(torch.nn.Module):
    """
    Given two node embeddings, predict whether an edge exists between them.
    Uses a simple dot-product decoder: score(u, v) = sigmoid(h_u · h_v)
    """
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.lin1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.lin2 = torch.nn.Linear(hidden_dim, 1)
    
    def forward(self, h_src, h_dst):
        # Element-wise product + MLP for richer interaction
        h = h_src * h_dst
        h = F.relu(self.lin1(h))
        return self.lin2(h).squeeze(-1)


# ============================================================
# 3. TRAINING UTILITIES
# ============================================================
def mask_edges(edge_index, num_nodes, mask_ratio=0.15):
    """
    Randomly mask 15% of edges for the link prediction task.
    Returns: train_edge_index, masked_edges (positive), negative_edges
    """
    num_edges = edge_index.size(1)
    num_mask = int(num_edges * mask_ratio)
    
    # Randomly select edges to mask
    perm = torch.randperm(num_edges)
    mask_idx = perm[:num_mask]
    train_idx = perm[num_mask:]
    
    train_edge_index = edge_index[:, train_idx]
    pos_edge_index = edge_index[:, mask_idx]
    
    # Generate equal number of negative (non-existent) edges
    neg_edge_index = negative_sampling(
        edge_index, 
        num_nodes=num_nodes,
        num_neg_samples=num_mask
    )
    
    return train_edge_index, pos_edge_index, neg_edge_index


# ============================================================
# 4. MAIN TRAINING LOOP
# ============================================================
def train():
    # --- Setup ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    # --- Build the graph (reuse graph_builder logic) ---
    print("\n--- Building Graph from Alibaba Data ---")
    from graph_builder import test_graph_construction
    data = test_graph_construction()
    
    num_nodes = data.x.size(0)
    in_features = data.x.size(1)
    print(f"\nGraph loaded: {num_nodes} nodes, {data.edge_index.size(1)} edges, {in_features} features")
    
    # --- Initialize model ---
    model = GATPretrainModel(in_features=in_features, hidden_dim=128, heads=8, dropout=0.2).to(device)
    predictor = LinkPredictor(hidden_dim=128).to(device)
    
    total_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in predictor.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Move node features to GPU
    x = data.x.to(device)
    full_edge_index = data.edge_index.to(device)
    
    # --- Optimizer ---
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(predictor.parameters()),
        lr=0.001,
        weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    
    # --- Training ---
    NUM_EPOCHS = 200
    MASK_RATIO = 0.15
    best_loss = float('inf')
    os.makedirs("checkpoints", exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Starting Link Prediction Pre-training ({NUM_EPOCHS} epochs)")
    print(f"Masking {MASK_RATIO*100:.0f}% of edges per epoch")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        predictor.train()
        
        # 1. Mask edges (re-sample every epoch for diversity)
        train_edge_index, pos_edges, neg_edges = mask_edges(
            full_edge_index, num_nodes, MASK_RATIO
        )
        
        # 2. Forward pass: get node embeddings using only unmasked edges
        h = model(x, train_edge_index)
        
        # 3. Predict on positive edges (should be 1) and negative edges (should be 0)
        pos_score = predictor(h[pos_edges[0]], h[pos_edges[1]])
        neg_score = predictor(h[neg_edges[0]], h[neg_edges[1]])
        
        # 4. Binary cross-entropy loss
        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        loss = pos_loss + neg_loss
        
        # 5. Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # 6. Compute accuracy
        with torch.no_grad():
            pos_pred = (pos_score > 0).float().mean().item()
            neg_pred = (neg_score <= 0).float().mean().item()
            accuracy = (pos_pred + neg_pred) / 2
        
        # 7. Logging
        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | Loss: {loss.item():.4f} | "
                  f"Acc: {accuracy:.4f} | LR: {lr:.6f} | Time: {elapsed:.1f}s")
        
        # 8. Save best checkpoint
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'predictor_state_dict': predictor.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, 'checkpoints/gat_pretrained_best.pt')
    
    # --- Final save ---
    total_time = time.time() - start_time
    torch.save(model.state_dict(), 'gat_pretrained.pt')
    
    print(f"\n{'='*60}")
    print(f"PRE-TRAINING COMPLETE!")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Saved: gat_pretrained.pt (for fine-tuning transfer)")
    print(f"Saved: checkpoints/gat_pretrained_best.pt (full checkpoint)")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()
