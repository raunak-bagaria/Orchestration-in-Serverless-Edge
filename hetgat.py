import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, Linear

class ServerlessEdgeHetGAT(nn.Module):
    """
    Heterogeneous GAT for Serverless Edge Topology Embedding
    """
    def __init__(self, 
                 service_in_dim, 
                 machine_in_dim, 
                 hidden_dim=128, 
                 num_heads=4, 
                 num_layers=3,
                 dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input projections
        self.service_input_proj = Linear(service_in_dim, hidden_dim)
        self.machine_input_proj = Linear(machine_in_dim, hidden_dim)
        
        # Heterogeneous GAT layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                ('service', 'calls', 'service'): 
                    GATConv(hidden_dim, hidden_dim // num_heads, 
                           heads=num_heads, dropout=dropout, 
                           add_self_loops=False, edge_dim=2),  # 2 = [call_rate, latency]
                
                ('service', 'runs_on', 'machine'): 
                    GATConv(hidden_dim, hidden_dim // num_heads, 
                           heads=num_heads, dropout=dropout),
                
                ('machine', 'connected_to', 'machine'): 
                    GATConv(hidden_dim, hidden_dim // num_heads, 
                           heads=num_heads, dropout=dropout, edge_dim=1),  # 1 = [latency]
                
                # Reverse edges for bidirectional message passing
                ('machine', 'rev_runs_on', 'service'): 
                    GATConv(hidden_dim, hidden_dim // num_heads, 
                           heads=num_heads, dropout=dropout),
            }, aggr='sum')
            self.convs.append(conv)
        
        # Output layers
        self.service_out = Linear(hidden_dim, hidden_dim)
        self.machine_out = Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x_dict, edge_index_dict, edge_attr_dict):
        """
        Args:
            x_dict: {'service': Tensor[N_s, service_in_dim],
                    'machine': Tensor[N_m, machine_in_dim]}
            edge_index_dict: {edge_type: Tensor[2, E]}
            edge_attr_dict: {edge_type: Tensor[E, edge_attr_dim]}
        
        Returns:
            embeddings: {'service': Tensor[N_s, hidden_dim],
                        'machine': Tensor[N_m, hidden_dim]}
        """
        # Input projection
        x_dict = {
            'service': self.service_input_proj(x_dict['service']),
            'machine': self.machine_input_proj(x_dict['machine'])
        }
        
        # GAT layers
        for i, conv in enumerate(self.convs):
            # Prepare edge attributes for this layer
            edge_attr_layer = {}
            for edge_type in edge_index_dict.keys():
                if edge_type in edge_attr_dict:
                    edge_attr_layer[edge_type] = edge_attr_dict[edge_type]
            
            # Message passing
            x_dict = conv(x_dict, edge_index_dict, edge_attr_dict=edge_attr_layer)
            
            # Activation + Dropout (except last layer)
            if i < self.num_layers - 1:
                x_dict = {key: F.elu(self.dropout(x)) for key, x in x_dict.items()}
        
        # Output projection
        embeddings = {
            'service': self.service_out(x_dict['service']),
            'machine': self.machine_out(x_dict['machine'])
        }
        
        return embeddings