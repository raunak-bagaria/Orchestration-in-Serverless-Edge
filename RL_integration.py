class ContextualEngine:
    """
    Component 2: Provides topology embeddings to RL agent
    """
    def __init__(self, model, graph_builder):
        self.model = model
        self.graph_builder = graph_builder
        self.model.eval()
    
    def get_context(self, current_state):
        """
        Called by RL agent at each decision step
        
        Args:
            current_state: {
                'timestamp': int,
                'server_states': dict,  # CPU, memory, warm containers
                'network_state': dict,  # latencies, bandwidths
                'active_requests': list
            }
        
        Returns:
            node_embeddings: Tensor[N_total, hidden_dim]
            topology_summary: Tensor[1, hidden_dim]  # Global graph embedding
        """
        # Build graph from current state
        graph = self.graph_builder.build_graph_from_state(current_state)
        
        # Get embeddings
        with torch.no_grad():
            embeddings = self.model(
                graph.x_dict,
                graph.edge_index_dict,
                graph.edge_attr_dict
            )
        
        # Combine service and machine embeddings
        all_embeddings = torch.cat([
            embeddings['service'],
            embeddings['machine']
        ], dim=0)
        
        # Global pooling for topology summary
        topology_summary = torch.mean(all_embeddings, dim=0, keepdim=True)
        
        return {
            'node_embeddings': all_embeddings,
            'service_embeddings': embeddings['service'],
            'machine_embeddings': embeddings['machine'],
            'topology_summary': topology_summary,
            'attention_weights': self._extract_attention_weights()
        }
    
    def _extract_attention_weights(self):
        """
        Extract learned attention coefficients
        Useful for interpretability: which edges matter most?
        """
        attention_weights = {}
        for name, module in self.model.named_modules():
            if isinstance(module, GATConv):
                attention_weights[name] = module.alpha  # Attention coefficients
        return attention_weights