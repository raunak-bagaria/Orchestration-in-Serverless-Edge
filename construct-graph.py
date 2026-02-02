import networkx as nx
import pandas as pd
import torch
from torch_geometric.data import HeteroData

class TopologyGraphBuilder:
    def __init__(self, alibaba_trace_path):
        self.call_graph = pd.read_csv(f"{alibaba_trace_path}/CallGraph.csv")
        self.ms_metrics = pd.read_csv(f"{alibaba_trace_path}/MS.csv")
        self.deployment = pd.read_csv(f"{alibaba_trace_path}/Deployment.csv")
        
    def build_heterogeneous_graph(self, timestamp):
        """
        Build heterogeneous graph at given timestamp
        
        Node Types:
        - 'service': Microservices/Functions
        - 'machine': Physical servers (edge/cloud)
        
        Edge Types:
        - ('service', 'calls', 'service'): Service dependencies
        - ('service', 'runs_on', 'machine'): Deployment mapping
        - ('machine', 'connected_to', 'machine'): Network topology
        """
        graph = HeteroData()
        
        # Service nodes
        services = self.ms_metrics[self.ms_metrics['timestamp'] == timestamp]
        graph['service'].x = torch.tensor([
            [s.cpu_usage, s.memory_usage, s.response_time, 
             s.is_stateful, len(s.warm_containers)]
            for _, s in services.iterrows()
        ], dtype=torch.float)
        graph['service'].node_id = services['ms_id'].values
        
        # Machine nodes
        machines = self.deployment.groupby('machine_id').agg({
            'cpu_capacity': 'first',
            'memory_capacity': 'first',
            'machine_type': 'first'  # edge, fog, cloud
        })
        graph['machine'].x = torch.tensor([
            [m.cpu_capacity, m.memory_capacity, 
             1 if m.machine_type=='edge' else (2 if m.machine_type=='fog' else 3)]
            for _, m in machines.iterrows()
        ], dtype=torch.float)
        
        # Service call edges (from Alibaba CallGraph table)
        calls = self.call_graph[self.call_graph['timestamp'] == timestamp]
        graph['service', 'calls', 'service'].edge_index = torch.tensor([
            [calls['caller_id'].values, calls['callee_id'].values]
        ], dtype=torch.long)
        graph['service', 'calls', 'service'].edge_attr = torch.tensor([
            [c.call_rate, c.avg_latency]
            for _, c in calls.iterrows()
        ], dtype=torch.float)
        
        # Deployment edges
        deploy = self.deployment[self.deployment['timestamp'] == timestamp]
        graph['service', 'runs_on', 'machine'].edge_index = torch.tensor([
            [deploy['ms_id'].values, deploy['machine_id'].values]
        ], dtype=torch.long)
        
        # Network topology edges (can be synthetic or inferred)
        # For Alibaba data: infer from co-location patterns
        network_edges = self._infer_network_topology(machines)
        graph['machine', 'connected_to', 'machine'].edge_index = network_edges
        graph['machine', 'connected_to', 'machine'].edge_attr = self._compute_latencies(network_edges)
        
        return graph
    
    def _infer_network_topology(self, machines):
        """
        Alibaba data doesn't have explicit network topology.
        Inference strategies:
        1. Hierarchical: edge → fog → cloud (based on machine_type)
        2. Co-location: machines hosting services that call each other
        3. Synthetic: Use typical datacenter topologies (fat-tree, Clos)
        """
        # Strategy 1: Hierarchical edge-fog-cloud
        edges = []
        edge_nodes = machines[machines['machine_type'] == 'edge'].index
        fog_nodes = machines[machines['machine_type'] == 'fog'].index
        cloud_nodes = machines[machines['machine_type'] == 'cloud'].index
        
        # Connect edge → nearest fog
        for e in edge_nodes:
            fog = self._nearest_fog(e, fog_nodes)
            edges.append([e, fog])
        
        # Connect fog → cloud (star or mesh)
        for f in fog_nodes:
            for c in cloud_nodes:
                edges.append([f, c])
        
        return torch.tensor(edges, dtype=torch.long).t()