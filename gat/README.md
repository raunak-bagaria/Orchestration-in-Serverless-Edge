# Component 2: Contextual Graph Attention Network (`gat/`)

This module learns **128-dimensional topological node embeddings** for every server and gateway in the simulated 3-tier **Cloud–Edge–IoT** cluster (`1,774` nodes total: `1,524` Cloud + `50` Edge + `200` IoT). Instead of passing raw graph structure directly into the RL policy at every decision step, `gat/` captures neighborhood connectivity, link latency, tier hierarchy, and hardware capacity offline and exports an aligned embedding table consumed by the PPO scheduler (`rl/node_embeddings.pt`).

---

## Usage

*(Commands assume the virtual environment in `sim/.venv` has `torch` and `torch_geometric` installed; see the [root README](../README.md).)*

### 1. Re-export Topology-Aligned Embeddings (Using Checked-In Checkpoints)
```bash
cd gat
PYTHONPATH=../rl:../sim:../sim/faas-sim:. ../sim/.venv/bin/python export_node_embeddings.py
```
This writes updated artifacts to:
- `gat/embeddings/node_embeddings_128d.{pt,npy}` and `node_embeddings_dict.pt`
- `gat/node_embeddings_128d.pt` and `gat/node_manifest.json`
- `rl/node_embeddings.pt` and `rl/node_manifest.json`

### 2. Re-run Phase B Fine-Tuning
```bash
cd gat
../sim/.venv/bin/python fine_tune_gat.py
PYTHONPATH=../rl:../sim:../sim/faas-sim:. ../sim/.venv/bin/python export_node_embeddings.py
```

### 3. Re-run Phase A Pre-Training from Scratch *(Optional)*
1. Download the [Alibaba Cluster Trace Microservices v2022](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022) `MSMetrics` and `CallGraph` CSVs into `gat/data/MSMetrics/` and `gat/data/CallGraph/` (see `docs/2-dataset.txt`).
2. Run `train_gat.py` with `../topology` on `PYTHONPATH` (where `graph_builder.py` lives):
   ```bash
   cd gat
   PYTHONPATH=../topology:. ../sim/.venv/bin/python train_gat.py
   ```
3. Copy or symlink the resulting `gat_pretrained.pt` to `gat/model.pt` before running `fine_tune_gat.py`.
