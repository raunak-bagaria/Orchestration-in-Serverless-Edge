# ML Framework for Routing and Orchestration in Serverless Edge

A multi-component machine learning framework for **cold-start mitigation, request routing, and proactive container pre-warming** across heterogeneous **Cloud–Edge–IoT** serverless infrastructure.

Instead of relying on static heuristics, this project combines **workload demand forecasting**, **graph-based topology representation learning**, and **constrained deep reinforcement learning** inside a trace-driven [`faas-sim`](https://github.com/edgerun/faas-sim) / Ether discrete-event simulator.

---

## System Architecture

---

## Repository Layout

```text
Orchestration-in-Serverless-Edge/
├── orchestrator.py                 # End-to-end runtime tying Transformer, GAT, RL, and faas-sim together
├── Huawei-FaaS-ML/                 # Trace download, DuckDB analytics, feature engineering & Transformer training
│   └── README.md                   # guide & data pipeline documentation
├── transformer_v2/                 # Serving checkpoint (best_model.pt), forecasts (predictions.csv) & metadata
├── gat/                            # Two-phase GAT pre-training, fine-tuning & aligned 128-dim embedding export
│   └── README.md                   # GAT training guide
├── topology/                       # Alibaba microservice graph builder (PyG Data construction)
├── rl/                             # PPO agent, SharedNodeScorer, FaasSimAdapter, eval & ablation runners
│   ├── checkpoints_rl/best.pt      # Trained PPO policy checkpoint
│   └── README.md                   # RL scheduler architecture & usage
├── sim/                            # Ether/faas-sim cluster topology, baselines and sample trace
│   ├── faas-sim/                   # Submodule (edgerun/faas-sim)
│   └── README.md                   # Simulator setup notes
└── data/                           # OpenB cloud node specs & multi-day Huawei traces
```

---

## Datasets & External Resources

Pre-trained checkpoints (`transformer_v2/best_model.pt`, `gat/model.pt`, `gat/gat_finetuned.pt`, `rl/node_embeddings.pt`, `rl/checkpoints_rl/best.pt`), cached forecast outputs (`transformer_v2/predictions.csv`), and a **1-hour Day 0 trace sample** (`sim/huawei-data/day_00.csv`, 26,704 invocations) are included so evaluation and smoke runs work out of the box.

For full 24-hour benchmarks or end-to-end training from scratch, download the external traces below:

| Dataset / Framework | Role in Pipeline | Source | Target Location |
|---|---|---|---|
| **Huawei Cloud 2025 FaaS Traces** (Joosen et al., EuroSys '25) | Workload analytics, Transformer training, 24h cluster benchmarks (`day_00`, `day_14`, `day_29`) | [github.com/sir-lab/data-release](https://github.com/sir-lab/data-release) | `data/huawei-data/` (or `Huawei-FaaS-ML/data/` for ETL) |
| **Alibaba Microservices Trace v2022** (Luo et al., SoCC '22) | GAT Phase A self-supervised link-prediction pre-training | [cluster-trace-microservices-v2022](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022) | `gat/data/{MSMetrics,CallGraph}/` |
| **Alibaba OpenB / GPU Trace v2023** (Weng et al., USENIX ATC '23) | Cloud-tier server capacities (`1,523` servers across 38 racks) | [cluster-trace-gpu-v2023](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023) | Included at `data/openb_node_list_all_node.csv` |
| **faas-sim** (Raith et al., 2023) | Discrete-event simulation & Ether Cloud–Edge–IoT topology | [github.com/edgerun/faas-sim](https://github.com/edgerun/faas-sim) | Submodule at `sim/faas-sim/` |

---

## Installation & Setup

> **Python version:** **Python 3.9** is recommended for the simulation and RL runtime (`sim/pyproject.toml` and `sim/.python-version` target prebuilt `edgerun-ether`, `simpy==3.0.11`, `networkx==2.4`, `pandas==1.2.5`, and `numpy==1.21.0` wheels).

### 1. Clone with Submodules
```bash
git clone --recursive https://github.com/raunak-bagaria/Orchestration-in-Serverless-Edge.git
cd Orchestration-in-Serverless-Edge
```
If you already cloned without `--recursive`:
```bash
git submodule update --init --recursive
```

### 2. Create the Simulation Virtual Environment (`uv`)
```bash
cd sim
uv sync
```

### 3. Install PyTorch & PyTorch Geometric
```bash
# Linux / macOS
uv pip install --python .venv/bin/python torch==2.8.0 torch-geometric==2.6.1

# Windows (PowerShell)
# uv pip install --python .\.venv\Scripts\python.exe torch==2.8.0 torch-geometric==2.6.1
cd ..
```

*(For training the Transformer and DuckDB analytics pipeline under [`Huawei-FaaS-ML/`](Huawei-FaaS-ML/README.md), see the dedicated instructions in that directory.)*

---

## Usage Guide

*(On Windows, replace `sim/.venv/bin/python` with `sim\.venv\Scripts\python.exe` and `PYTHONPATH` colons `:` with semicolons `;`.)*

### Quick End-to-End Orchestration Run
Run the unified orchestrator (`orchestrator.py`) combining cached forecasts, GAT node embeddings, the trained PPO checkpoint, and `FaasSimAdapter`:
```bash
PYTHONPATH=rl:gat:sim:sim/faas-sim:. sim/.venv/bin/python orchestrator.py --episodes 1
```

### Component Workflows

1. **Forecasting & Trace Analytics ([`Huawei-FaaS-ML/`](Huawei-FaaS-ML/README.md)):**
   Ingest raw Huawei FaaS traces into DuckDB, engineer dense per-minute features, train `transformer_v2`, and export `predictions.csv` + `serving_metadata.json`.
2. **Graph Context Encoder ([`gat/`](gat/README.md)):**
   Optional unless retraining embeddings—fine-tunes Layer 0 onto the 3-tier hardware graph and exports topology-aligned embeddings (`rl/node_embeddings.pt` and `rl/node_manifest.json`):
   ```bash
   cd gat
   ../sim/.venv/bin/python fine_tune_gat.py
   PYTHONPATH=../rl:../sim:../sim/faas-sim:. ../sim/.venv/bin/python export_node_embeddings.py
   cd ..
   ```
3. **Train the PPO Scheduler ([`rl/`](rl/README.md)):**
   Trains the Actor–Critic policy against `FaasSimAdapter` on the 1-hour Day 0 trace (`sim/huawei-data/day_00.csv`):
   ```bash
   cd rl
   PYTHONPATH=../sim/faas-sim:../sim:. ../sim/.venv/bin/python train.py \
     --use-faassim \
     --trace ../sim/huawei-data/day_00.csv
   cd ..
   ```

### Benchmarking & Ablations

Ensure full 24-hour traces (`day_00.csv`, `day_14.csv`, `day_29.csv`) are present in `data/huawei-data/`:

- **Baseline Schedulers** (`Random`, `RoundRobin`, `LeastLoaded`, `ClosestNode`, `Predictive`, `GAT+Predictive`):
  ```bash
  cd sim
  PYTHONPATH=faas-sim .venv/bin/python eval_baselines.py \
    --trace ../data/huawei-data/day_29.csv \
    --max-time 86400 \
    --out results/baseline_results_day29.csv
  cd ..
  ```

- **PPO Policy Evaluation** (repeat with `day_00.csv` and `day_14.csv`):
  ```bash
  cd rl
  PYTHONPATH=../sim/faas-sim:../sim:. ../sim/.venv/bin/python evaluate.py \
    --use-faassim \
    --trace ../data/huawei-data/day_29.csv \
    --max-time 86400 \
    --csv results/ppo_results_day29_24h.csv \
    --label "PPO-RL (Ours 24h)"
  cd ..
  ```

- **Ablation Studies** (`Ablation 1: No GAT` and `Ablation 2: No Forecasts / No Prewarm`):
  ```bash
  cd rl
  PYTHONPATH=../sim/faas-sim:../sim:. ../sim/.venv/bin/python eval_ablations.py \
    --use-faassim \
    --trace ../data/huawei-data/day_29.csv \
    --max-time 86400 \
    --csv results/ablation_results_day29_24h.csv
  cd ..
  ```

---

## Acknowledgments & Citations

This project builds on publicly released production traces and open-source simulation tooling:

- **Huawei Cloud FaaS Trace (2025):** Joosen et al., *"Serverless Cold Starts and Where to Find Them"*, EuroSys '25.
- **Alibaba Microservices Trace (v2022):** Luo et al., *"The Power of Prediction: Microservice Auto Scaling via Workload Learning"*, SoCC '22.
- **Alibaba OpenB / GPU Trace (v2023):** Weng et al., *"Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent"*, USENIX ATC '23.
- **faas-sim:** Raith et al., *"faas-sim: A Trace-Driven Simulation Framework for Serverless Edge Computing Platforms"*, Software: Practice & Experience, 2023.
