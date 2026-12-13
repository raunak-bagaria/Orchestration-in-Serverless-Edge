# ML-Driven Framework for Routing and Orchestration in Serverless Edge

This repository unifies three ML components inside an adapted [`faas-sim`](https://github.com/edgerun/faas-sim) / Ether Cloud–Edge–IoT simulation environment to **jointly optimize request routing and proactive container pre-warming**:

1. **Predictive Component (`transformer_v2/`)**: Probabilistic Transformer forecaster predicting expected request count ($\mu_t$), arrival rate ($\lambda_t$), uncertainty ($\sigma_t$), and closed-form cold-start risk ($P^{\text{cold}}_t$).
2. **Contextual Component (`gat/`)**: Two-phase transfer-learned Graph Attention Network (pre-trained on Alibaba microservice call graphs and fine-tuned on the 3-tier Cloud–Edge–IoT topology) producing cached $128$-dimensional spatial node embeddings.
3. **Decision Engine (`rl/`)**: Actor-Critic **PPO** scheduler with a **Weight-Tied Shared Node Scorer**, dynamic action masking, and dual factorized action heads (routing + conditioned pre-warming) enforcing per-$(v, f)$ warm residency and tier LRU cache budgets (`Cloud: 5`, `Edge: 2`, `IoT: 0`).

---

## Repository Structure

```text
Orchestration-in-Serverless-Edge/
├── orchestrator.py                 # Unified end-to-end orchestration runner
├── transformer_v2/                 # Trained Transformer weights, serving metadata & predictions
├── gat/                            # Phase A checkpoint, Phase B fine-tuning & 128-dim embedding export
├── rl/                             # PPO agent, SharedNodeScorer, FaasSimAdapter, eval & ablation scripts
│   ├── checkpoints_rl/best.pt      # Trained PPO policy checkpoint
├── sim/                            # Ether/faas-sim topology, baselines & quick 1h Day-0 smoke trace
│   ├── faas-sim/                   # Submodule (edgerun/faas-sim)
├── data/                           # OpenB cloud node list & directory for multi-day Huawei traces
```

---

## 1. Datasets & External Dependencies

Pre-trained model artifacts (`gat/model.pt`, `gat/gat_finetuned.pt`, `rl/node_embeddings.pt`, `transformer_v2/predictions.csv`, `transformer_v2/best_model.pt`, `rl/checkpoints_rl/best.pt`) and a 1-hour Day 0 sample (`sim/huawei-data/day_00.csv`, 26,704 invocations) are included so evaluation can run out of the box.

To reproduce **full 24-hour multi-day benchmarks** and **pre-training from scratch**, download the external datasets below:

| Resource | Used For | Source Link | Where to Place |
|---|---|---|---|
| **Huawei Cloud 2025 FaaS Traces** (Joosen et al., EuroSys '25) | Transformer forecasting, RL training (Day 0 1h), 24h evaluation (Days 0, 14, 29) | [github.com/sir-lab/data-release](https://github.com/sir-lab/data-release) | Place `day_00.csv`, `day_14.csv`, `day_29.csv` inside `data/huawei-data/` |
| **Alibaba Cluster Trace Microservices v2022** (Luo et al., SoCC '22) | GAT Phase A structural pre-training (`gat/train_gat.py`) | [github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022) | Optional if using checked-in `gat/model.pt` |
| **Alibaba OpenB / Cluster Trace GPU v2023** (Weng et al., USENIX ATC '23) | Cloud tier bare-metal server specs (`1,523` servers across 38 racks) | [github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023) | Included as `data/openb_node_list_all_node.csv` & `sim/openb_node_list_all_node.csv` |
| **faas-sim** (Raith et al., 2023) | Discrete-event simulation & Ether network topology | [github.com/edgerun/faas-sim](https://github.com/edgerun/faas-sim) | Initialized as submodule at `sim/faas-sim/` |

---

## 2. Environment Setup

> **Python version:** **Python 3.9** is recommended (required by `sim/pyproject.toml` and `sim/.python-version` for prebuilt `edgerun-ether`, `simpy==3.0.11`, `networkx==2.4`, `pandas==1.2.5`, and `numpy==1.21.0` wheels).

### Step 1: Clone with submodules
```bash
git clone --recursive https://github.com/raunak-bagaria/Orchestration-in-Serverless-Edge.git
cd Orchestration-in-Serverless-Edge
```
If you already cloned without `--recursive`:
```bash
git submodule update --init --recursive
```

### Step 2: Create the simulator virtual environment (`uv`)
```bash
cd sim
uv sync
```

### Step 3: Install PyTorch & PyTorch Geometric into `sim/.venv`
```bash
# Linux / macOS
uv pip install --python .venv/bin/python torch==2.8.0 torch-geometric==2.6.1

# Windows (PowerShell)
# uv pip install --python .\.venv\Scripts\python.exe torch==2.8.0 torch-geometric==2.6.1
cd ..
```

---

## 3. Reproducing the Paper Step-by-Step

*(On Windows, replace `sim/.venv/bin/python` with `sim\.venv\Scripts\python.exe` and `PYTHONPATH` colons `:` with semicolons `;`.)*

### Stage A — GAT Fine-Tuning & Topology Embedding Export *(Optional; pre-computed in `rl/node_embeddings.pt`)*
Loads the Alibaba pre-trained GAT layers (`gat/model.pt`), freezes `gat1..gat3`, fine-tunes Layer 0 on the 7-feature edge-cloud graph, and exports the aligned `1773 × 128` embedding matrix:
```bash
cd gat
../sim/.venv/bin/python fine_tune_gat.py
PYTHONPATH=../rl:../sim:../sim/faas-sim:. ../sim/.venv/bin/python export_node_embeddings.py
cd ..
```

### Stage B — Train the PPO RL Agent *(Optional; trained checkpoint at `rl/checkpoints_rl/best.pt`)*
Trains PPO from scratch against `FaasSimAdapter` on the 1-hour Day 0 window (`0–3600s`, 100,000 steps):
```bash
cd rl
PYTHONPATH=../sim/faas-sim:../sim:. ../sim/.venv/bin/python train.py \
  --use-faassim \
  --trace ../sim/huawei-data/day_00.csv
cd ..
```

### Stage C — Baseline Benchmarks
Ensure 24-hour traces (`day_00.csv`, `day_14.csv`, `day_29.csv`) are downloaded into `data/huawei-data/`. Runs `Random`, `RoundRobin`, `LeastLoaded`, `ClosestNode`, `Predictive`, and `GAT+Predictive`:
```bash
cd sim
PYTHONPATH=faas-sim .venv/bin/python eval_baselines.py \
  --trace ../data/huawei-data/day_29.csv \
  --max-time 86400 \
  --out results/baseline_results_day29.csv
cd ..
```

### Stage D — Cross-Day Multi-Trace PPO Evaluation
Evaluate the trained policy (`rl/checkpoints_rl/best.pt`) over full 24-hour traces (`86400s`):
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
*(Repeat with `day_00.csv` and `day_14.csv` to reproduce all rows in Table 2.)*

### Stage E — Ablation Studies
Runs **Ablation 1 (No GAT)** and **Ablation 2 (No Forecasts / No Prewarm)** over the 24-hour trace:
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

## Citation

If you use this codebase or artifacts in your research, please cite the dataset and simulator works as detailed in the paper:
* **Huawei Cloud FaaS Trace (2025):** Joosen et al., *"Serverless Cold Starts and Where to Find Them"*, EuroSys '25.
* **Alibaba Microservices Trace (v2022):** Luo et al., *"The Power of Prediction: Microservice Auto Scaling via Workload Learning"*, SoCC '22.
* **Alibaba OpenB / GPU Trace (v2023):** Weng et al., *"Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent"*, USENIX ATC '23.
* **faas-sim:** Raith et al., *"faas-sim: A Trace-Driven Simulation Framework for Serverless Edge Computing Platforms"*, Software: Practice & Experience, 2023.
