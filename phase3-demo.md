## 1. Setup Virtual Environment
```bash
# inside root of repo
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas networkx scipy
```

## 2. Run Phase 3 Demo 
```bash
PYTHONPATH=sim/faas-sim:sim:rl:gat:. python orchestrator.py --start-time 0 --max-time 86400
```