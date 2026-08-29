## Simulator to train the GAT and RL agent

### How to run:
1) Clone submodules `git submodule update --init --recursive`
2) Run `uv sync`
3) Use the created venv:
   - Linux/macOS : `source .venv/bin/activate`
   - Windows : `.venv\Scripts\activate`
4) Run the simulator:
   - Linux/macOS : `PYTHONPATH=faas-sim python phase2-demo.py`
   - Windows : `$env:PYTHONPATH = "faas-sim"; python phase2-demo.py`
