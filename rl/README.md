# Component 3: PPO Serverless Scheduler

Jointly learns **routing** (which of N nodes to place a function on) and
**prewarming** (whether to pre-provision a container) via PPO. Consumes
forecasts from Component 1 and static node embeddings from Component 2's
GAT (loaded once from `node_embeddings.pt`) -- no GAT inference and no
forecasting model runs inside this component.

## Why a shared node scorer instead of an MLP over all nodes

`node_scorer.py`'s `SharedNodeScorer` applies one small MLP to every
node's feature vector independently (`nn.Linear` operates on the last
tensor dimension, so `(batch, N, F) -> (batch, N, H)` uses the exact same
weights for node 0 and node 19,999). Parameter count is `O(F*H)`,
independent of N. An MLP-over-all-nodes design would instead flatten to
`(batch, N*F)`, giving it `O(N*F*H)` parameters that don't transfer to a
node added after training and that don't scale to thousands of nodes.
This is also why routing generalizes to unseen nodes: a new node is just
another row in the same batched computation, scored by the same learned
function of (forecast, live metrics, embedding).

## Architecture

```
node_features (N, 139) = [forecast (broadcast) | live_metrics | node_embedding]
        │
        ▼
  SharedNodeScorer (shared weights across all N nodes)
        │
        ├─► routing scores (N,) ─► masked softmax ─► Categorical ─► node_action
        │
        └─► hidden (N, H) ──┬─► masked mean-pool (global context)
                             └─► gather selected node's hidden
                                        │
                                        ▼
                              PrewarmHead ─► Bernoulli ─► prewarm_action

CriticNetwork: independent SharedNodeScorer + mean/max pooling ─► V(s)
```

Actor: shared encoder, two heads (routing + prewarm), per spec. Critic:
architecturally separate (its own weights), per spec's "single critic".

## Files

| file | responsibility |
|---|---|
| `config.py` | all hyperparameters (env, model, PPO, reward, training) |
| `reward.py` | dense reward, every term individually documented |
| `environment.py` | `ClusterSimulatorInterface` (the faas-sim integration seam) + a runnable `LightweightClusterSimulator` fallback + `ServerlessSchedulingEnv` / `VecEnv` |
| `state_encoder.py` | assembles `[forecast | live metrics | node embedding]`, loads `node_embeddings.pt` |
| `node_scorer.py` | the shared, weight-tied per-node MLP + masked softmax/pooling |
| `policy.py` | actor: routing head + prewarm head |
| `critic.py` | single value network |
| `rollout_buffer.py` | fixed-size vectorized storage + GAE + minibatching |
| `ppo.py` | PPO-clip update, rollout collection, LR schedule |
| `train.py` | training entrypoint |
| `evaluate.py` | deterministic-policy evaluation with operational metrics |
| `inference.py` | production hot-path: `(forecast, metrics, mask) -> (node, prewarm)` |

## Connecting to real faas-sim

`environment.py`'s `ClusterSimulatorInterface` is the only integration
point. Implement `reset()`/`step()` against real faas-sim state and pass
that implementation to `ServerlessSchedulingEnv` in place of
`LightweightClusterSimulator` -- nothing else in this component changes.

## Quick start

```bash
pip install torch numpy

# Trains against LightweightClusterSimulator using node_embeddings.pt if
# present (from the GAT component), else a fixed random embedding table
# so this component is runnable standalone.
python train.py

# Deterministic-policy evaluation with operational metrics.
python evaluate.py

# Production inference smoke test (requires a checkpoint from train.py).
python inference.py
```

## Action masking

The only environment constraint, per spec: `Observation.action_mask`
(True = online AND has capacity) is applied by setting invalid nodes'
routing logits to `-inf` before softmax (`node_scorer.masked_softmax`),
so they receive exactly zero probability -- verified in testing that the
policy never samples a masked-out node.
