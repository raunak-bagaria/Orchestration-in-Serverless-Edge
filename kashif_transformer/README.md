# Component 1: Transformer Workload Forecaster

Forecasts future per-function request rates for a serverless platform from
historical Alibaba-style invocation traces. This component is fully
independent of topology/GAT (Component 2) and the RL scheduler
(Component 3): its only contract with the rest of the system is the
`ForecastTable` object defined in `forecast_table.py`.

## Pipeline

```
raw trace CSV
    -> preprocessing.py   (resample, feature engineer, normalize, split)
    -> dataset.py          (sliding windows, teacher-forcing shift)
    -> transformer_model.py (encoder-decoder Transformer, 4 output heads)
    -> train_transformer.py (teacher-forced training, checkpointing)
    -> inference.py         (rolling/autoregressive forecast -> ForecastTable)
    -> evaluate.py          (MAE / RMSE / MAPE on held-out data)
```

## Quick start

```bash
pip install torch pandas numpy

# Trains on config.data.raw_trace_path (defaults to the Huawei day_00.csv
# path below) if present, else auto-generates a synthetic trace so the
# pipeline is runnable standalone.
python train_transformer.py

# Produces a ForecastTable for the most recent history of each function.
python inference.py

# Reports MAE / RMSE / MAPE on the held-out test split.
python evaluate.py
```

## Dataset: Huawei serverless trace (default)

`config.py`'s `DataConfig.raw_trace_path` defaults to:
```
D:\VAMOS_CAPSTONE_SEM_7\Orchestration-in-Serverless-Edge\data\huawei-data\day_00.csv
```
with `dataset_format = "huawei"`, which routes loading through
`preprocessing.AlibabaTracePreprocessor.load_huawei_trace`. That loader
expects the schema:

```
day, time, clusterName, funcName, userID, requestID, totalCost_cold_start,
podAllocationCost, deployCodeCost, deployDependencyCost, schedulingCost, podID
```

Each row is one completed request (not a pre-aggregated count), so it's
resampled into fixed-frequency buckets per function. Two derivations worth
knowing:

- **function_id** = `f"{clusterName}_{funcName}"` by default (toggle via
  `DataConfig.combine_cluster_and_func`), since `funcName` alone is not
  guaranteed unique across clusters.
- **cold_start_label** is derived from real cost data, not a heuristic:
  empirically `totalCost_cold_start == podAllocationCost + deployCodeCost
  + deployDependencyCost + schedulingCost`. `schedulingCost` is paid on
  every request; the other three components are ~0 for a warm invocation
  and clearly positive when a fresh pod/runtime had to be provisioned. A
  request is flagged cold-start if `podAllocationCost + deployCodeCost +
  deployDependencyCost > DataConfig.cold_start_cost_threshold` (default
  `1e-6`). Per bucket, the model is trained against the *fraction* of
  requests that were cold starts (a soft [0,1] target), which is a richer
  signal than a binary per-bucket flag.

To point at a different dataset, either edit `raw_trace_path` /
`dataset_format` in `config.py`, or override at call time:

```python
config = Config()
config.data.raw_trace_path = "path/to/other_trace.csv"
config.data.dataset_format = "generic"  # uses load_raw_trace instead
```

## Output contract

```python
forecast_table[function_id]  # -> FunctionForecast
# FunctionForecast(
#     function_id, expected_requests, arrival_rate, sigma, cold_start_probability
# )
```

Each field is a list over the forecast horizon. The RL scheduler
(Component 3) is expected to import only `forecast_table.py`'s dataclasses
and query this structure -- it never needs to import PyTorch or know the
model architecture.

## Raw trace CSV schema expected by `preprocessing.load_raw_trace`

| column       | type              | notes                              |
|--------------|-------------------|-------------------------------------|
| function_id  | str               | required                            |
| timestamp    | unix secs or ISO  | required                            |
| invocations  | int               | optional, defaults to 1 per row     |